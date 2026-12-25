"""Budget envelopes, approval validation, idle/max-runtime policy.

Blueprint sections 4.7.1-4.7.5.  Budgets are a control system, not a
guarantee: see HONEST_LIMIT_NOTE, which callers must surface in any UI
that shows budget figures.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from nova.approval_binding import (ApprovalBindingError,
                                   canonical_params_hash,
                                   load_or_create_approval_key, sign_payload,
                                   validate_ceiling, validate_workspace_id,
                                   verify_payload)

from .types import ApprovalRecord, ComputeError, CostEstimate, spec_hash

HONEST_LIMIT_NOTE = (
    "Software budgets cannot guarantee provider charges. Core can refuse "
    "to start things, stop things early, and account carefully -- it "
    "cannot control provider pricing changes, billing granularity, "
    "delayed usage reporting, charges from resources created outside "
    "NOVA, or a compromised provider account. Budgets are a control "
    "system, not a guarantee."
)

DEFAULT_ALERT_THRESHOLDS = (0.5, 0.8, 1.0)


def parse_iso(value: Any) -> datetime:
    """Parse an ISO-8601 string / datetime / epoch float to aware UTC."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    else:
        raise ValueError(f"not a timestamp: {type(value).__name__}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _now(now: Any = None) -> datetime:
    return parse_iso(now) if now is not None else datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# Approval validation (blueprint 4.7.4)
# --------------------------------------------------------------------------

def consume_approval(record: ApprovalRecord, now: Any = None) -> None:
    """Mark an approval single-use-consumed (idempotent check first).

    Raises APPROVAL_REQUIRED if already consumed.  Callers invoke
    this once the action is authorised (after budget checks) so a
    refused action does not burn the approval.
    """
    if getattr(record, "consumed_at", None):
        raise ComputeError(
            "APPROVAL_REQUIRED",
            f"approval {record.approval_id!r} already consumed at "
            f"{record.consumed_at} (approvals are single-use)")
    object.__setattr__(record, "consumed_at", _now(now).isoformat())


def mint_approval_record(signing_key, action: str, params: dict,
                         workspace_id: str, max_cost_high: float,
                         approver: str = "kai", ttl_seconds: float = 3600,
                         max_runtime_seconds: int | None = None,
                         approval_id: str | None = None,
                         now: Any = None) -> ApprovalRecord:
    """Mint a signed, exact-bound ApprovalRecord (approver side only).

    ``signing_key`` is bytes/str, or a path to the local 0600 approver
    key file (created if absent).  ``params`` is the exact parameter
    dict the action will run with (for cloud: the merged spec, see
    adapters.validate_spec); ``max_cost_high`` is the ceiling.
    """
    import uuid
    from datetime import timedelta
    if isinstance(signing_key, (str,)) and signing_key.endswith(".key"):
        key = load_or_create_approval_key(signing_key)
    elif hasattr(signing_key, "__fspath__"):
        key = load_or_create_approval_key(signing_key)
    else:
        key = signing_key
    if not isinstance(params, dict):
        raise ComputeError("APPROVAL_REQUIRED",
                           "approval params must be a dict (exact binding)")
    try:
        bound = canonical_params_hash(params)
        workspace_id = validate_workspace_id(workspace_id)
        ceiling = validate_ceiling(max_cost_high, "max_cost_high")
    except ApprovalBindingError as exc:
        raise ComputeError("APPROVAL_REQUIRED", str(exc)) from None
    if ceiling is None:
        raise ComputeError("APPROVAL_REQUIRED",
                           "max_cost_high ceiling is required")
    if not isinstance(approver, str) or not approver.strip():
        raise ComputeError("APPROVAL_REQUIRED", "approver is required")
    expires = _now(now) + timedelta(seconds=ttl_seconds)
    record = ApprovalRecord(
        approval_id=approval_id or uuid.uuid4().hex, action=action,
        approver=approver.strip(), expires_at=expires.isoformat(),
        max_cost_high=ceiling, max_runtime_seconds=max_runtime_seconds,
        spec_hash=bound, workspace_id=workspace_id, params_hash=bound)
    signature = sign_payload(key, record.signed_payload())
    object.__setattr__(record, "signature", signature)
    return record


def validate_approval(record: ApprovalRecord | None, action: str,
                      spec: Any = None, estimate: CostEstimate | None = None,
                      now: Any = None,
                      consume: bool = False,
                      signing_key: Any = None,
                      workspace_id: str | None = None) -> ApprovalRecord:
    """Return the record if it authorises `action`, else raise.

    Fail-closed exact binding (A7): missing, unsigned/forged (bad or
    absent HMAC, or no signing key configured to verify with),
    consumed (single-use), expired, action/workspace-mismatched,
    params-mismatched (cross-parameter), ceiling-less or
    over-ceiling approvals all raise APPROVAL_REQUIRED.  ``spec`` is
    the exact parameter dict; ``workspace_id`` the backend/workspace;
    ``estimate`` the actual cost checked against the ceiling.  All
    three plus ``signing_key`` are required -- there is no unbound
    approval path.  With ``consume=True`` a successful validation
    also marks the record consumed.
    """
    def refuse(reason: str) -> ComputeError:
        return ComputeError("APPROVAL_REQUIRED",
                            f"billable action {action!r} refused: {reason}")

    if record is None:
        raise refuse("no approval record")
    if signing_key is None:
        raise refuse("no approver signing key configured; signed "
                     "approvals cannot be verified (fail closed)")
    if spec is None or workspace_id is None or estimate is None:
        raise refuse("exact params, workspace and estimate are required "
                     "to validate an approval (unbound check refused)")
    if not record.approval_id or not record.approver:
        raise refuse("approval record lacks id/approver")
    if not record.signature or not record.params_hash \
            or not record.workspace_id:
        raise refuse("approval record is unsigned/unbound (forgery "
                     "rejected; mint via mint_approval_record)")
    key = load_or_create_approval_key(signing_key) \
        if hasattr(signing_key, "__fspath__") else signing_key
    if not verify_payload(key, record.signed_payload(), record.signature):
        raise refuse("approval signature invalid (forged approver "
                     "record rejected)")
    if record.action != action:
        raise refuse(f"approval is for {record.action!r}, not {action!r}")
    if record.workspace_id != workspace_id:
        raise refuse("approval bound to another workspace/backend")
    if getattr(record, "consumed_at", None):
        raise refuse(
            f"approval already consumed at {record.consumed_at} "
            "(approvals are single-use)")
    try:
        expires = parse_iso(record.expires_at)
    except (ValueError, TypeError):
        raise refuse("approval expiry is unparseable") from None
    if expires <= _now(now):
        raise refuse(f"approval expired at {record.expires_at}")
    try:
        actual_hash = canonical_params_hash(spec)
    except ApprovalBindingError as exc:
        raise refuse(str(exc)) from None
    if actual_hash != record.params_hash or \
            (record.spec_hash and actual_hash != record.spec_hash):
        raise refuse("params do not match approved params_hash "
                     "(cross-parameter use refused)")
    if record.max_cost_high is None:
        raise refuse("approval has no cost ceiling")
    try:
        ceiling = validate_ceiling(record.max_cost_high, "max_cost_high")
    except ApprovalBindingError as exc:
        raise refuse(str(exc)) from None
    if estimate.high > ceiling:
        raise refuse(
            f"estimate high {estimate.high:.2f} exceeds approved "
            f"ceiling {ceiling:.2f}")
    if consume:
        consume_approval(record, now=now)
    return record


# --------------------------------------------------------------------------
# Budget envelopes (blueprint 4.7.1, 4.7.3)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BudgetEvent:
    envelope: str
    threshold_pct: int
    spent: float
    cap: float
    currency: str = "USD"
    job_id: str | None = None
    category: str = "compute"

    def to_dict(self) -> dict:
        return {"envelope": self.envelope,
                "threshold_pct": self.threshold_pct,
                "spent": self.spent, "cap": self.cap,
                "currency": self.currency, "job_id": self.job_id,
                "category": self.category}


@dataclass
class BudgetEnvelope:
    name: str
    cap: float
    spent: float = 0.0
    currency: str = "USD"
    _alerted: set = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        if self.cap < 0:
            raise ValueError(f"budget cap for {self.name} must be >= 0")
        if self.spent < 0:
            raise ValueError("spent must be >= 0")

    @property
    def remaining(self) -> float:
        return max(0.0, self.cap - self.spent)

    @property
    def fraction(self) -> float:
        return 1.0 if self.cap == 0 else self.spent / self.cap

    def can_afford(self, amount: float) -> bool:
        return amount <= self.remaining + 1e-9


class BudgetEnvelopes:
    """Per-job / daily / monthly hard caps, charged together.

    charge() is all-or-nothing across envelopes: if any envelope would
    be exceeded, nothing is charged and ComputeError(BUDGET_EXCEEDED)
    is raised.  Alert events fire once per threshold (50/80/100% by
    default) per envelope, and are kept in ``events``.
    """

    ENVELOPE_NAMES = ("per_job", "daily", "monthly")

    def __init__(self, per_job_cap: float, daily_cap: float,
                 monthly_cap: float, currency: str = "USD",
                 alert_thresholds: tuple = DEFAULT_ALERT_THRESHOLDS) -> None:
        caps = {"per_job": per_job_cap, "daily": daily_cap,
                "monthly": monthly_cap}
        for name, cap in caps.items():
            if cap is None or cap < 0:
                raise ValueError(f"{name} cap must be >= 0")
        if not (per_job_cap <= daily_cap <= monthly_cap):
            raise ValueError(
                "budget caps must satisfy per_job <= daily <= monthly")
        thresholds = tuple(sorted(alert_thresholds))
        if not thresholds or any(not 0 < t <= 1.0 for t in thresholds):
            raise ValueError("alert thresholds must be in (0, 1]")
        self.currency = currency
        self.alert_thresholds = thresholds
        self.envelopes = {name: BudgetEnvelope(name, float(cap),
                                               currency=currency)
                          for name, cap in caps.items()}
        self.events: list[BudgetEvent] = []
        self.honest_limit_note = HONEST_LIMIT_NOTE
        self._lock = threading.Lock()

    # -- queries ---------------------------------------------------------
    def remaining(self) -> float:
        """Tightest remaining headroom across all envelopes."""
        return min(e.remaining for e in self.envelopes.values())

    def can_spend(self, amount: float) -> bool:
        if amount < 0:
            raise ValueError("amount must be >= 0")
        return all(e.can_afford(amount) for e in self.envelopes.values())

    def check_can_spend(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("amount must be >= 0")
        for env in self.envelopes.values():
            if not env.can_afford(amount):
                raise ComputeError(
                    "BUDGET_EXCEEDED",
                    f"{env.name} envelope: charge {amount:.2f} "
                    f"{self.currency} exceeds remaining "
                    f"{env.remaining:.2f} of cap {env.cap:.2f}. "
                    + HONEST_LIMIT_NOTE)

    def snapshot(self) -> dict:
        return {name: {"cap": e.cap, "spent": e.spent,
                       "remaining": e.remaining,
                       "fraction": round(e.fraction, 4),
                       "currency": self.currency}
                for name, e in self.envelopes.items()}

    to_dict = snapshot

    # -- mutation --------------------------------------------------------
    def charge(self, amount: float, job_id: str | None = None,
               category: str = "compute") -> list[BudgetEvent]:
        """Charge every envelope; refuse (charging nothing) over cap.

        Check-and-charge is atomic under a lock: concurrent charges
        cannot overshoot a cap.
        """
        with self._lock:
            return self._charge_locked(amount, job_id, category)

    def _charge_locked(self, amount: float, job_id: str | None,
                       category: str) -> list[BudgetEvent]:
        self.check_can_spend(amount)
        fired: list[BudgetEvent] = []
        for env in self.envelopes.values():
            before = env.fraction
            env.spent += amount
            after = env.fraction
            for threshold in self.alert_thresholds:
                pct = int(round(threshold * 100))
                if (before < threshold <= after
                        and pct not in env._alerted):
                    env._alerted.add(pct)
                    event = BudgetEvent(env.name, pct, env.spent, env.cap,
                                        self.currency, job_id, category)
                    self.events.append(event)
                    fired.append(event)
        return fired

    def reset(self, envelope: str) -> None:
        """Reset one envelope (e.g. new day/month/job). Audited by caller."""
        if envelope not in self.envelopes:
            raise ValueError(f"unknown envelope {envelope!r}")
        with self._lock:
            env = self.envelopes[envelope]
            env.spent = 0.0
            env._alerted.clear()


# --------------------------------------------------------------------------
# Idle shutdown / max runtime (blueprint 4.7.3)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RuntimeDecision:
    action: str          # continue | idle_shutdown | max_runtime_stop
    reason: str
    idle_seconds: float
    runtime_seconds: float

    @property
    def should_stop(self) -> bool:
        return self.action != "continue"


def evaluate_runtime_policy(*, started_at: Any, last_activity_at: Any,
                            now: Any = None,
                            idle_shutdown_seconds: float | None = None,
                            max_runtime_seconds: float | None = None
                            ) -> RuntimeDecision:
    """Decide continue / idle-shutdown / max-runtime-stop.

    Max runtime takes precedence (it is an approval ceiling, never
    silently extended).  Activity is supplied by the caller from tool
    calls + CPU + job heartbeat, so a long build is not "idle".
    """
    now_dt = _now(now)
    runtime = max(0.0, (now_dt - parse_iso(started_at)).total_seconds())
    idle = max(0.0, (now_dt - parse_iso(last_activity_at)).total_seconds())
    if (max_runtime_seconds is not None
            and runtime >= max_runtime_seconds):
        return RuntimeDecision(
            "max_runtime_stop",
            f"runtime {runtime:.0f}s reached max {max_runtime_seconds}s; "
            "checkpoint-and-stop, no silent extension", idle, runtime)
    if (idle_shutdown_seconds is not None
            and idle >= idle_shutdown_seconds):
        return RuntimeDecision(
            "idle_shutdown",
            f"idle {idle:.0f}s reached idle window "
            f"{idle_shutdown_seconds}s; checkpoint then stop",
            idle, runtime)
    return RuntimeDecision("continue", "within idle and runtime limits",
                           idle, runtime)


# Alias matching the task wording.
idle_max_runtime_decision = evaluate_runtime_policy
