"""Placement policy + migration state machine.

Blueprint 4.3 (hybrid placement, decision records) and 4.4 (migration
protocol).  Hard constraints filter first; a policy only optimises
among placements that pass, and never overrides a hard constraint.
"""
from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from .types import BackendKind, ComputeError, CostEstimate, IsolationTier


class PlacementPolicy(str, enum.Enum):
    LOCAL_ONLY = "LOCAL_ONLY"
    CLOUD_ONLY = "CLOUD_ONLY"
    LOCAL_PREFERRED = "LOCAL_PREFERRED"          # default
    CLOUD_PREFERRED = "CLOUD_PREFERRED"
    LOWEST_ESTIMATED_COST = "LOWEST_ESTIMATED_COST"
    PERFORMANCE_PREFERRED = "PERFORMANCE_PREFERRED"
    MANUAL_SELECTION = "MANUAL_SELECTION"


LOCAL_ONLY_PRIVACY_CLASSES = frozenset({"local_only", "personal",
                                        "secrets_adjacent"})


def _coerce_kind(value: Any) -> BackendKind:
    return value if isinstance(value, BackendKind) else BackendKind(value)


def _coerce_tier(value: Any) -> IsolationTier:
    return (value if isinstance(value, IsolationTier)
            else IsolationTier(value))


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: BackendKind
    tier: IsolationTier
    billable: bool = False
    available: bool = True
    estimate: CostEstimate | None = None
    performance_score: float = 0.0
    privacy_ok: bool = True
    # Honest default: an estimate is uncalibrated until measured
    # estimate-vs-actual data says otherwise (blueprint 4.3/4.7.2).
    estimates_calibrated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _coerce_kind(self.kind))
        object.__setattr__(self, "tier", _coerce_tier(self.tier))

    @property
    def is_cloud(self) -> bool:
        return self.kind is BackendKind.CLOUD

    @property
    def estimate_high(self) -> float:
        return self.estimate.high if self.estimate is not None else 0.0

    def snapshot(self) -> tuple:
        return (self.name, self.kind.value, self.tier.value, self.billable,
                self.available,
                None if self.estimate is None else
                (self.estimate.low, self.estimate.high,
                 self.estimate.price_source),
                self.performance_score, self.privacy_ok,
                self.estimates_calibrated)


@dataclass(frozen=True)
class JobRequirements:
    job_id: str = "job"
    privacy_class: str = "standard"
    local_only: bool = False
    min_tier: IsolationTier = IsolationTier.NONE
    budget_remaining: float | None = None
    urgency: str = "normal"               # low | normal | high
    manual_choice: str | None = None
    first_cloud_use: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_tier", _coerce_tier(self.min_tier))
        if self.urgency not in ("low", "normal", "high"):
            raise ValueError(f"unknown urgency {self.urgency!r}")

    @property
    def effective_local_only(self) -> bool:
        return (self.local_only
                or self.privacy_class in LOCAL_ONLY_PRIVACY_CLASSES)


@dataclass(frozen=True)
class DecisionRecord:
    """Immutable placement decision record (blueprint 4.3).

    "Why did this run in the cloud?" must be answerable from this
    record alone: inputs snapshot, candidates, eliminations, policy,
    approver, timestamp, and a hash over all of it.
    """
    job_id: str
    policy: PlacementPolicy
    chosen: str | None
    inputs: tuple                 # tuple[tuple[str, Any], ...]
    candidates: tuple             # tuple[Candidate.snapshot(), ...]
    eliminated: tuple             # tuple[tuple[name, reason], ...]
    approver: str
    timestamp: str
    reason: str
    record_hash: str = ""

    def __post_init__(self) -> None:
        if not self.record_hash:
            object.__setattr__(self, "record_hash", self._compute_hash())

    def _payload(self) -> dict:
        return {"job_id": self.job_id, "policy": self.policy.value,
                "chosen": self.chosen,
                "inputs": [list(pair) for pair in self.inputs],
                "candidates": [list(c) for c in self.candidates],
                "eliminated": [list(e) for e in self.eliminated],
                "approver": self.approver, "timestamp": self.timestamp,
                "reason": self.reason}

    def _compute_hash(self) -> str:
        blob = json.dumps(self._payload(), sort_keys=True,
                          default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def verify_hash(self) -> bool:
        return self.record_hash == self._compute_hash()

    @property
    def inputs_dict(self) -> dict:
        return dict(self.inputs)

    def to_dict(self) -> dict:
        data = self._payload()
        data["record_hash"] = self.record_hash
        return data


def _hard_constraint_reason(c: Candidate, req: JobRequirements) -> str | None:
    if not c.available:
        return "unavailable"
    if req.effective_local_only and (c.is_cloud or c.billable):
        return (f"privacy: job is local-only "
                f"(class={req.privacy_class!r}); cloud/billable excluded")
    if not c.privacy_ok:
        return "privacy: candidate not approved for this privacy class"
    if c.tier.rank < req.min_tier.rank:
        return (f"tier floor: {c.tier.value} (rank {c.tier.rank}) below "
                f"required {req.min_tier.value} (rank {req.min_tier.rank}); "
                "no silent downgrade")
    if c.billable and c.estimate is None:
        return "budget: billable candidate without a cost estimate"
    if (req.budget_remaining is not None
            and c.estimate_high > req.budget_remaining):
        return (f"budget: estimate high {c.estimate_high:.2f} exceeds "
                f"remaining {req.budget_remaining:.2f}")
    return None


def _best_local(cands: list[Candidate]) -> Candidate | None:
    local = [c for c in cands if not c.is_cloud]
    if not local:
        return None
    return max(local, key=lambda c: (c.tier.rank, c.performance_score,
                                     -c.estimate_high))


def _best_cloud(cands: list[Candidate]) -> Candidate | None:
    cloud = [c for c in cands if c.is_cloud]
    if not cloud:
        return None
    return max(cloud, key=lambda c: (c.performance_score,
                                     -c.estimate_high))


def select_backend(policy: PlacementPolicy | str,
                   candidates: list[Candidate],
                   requirements: JobRequirements,
                   approver: str = "policy",
                   now: Any = None) -> tuple[Candidate | None, DecisionRecord]:
    """Choose a backend, returning (chosen_or_None, DecisionRecord).

    Never raises for "no placement": that is a recorded decision the
    caller queues/escalates on.  First cloud use: if the policy would
    pick cloud, ``first_cloud_use`` is set, the policy is not
    MANUAL_SELECTION and the approver is just "policy" (i.e. nobody
    explicitly approved), the choice is withheld (None) with the
    reason recorded -- explicit manual approval is required.  Passing
    a human approver name records that approval.
    """
    policy = (policy if isinstance(policy, PlacementPolicy)
              else PlacementPolicy(policy))
    req = requirements
    eliminated: list[tuple[str, str]] = []
    eligible: list[Candidate] = []
    for cand in candidates:
        reason = _hard_constraint_reason(cand, req)
        if reason is None:
            eligible.append(cand)
        else:
            eliminated.append((cand.name, reason))

    chosen: Candidate | None = None
    reason = ""
    effective = policy

    if policy is PlacementPolicy.MANUAL_SELECTION:
        if req.manual_choice is None:
            reason = "manual selection: no choice supplied; awaiting operator"
        else:
            match = [c for c in eligible if c.name == req.manual_choice]
            if match:
                chosen = match[0]
                reason = f"manual selection by {approver}"
            else:
                reason = (f"manual choice {req.manual_choice!r} is not "
                          "eligible (hard constraints win over manual "
                          "choice); see eliminations")
    elif policy is PlacementPolicy.LOCAL_ONLY:
        for cand in list(eligible):
            if cand.is_cloud or cand.billable:
                eliminated.append((cand.name,
                                   "policy LOCAL_ONLY excludes cloud"))
        eligible = [c for c in eligible if not c.is_cloud and not c.billable]
        chosen = _best_local(eligible)
        reason = "LOCAL_ONLY: best eligible local backend"
    elif policy is PlacementPolicy.CLOUD_ONLY:
        for cand in list(eligible):
            if not cand.is_cloud:
                eliminated.append((cand.name,
                                   "policy CLOUD_ONLY excludes local"))
        eligible = [c for c in eligible if c.is_cloud]
        chosen = _best_cloud(eligible)
        reason = "CLOUD_ONLY: best eligible cloud backend (approval-gated)"
    elif policy is PlacementPolicy.LOWEST_ESTIMATED_COST:
        uncalibrated = [c.name for c in eligible
                        if not c.estimates_calibrated]
        if uncalibrated:
            # Honest staging (4.3): comparing an uncalibrated range
            # against ~zero local marginal cost is not rigour.  Fall
            # back to LOCAL_PREFERRED and say so in the record.
            effective = PlacementPolicy.LOCAL_PREFERRED
            chosen = _best_local(eligible) or _best_cloud(eligible)
            reason = ("LOWEST_ESTIMATED_COST refused: estimates "
                      f"uncalibrated for {uncalibrated}; fell back to "
                      "LOCAL_PREFERRED")
        elif eligible:
            chosen = min(eligible,
                         key=lambda c: (c.estimate_high,
                                        c.estimate.low if c.estimate
                                        else 0.0))
            reason = ("LOWEST_ESTIMATED_COST: lowest estimate high "
                      "(conservative end of calibrated ranges)")
    elif policy is PlacementPolicy.PERFORMANCE_PREFERRED:
        if eligible:
            chosen = max(eligible,
                         key=lambda c: (c.performance_score,
                                        -c.estimate_high))
            reason = "PERFORMANCE_PREFERRED: highest performance score"
    elif policy is PlacementPolicy.CLOUD_PREFERRED:
        chosen = _best_cloud(eligible) or _best_local(eligible)
        reason = "CLOUD_PREFERRED: cloud unless constraints forbid"
    else:  # LOCAL_PREFERRED
        chosen = _best_local(eligible) or _best_cloud(eligible)
        reason = ("LOCAL_PREFERRED: local unless incapable/unavailable"
                  + ("; high urgency noted" if req.urgency == "high"
                     else ""))

    if chosen is None and not reason:
        reason = "no eligible candidate after hard constraints"
    elif chosen is None and policy not in (PlacementPolicy.MANUAL_SELECTION,):
        reason = reason + "; no eligible candidate" if eligible == [] \
            else reason

    # First-cloud-use gate (4.3): explicit approval, not policy drift.
    if (chosen is not None and chosen.is_cloud and req.first_cloud_use
            and policy is not PlacementPolicy.MANUAL_SELECTION
            and approver == "policy"):
        eliminated.append((chosen.name,
                           "first cloud use requires MANUAL_SELECTION-"
                           "style explicit approval"))
        reason = (f"first cloud use: {chosen.name} would be chosen by "
                  f"{effective.value} but explicit approval is required; "
                  "withheld pending manual selection")
        chosen = None

    if now is None:
        timestamp = datetime.now(timezone.utc).isoformat()
    elif isinstance(now, datetime):
        timestamp = now.isoformat()
    else:
        timestamp = str(now)

    inputs = (
        ("privacy_class", req.privacy_class),
        ("local_only", req.effective_local_only),
        ("min_tier", req.min_tier.value),
        ("budget_remaining", req.budget_remaining),
        ("urgency", req.urgency),
        ("manual_choice", req.manual_choice),
        ("first_cloud_use", req.first_cloud_use),
        ("effective_policy", effective.value),
    )
    record = DecisionRecord(
        job_id=req.job_id, policy=policy,
        chosen=chosen.name if chosen else None,
        inputs=inputs,
        candidates=tuple(c.snapshot() for c in candidates),
        eliminated=tuple(eliminated), approver=approver,
        timestamp=timestamp, reason=reason)
    return chosen, record


# --------------------------------------------------------------------------
# Migration protocol (blueprint 4.4)
# --------------------------------------------------------------------------

class MigrationState(str, enum.Enum):
    PLANNED = "planned"
    QUIESCED = "quiesced"
    CHECKPOINTED = "checkpointed"
    SYNCED = "synced"
    VERIFIED = "verified"
    RESUMED = "resumed"
    COMPLETED = "completed"
    ABORTED = "aborted"
    ROLLED_BACK = "rolled_back"
    NEEDS_REVIEW = "needs_review"


_MIGRATION_TRANSITIONS: dict[MigrationState, frozenset] = {
    MigrationState.PLANNED: frozenset(
        {MigrationState.QUIESCED, MigrationState.ABORTED}),
    MigrationState.QUIESCED: frozenset(
        {MigrationState.CHECKPOINTED, MigrationState.ABORTED}),
    MigrationState.CHECKPOINTED: frozenset(
        {MigrationState.SYNCED, MigrationState.ABORTED}),
    MigrationState.SYNCED: frozenset(
        {MigrationState.VERIFIED, MigrationState.ABORTED}),
    MigrationState.VERIFIED: frozenset(
        {MigrationState.RESUMED, MigrationState.ABORTED}),
    MigrationState.RESUMED: frozenset(
        {MigrationState.COMPLETED, MigrationState.ROLLED_BACK,
         MigrationState.NEEDS_REVIEW}),
    MigrationState.COMPLETED: frozenset({MigrationState.ROLLED_BACK}),
    MigrationState.NEEDS_REVIEW: frozenset({MigrationState.ROLLED_BACK}),
    MigrationState.ABORTED: frozenset(),
    MigrationState.ROLLED_BACK: frozenset(),
}

_STEP_TARGET = {
    "quiesce": MigrationState.QUIESCED,
    "checkpoint": MigrationState.CHECKPOINTED,
    "sync": MigrationState.SYNCED,
    "verify": MigrationState.VERIFIED,
    "resume": MigrationState.RESUMED,
    "complete": MigrationState.COMPLETED,
}


class MigrationPlan:
    """Checkpoint-boundary migration; never mid-tool-call (4.3/4.4).

    Step callbacks (optional, keyed by step name) do the real work and
    receive this plan.  A callback returning False, or raising, fails
    the step: before resume the source stays authoritative and
    untouched (state ABORTED); after resume the plan goes to
    NEEDS_REVIEW and rollback() restores source authority.
    """

    def __init__(self, job_id: str, source: str, target: str,
                 callbacks: dict[str, Callable] | None = None) -> None:
        if source == target:
            raise ValueError("migration source and target must differ")
        self.job_id = job_id
        self.source = source
        self.target = target
        self.callbacks = dict(callbacks or {})
        self.state = MigrationState.PLANNED
        self.audit: list[dict] = []
        self.needs_review = False
        self._resumed = False

    @property
    def source_authoritative(self) -> bool:
        return not self._resumed or self.state in (
            MigrationState.ROLLED_BACK, MigrationState.NEEDS_REVIEW)

    @property
    def authoritative_backend(self) -> str:
        return self.source if self.source_authoritative else self.target

    def _audit(self, event: str, detail: str = "") -> None:
        self.audit.append({"event": event, "state": self.state.value,
                           "detail": detail,
                           "authoritative": self.authoritative_backend})

    def _transition(self, to: MigrationState, step: str) -> None:
        if to not in _MIGRATION_TRANSITIONS[self.state]:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"migration step {step!r} illegal from {self.state.value} "
                f"(to {to.value}); steps run quiesce->checkpoint->sync->"
                "verify->resume->complete, abort only before resume")
        self.state = to
        self._audit(step)

    def _run_step(self, step: str) -> MigrationState:
        target = _STEP_TARGET[step]
        # Validate legality before running any real work.
        if target not in _MIGRATION_TRANSITIONS[self.state]:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"migration step {step!r} illegal from {self.state.value}")
        callback = self.callbacks.get(step)
        try:
            result = callback(self) if callback is not None else True
            if result is False:
                raise ComputeError("MIGRATION_STEP_FAILED",
                                   f"step {step} reported failure")
        except Exception as exc:
            if self._resumed:
                self.state = MigrationState.NEEDS_REVIEW
                self.needs_review = True
                self._audit("needs_review", f"{step} failed after resume")
            else:
                self.state = MigrationState.ABORTED
                self._audit("aborted",
                            f"{step} failed before resume; source "
                            "remains authoritative")
            if isinstance(exc, ComputeError):
                raise
            raise ComputeError("MIGRATION_STEP_FAILED",
                               f"step {step}: {exc}") from exc
        if step == "resume":
            self._resumed = True
        self._transition(target, step)
        return self.state

    def quiesce(self) -> MigrationState:
        return self._run_step("quiesce")

    def checkpoint(self) -> MigrationState:
        return self._run_step("checkpoint")

    def sync(self) -> MigrationState:
        return self._run_step("sync")

    def verify(self) -> MigrationState:
        return self._run_step("verify")

    def resume(self) -> MigrationState:
        return self._run_step("resume")

    def complete(self) -> MigrationState:
        return self._run_step("complete")

    def run_all(self) -> MigrationState:
        for step in ("quiesce", "checkpoint", "sync", "verify",
                     "resume", "complete"):
            self._run_step(step)
        return self.state

    def abort(self, reason: str = "") -> MigrationState:
        """Abort before resume: source stays authoritative/untouched."""
        if self._resumed:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                "cannot abort after resume; use rollback()")
        self._transition(MigrationState.ABORTED, "abort")
        callback = self.callbacks.get("abort")
        if callback is not None:
            callback(self)
        self._audit("abort_reason", reason)
        return self.state

    def rollback(self, reason: str = "") -> MigrationState:
        """Roll back after resume to the pre-migration snapshot."""
        self._transition(MigrationState.ROLLED_BACK, "rollback")
        self.needs_review = True
        callback = self.callbacks.get("rollback")
        if callback is not None:
            callback(self)
        self._audit("rollback_reason", reason)
        return self.state
