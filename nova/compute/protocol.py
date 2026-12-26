"""nova-vm-protocol envelope, method catalog, and session guard (App. C).

Transport-agnostic: messages are plain dicts (JSON objects).  Framing is the
transport's problem (JSON-lines over stdio/SSH, one object per WS message).

Security model (C.3): transport identity is not enough.  Every session runs a
hello handshake (token compared with hmac.compare_digest), then each request
carries a session-monotonic ``seq`` (replay rejected), mutating methods carry
an idempotency key, a session grant scopes method classes / workspaces /
quota ceiling / expiry, and sensitive methods additionally need a single-use,
expiring approval token bound to the EXACT canonical parameters,
workspace and ceiling it was minted for (v1.3 A7: approval for A must
never execute B; unbound tokens are rejected).  Approval tokens are
HMAC-signed payloads so the Agent can verify them without deciding
approval itself; the used-nonce set enforces single-use.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from nova.approval_binding import (ApprovalBindingError,
                                   canonical_params_hash, validate_ceiling,
                                   validate_workspace_id)

from .types import PROTOCOL_NAME, PROTOCOL_VERSION, ComputeError

# --------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------

def parse_version(version: str) -> tuple:
    """Parse 'MAJOR.MINOR[.PATCH]' -> (major, minor, patch) ints."""
    if not isinstance(version, str):
        raise ComputeError("VERSION_MISMATCH", f"bad version {version!r}")
    parts = version.strip().split(".")
    if not (2 <= len(parts) <= 3):
        raise ComputeError("VERSION_MISMATCH", f"bad version {version!r}")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        raise ComputeError("VERSION_MISMATCH", f"bad version {version!r}")
    if any(n < 0 for n in nums):
        raise ComputeError("VERSION_MISMATCH", f"bad version {version!r}")
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def protocol_field(version: str = PROTOCOL_VERSION) -> str:
    major, minor, _ = parse_version(version)
    return f"{PROTOCOL_NAME}/{major}.{minor}"


def negotiate_version(client_versions, server_versions) -> str:
    """Highest common MINOR within a common MAJOR (C.12).

    Exact intersection wins; otherwise, for the highest MAJOR both sides
    speak, the negotiated minor is min(client max minor, server max minor)
    for that major.  No common major -> VERSION_MISMATCH (fail closed, never
    a silent downgrade of security behaviour).
    """
    client = [parse_version(v) for v in (client_versions or ())]
    server = [parse_version(v) for v in (server_versions or ())]
    if not client or not server:
        raise ComputeError("VERSION_MISMATCH", "no protocol versions offered")
    exact = sorted(set(client) & set(server))
    if exact:
        major, minor, patch = exact[-1]
        return f"{major}.{minor}.{patch}"
    common_majors = sorted({v[0] for v in client} & {v[0] for v in server})
    if not common_majors:
        raise ComputeError(
            "VERSION_MISMATCH",
            f"no common protocol major: client={list(client_versions)} "
            f"server={list(server_versions)}")
    major = common_majors[-1]
    minor = min(max(v[1] for v in client if v[0] == major),
                max(v[1] for v in server if v[0] == major))
    return f"{major}.{minor}.0"


# --------------------------------------------------------------------------
# Method catalog (C.6 subset implemented in Phase 1)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MethodInfo:
    name: str
    risk_class: str          # low | medium | sensitive
    mutating: bool
    sensitive: bool = False  # additionally requires an approval token

    @property
    def method_class(self) -> str:
        """Prefix class, e.g. 'fs' for 'fs.read' (grant scoping)."""
        return self.name.split(".", 1)[0]

    def to_dict(self) -> dict:
        return {"name": self.name, "risk_class": self.risk_class,
                "mutating": self.mutating, "sensitive": self.sensitive}


_CATALOG_ROWS = [
    # name,            risk,        mutating, sensitive
    ("health.ping",    "low",       False,    False),
    ("health.status",  "low",       False,    False),
    ("capabilities.get", "low",     False,    False),
    ("fs.tree",        "low",       False,    False),
    ("fs.read",        "low",       False,    False),
    ("fs.write",       "medium",    True,     False),
    ("fs.delete",      "sensitive", True,     True),
    ("proc.exec",      "medium",    True,     False),  # may escalate per-program
    ("shell.exec",     "sensitive", True,     True),
    ("op.cancel",      "medium",    True,     False),
    ("op.status",      "low",       False,    False),
    ("op.reconcile",   "low",       False,    False),
    ("metrics.get",    "low",       False,    False),
]
METHOD_CATALOG: dict = {row[0]: MethodInfo(*row) for row in _CATALOG_ROWS}

QUOTA_CLASSES = ("read", "build", "install", "network", "sensitive")
# Bounded retention: idempotency outcomes (incl. exec stdout) and used
# approval nonces must not grow for the life of a long-lived agent.
MAX_IDEMPOTENCY_RECORDS = 4096
_QUOTA_RANK = {name: i for i, name in enumerate(QUOTA_CLASSES)}
ENVELOPE_KINDS = ("request", "response", "event")


def method_info(name: str) -> MethodInfo:
    info = METHOD_CATALOG.get(name)
    if info is None:
        raise ComputeError("METHOD_NOT_SUPPORTED", f"unknown method {name!r}")
    return info


def params_hash(params: Any) -> str:
    """Canonical hash of params; audit logs store this, never raw params."""
    blob = json.dumps(params, sort_keys=True, default=str,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# Envelope build / validate (C.5)
# --------------------------------------------------------------------------

def build_envelope(kind: str, method: Optional[str] = None,
                   params: Optional[dict] = None,
                   result: Optional[dict] = None,
                   error: Optional[dict] = None,
                   request_id: Optional[str] = None,
                   seq: Optional[int] = None,
                   job_id: Optional[str] = None,
                   op_id: Optional[str] = None,
                   idempotency_key: Optional[str] = None,
                   deadline_ms: Optional[int] = None,
                   quota_class: str = "read",
                   approval_token: Optional[str] = None,
                   version: str = PROTOCOL_VERSION) -> dict:
    env = {
        "protocol": protocol_field(version),
        "kind": kind,
        "request_id": request_id or uuid.uuid4().hex,
        "seq": seq,
        "job_id": job_id,
        "op_id": op_id,
        "method": method,
        "idempotency_key": idempotency_key,
        "deadline_ms": deadline_ms,
        "quota_class": quota_class,
        "approval_token": approval_token,
        "params": params if params is not None else {},
    }
    if kind == "response":
        env["result"] = result
        env["error"] = error
    return env


def build_request(method: str, params: Optional[dict] = None, **kw) -> dict:
    return build_envelope("request", method=method, params=params, **kw)


def build_response(request: dict, result: Optional[dict] = None,
                   error: Optional[dict] = None,
                   deadline_ms: Optional[int] = None) -> dict:
    return build_envelope(
        "response", method=None, result=result, error=error,
        request_id=request.get("request_id"), seq=request.get("seq"),
        job_id=request.get("job_id"), op_id=request.get("op_id"),
        idempotency_key=request.get("idempotency_key"),
        deadline_ms=deadline_ms if deadline_ms is not None
        else request.get("deadline_ms"),
        quota_class=request.get("quota_class") or "read")


def build_event(method: str, params: Optional[dict] = None, **kw) -> dict:
    return build_envelope("event", method=method, params=params, **kw)


def validate_envelope(env: Any, expect_kind: Optional[str] = None) -> dict:
    """Structural validation; unknown *fields* ignored, unknown methods not.

    Raises ComputeError(SCHEMA_INVALID | METHOD_NOT_SUPPORTED |
    VERSION_MISMATCH).  Returns the envelope unchanged on success.
    """
    if not isinstance(env, dict):
        raise ComputeError("SCHEMA_INVALID", "envelope must be a JSON object")
    proto = env.get("protocol")
    if not isinstance(proto, str) or not proto.startswith(PROTOCOL_NAME + "/"):
        raise ComputeError("VERSION_MISMATCH", f"bad protocol field {proto!r}")
    # Major must match ours; minor skew within a major is additive (C.12).
    offered = parse_version(proto.split("/", 1)[1])
    if offered[0] != parse_version(PROTOCOL_VERSION)[0]:
        raise ComputeError("VERSION_MISMATCH",
                           f"protocol major {offered[0]} not supported")
    kind = env.get("kind")
    if kind not in ENVELOPE_KINDS:
        raise ComputeError("SCHEMA_INVALID", f"bad kind {kind!r}")
    if expect_kind is not None and kind != expect_kind:
        raise ComputeError("SCHEMA_INVALID",
                           f"expected kind {expect_kind!r}, got {kind!r}")
    if not isinstance(env.get("request_id"), str) or not env["request_id"]:
        raise ComputeError("SCHEMA_INVALID", "request_id required")
    seq = env.get("seq")
    if seq is not None and (not isinstance(seq, int) or isinstance(seq, bool)
                            or seq < 0):
        raise ComputeError("SCHEMA_INVALID", "seq must be a non-negative int")
    for key in ("job_id", "op_id", "idempotency_key", "approval_token"):
        val = env.get(key)
        if val is not None and not isinstance(val, str):
            raise ComputeError("SCHEMA_INVALID", f"{key} must be a string|null")
    deadline = env.get("deadline_ms")
    if deadline is not None and (not isinstance(deadline, int)
                                 or isinstance(deadline, bool)
                                 or deadline <= 0):
        raise ComputeError("SCHEMA_INVALID", "deadline_ms must be a positive int")
    quota = env.get("quota_class") or "read"
    if quota not in QUOTA_CLASSES:
        raise ComputeError("SCHEMA_INVALID", f"bad quota_class {quota!r}")
    if kind in ("request", "event"):
        method = env.get("method")
        if not isinstance(method, str) or not method:
            raise ComputeError("SCHEMA_INVALID", "method required")
        if kind == "request":
            method_info(method)  # METHOD_NOT_SUPPORTED for unknown methods
        if not isinstance(env.get("params", {}), dict):
            raise ComputeError("SCHEMA_INVALID", "params must be an object")
    return env


# --------------------------------------------------------------------------
# Session grant (C.3)
# --------------------------------------------------------------------------

@dataclass
class SessionGrant:
    """Capability scope for one session; enforced on every request.

    ``allowed_method_classes`` entries may be a risk class ('low'), a method
    prefix class ('fs'), a full method ('fs.read'), or '*' (all).  Empty
    means unrestricted.  ``workspace_ids`` / ``job_ids`` empty = unrestricted.
    ``expires_at`` is epoch seconds (None = no expiry).
    """
    grant_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    job_ids: tuple = ()
    workspace_ids: tuple = ()
    allowed_method_classes: tuple = ()
    quota_class_ceiling: str = "sensitive"
    expires_at: Optional[float] = None

    def to_dict(self) -> dict:
        return {"grant_id": self.grant_id, "job_ids": list(self.job_ids),
                "workspace_ids": list(self.workspace_ids),
                "allowed_method_classes": list(self.allowed_method_classes),
                "quota_class_ceiling": self.quota_class_ceiling,
                "expires_at": self.expires_at}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Optional["SessionGrant"]:
        if not data:
            return None
        return cls(grant_id=data.get("grant_id") or uuid.uuid4().hex,
                   job_ids=tuple(data.get("job_ids") or ()),
                   workspace_ids=tuple(data.get("workspace_ids") or ()),
                   allowed_method_classes=tuple(
                       data.get("allowed_method_classes") or ()),
                   quota_class_ceiling=data.get("quota_class_ceiling")
                   or "sensitive",
                   expires_at=data.get("expires_at"))

    def check(self, method: str, job_id: Optional[str] = None,
              workspace_id: Optional[str] = None,
              quota_class: str = "read",
              now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        if self.expires_at is not None and now > self.expires_at:
            raise ComputeError("AUTH_FAILED", "session grant expired")
        info = method_info(method)
        if self.allowed_method_classes:
            allowed = set(self.allowed_method_classes)
            if not (allowed & {"*", info.risk_class, info.method_class,
                               info.name}):
                raise ComputeError(
                    "POLICY_DENIED",
                    f"method {method} outside grant method classes")
        if self.workspace_ids and workspace_id not in self.workspace_ids:
            raise ComputeError("POLICY_DENIED",
                               f"workspace {workspace_id!r} outside grant")
        # A job-scoped grant requires the request to name an in-scope
        # job: omitting job_id must not bypass the scope.
        if self.job_ids and job_id not in self.job_ids:
            raise ComputeError("POLICY_DENIED",
                               f"job {job_id!r} outside grant")
        # quota_class is caller-asserted: enforce a floor derived from
        # the method itself, so claiming "read" cannot slip a mutating
        # or sensitive method under a low grant ceiling.
        floor = ("sensitive" if info.sensitive else
                 "build" if info.mutating else "read")
        effective = max((quota_class, floor),
                        key=lambda q: _QUOTA_RANK.get(q, 99))
        if _QUOTA_RANK.get(effective, 99) > \
                _QUOTA_RANK.get(self.quota_class_ceiling, -1):
            raise ComputeError(
                "POLICY_DENIED",
                f"quota_class {effective} above grant ceiling "
                f"{self.quota_class_ceiling}")


# --------------------------------------------------------------------------
# Approval tokens (C.3): HMAC-signed, method-scoped, expiring, single-use
# --------------------------------------------------------------------------

def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def mint_approval_token(secret: str, method: str, params: dict,
                        workspace_id: str = "default",
                        ceiling: Optional[float] = None,
                        approver: str = "kai",
                        ttl_seconds: float = 300,
                        job_id: Optional[str] = None,
                        now: Optional[float] = None) -> str:
    """Core-side minting (after Kai approval).  Agent only verifies.

    The token binds method + canonical params hash + workspace +
    ceiling + approver + job + expiry (A7).  ``params`` is required:
    there is no unbound approval.  ``secret`` MUST be an approval key
    distinct from the session token: whoever holds only the session
    token must not be able to mint approvals for themselves.
    ``ceiling`` caps the caller-supplied actual value at check time
    (cost estimate for billable ops, deadline_ms for proc/shell exec).
    """
    if not secret:
        raise ComputeError(
            "APPROVAL_REQUIRED",
            "no approval secret configured; approval-gated operations "
            "are denied (fail closed)")
    if not isinstance(params, dict):
        raise ComputeError("APPROVAL_REQUIRED",
                           "approval params must be a dict (exact binding)")
    if not isinstance(approver, str) or not approver.strip():
        raise ComputeError("APPROVAL_REQUIRED", "approver is required")
    try:
        bound_hash = canonical_params_hash(params)
        workspace_id = validate_workspace_id(workspace_id)
        ceiling = validate_ceiling(ceiling)
    except ApprovalBindingError as exc:
        raise ComputeError("APPROVAL_REQUIRED", str(exc)) from None
    now = time.time() if now is None else now
    payload = {"v": 2, "method": method, "job_id": job_id,
               "params_hash": bound_hash, "workspace_id": workspace_id,
               "ceiling": ceiling, "approver": approver.strip(),
               "exp": now + ttl_seconds, "nonce": secrets.token_hex(16)}
    body = _b64encode(json.dumps(payload, sort_keys=True).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"),
                   hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


# --------------------------------------------------------------------------
# Session guard: auth + replay + idempotency + grant + approval
# --------------------------------------------------------------------------

class SessionGuard:
    def __init__(self, token: str, grant: Optional[SessionGrant] = None,
                 approval_secret: Optional[str] = None) -> None:
        if not token:
            raise ValueError("session token must be non-empty")
        if approval_secret is not None and approval_secret == token:
            raise ValueError(
                "approval_secret must be distinct from the session "
                "token (a session-token holder must not self-mint "
                "approvals)")
        self._token = token
        self._approval_secret = approval_secret
        self.grant = grant          # agent-configured grant (ceiling)
        self._session_grants: list = []  # hello grants, intersected
        self.session_epoch = uuid.uuid4().hex
        self._last_seq = -1
        self._idempotency: OrderedDict = OrderedDict()  # bounded, FIFO
        self._used_approval_nonces: dict = {}  # nonce -> expiry epoch
        self._lock = threading.Lock()

    # -- auth -------------------------------------------------------------
    def authenticate(self, presented: Optional[str]) -> None:
        if not presented or not hmac.compare_digest(
                str(presented), self._token):
            raise ComputeError("AUTH_FAILED", "bad session token")

    # -- replay -----------------------------------------------------------
    def check_seq(self, seq: Optional[int]) -> None:
        """Monotonic seq: duplicates / out-of-order are replay (C.3)."""
        if seq is None:
            raise ComputeError("SCHEMA_INVALID", "seq required")
        with self._lock:
            if seq <= self._last_seq:
                raise ComputeError(
                    "POLICY_DENIED",
                    f"replayed/out-of-order seq {seq} (last {self._last_seq})")
            self._last_seq = seq

    @property
    def last_seq(self) -> int:
        return self._last_seq

    # -- grant ------------------------------------------------------------
    def add_session_grant(self, grant: Optional[SessionGrant]) -> None:
        """Record a hello grant.  Grants only ever intersect: the
        agent-configured grant and every hello grant are all checked,
        so a hello can narrow but never widen the configured scope."""
        if grant is not None:
            self._session_grants.append(grant)

    @property
    def grant_id(self) -> Optional[str]:
        if self._session_grants:
            return self._session_grants[-1].grant_id
        return self.grant.grant_id if self.grant else None

    def check_grant(self, method: str, job_id: Optional[str] = None,
                    workspace_id: Optional[str] = None,
                    quota_class: str = "read") -> None:
        for grant in [self.grant, *self._session_grants]:
            if grant is not None:
                grant.check(method, job_id=job_id,
                            workspace_id=workspace_id,
                            quota_class=quota_class)

    # -- idempotency ------------------------------------------------------
    def check_idempotency(self, key: Optional[str], method: str,
                          params: dict) -> Optional[dict]:
        """Return the recorded outcome for a replay, else None.

        Mutating methods without a key are rejected (C.5).  Same key with
        different method/params is IDEMPOTENCY_CONFLICT.
        """
        info = method_info(method)
        if info.mutating and not key:
            raise ComputeError(
                "SCHEMA_INVALID",
                f"mutating method {method} requires idempotency_key")
        if not key:
            return None
        with self._lock:
            record = self._idempotency.get(key)
        if record is None:
            return None
        rec_method, rec_hash, outcome = record
        if rec_method != method or rec_hash != params_hash(params):
            raise ComputeError(
                "IDEMPOTENCY_CONFLICT",
                "idempotency_key replayed with different method/params")
        return outcome

    def record_idempotency(self, key: Optional[str], method: str,
                           params: dict, outcome: dict) -> None:
        if not key:
            return
        with self._lock:
            self._idempotency.setdefault(
                key, (method, params_hash(params), outcome))
            while len(self._idempotency) > MAX_IDEMPOTENCY_RECORDS:
                self._idempotency.popitem(last=False)

    def idempotency_record(self, key: str) -> Optional[dict]:
        with self._lock:
            record = self._idempotency.get(key)
        return record[2] if record else None

    # -- approval ---------------------------------------------------------
    def check_approval(self, method: str, token: Optional[str],
                       job_id: Optional[str] = None,
                       now: Optional[float] = None,
                       params: Optional[dict] = None,
                       workspace_id: Optional[str] = None,
                       ceiling_value: Optional[float] = None) -> None:
        """Verify + consume a single-use exact-bound approval token.

        Fail closed on: missing/unbound (pre-A7) tokens, bad signature
        (forgery), method/job/workspace mismatch, params hash mismatch
        (cross-parameter use), ceiling exceeded or unverifiable, expiry,
        and replay.  The nonce is consumed only on success, so a
        cross-parameter attempt does not burn the legitimate token.
        """
        if not self._approval_secret:
            raise ComputeError(
                "APPROVAL_REQUIRED",
                f"{method} requires an approval token but no approval "
                "secret is configured on the agent (fail closed)")
        if not token:
            raise ComputeError("APPROVAL_REQUIRED",
                               f"{method} requires an approval token")
        if params is None or workspace_id is None:
            raise ComputeError(
                "APPROVAL_REQUIRED",
                "approval check requires exact params + workspace "
                "(unbound approval checks are refused)")
        now = time.time() if now is None else now
        try:
            body, sig = token.rsplit(".", 1)
            expected = hmac.new(self._approval_secret.encode("utf-8"),
                                body.encode("ascii"),
                                hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                raise ValueError("bad signature")
            payload = json.loads(_b64decode(body).decode("utf-8"))
        except Exception:
            raise ComputeError("APPROVAL_REQUIRED",
                               "invalid approval token (forgery rejected)")
        if not isinstance(payload, dict) or payload.get("v") != 2 \
                or not payload.get("params_hash") \
                or not payload.get("workspace_id") \
                or not payload.get("approver"):
            raise ComputeError(
                "APPROVAL_REQUIRED",
                "approval token is not exact-bound (params/workspace/"
                "approver missing); refused")
        if payload.get("method") != method:
            raise ComputeError(
                "APPROVAL_REQUIRED",
                f"approval token scoped to {payload.get('method')!r}, "
                f"not {method!r}")
        if payload.get("job_id") is not None \
                and payload["job_id"] != job_id:
            raise ComputeError("APPROVAL_REQUIRED",
                               "approval token scoped to another job")
        if payload["workspace_id"] != workspace_id:
            raise ComputeError(
                "APPROVAL_REQUIRED",
                "approval token bound to another workspace")
        try:
            actual_hash = canonical_params_hash(params)
        except ApprovalBindingError as exc:
            raise ComputeError("APPROVAL_REQUIRED", str(exc)) from None
        if not hmac.compare_digest(actual_hash, payload["params_hash"]):
            raise ComputeError(
                "APPROVAL_REQUIRED",
                "approval token bound to different parameters "
                "(cross-parameter use refused)")
        ceiling = payload.get("ceiling")
        if ceiling is not None:
            if ceiling_value is None:
                raise ComputeError(
                    "APPROVAL_REQUIRED",
                    "approval has a ceiling but no actual value was "
                    "supplied to check it against")
            try:
                ceiling = validate_ceiling(ceiling)
                actual = validate_ceiling(ceiling_value, "ceiling_value")
            except ApprovalBindingError as exc:
                raise ComputeError("APPROVAL_REQUIRED", str(exc)) from None
            if actual is not None and ceiling is not None \
                    and actual > ceiling:
                raise ComputeError(
                    "APPROVAL_REQUIRED",
                    f"actual {actual} exceeds approved ceiling {ceiling}")
        if now > float(payload.get("exp", 0)):
            raise ComputeError("APPROVAL_EXPIRED", "approval token expired")
        nonce = payload.get("nonce")
        with self._lock:
            # Prune expired nonces (their tokens fail expiry anyway);
            # unexpired ones are never evicted (replay protection).
            expired = [n for n, exp in self._used_approval_nonces.items()
                       if now > exp]
            for n in expired:
                del self._used_approval_nonces[n]
            if nonce in self._used_approval_nonces:
                raise ComputeError("APPROVAL_REQUIRED",
                                   "approval token already used (single-use)")
            self._used_approval_nonces[nonce] = float(payload.get("exp", 0))

    def require_approval_if_sensitive(
            self, method: str, token: Optional[str],
            job_id: Optional[str] = None,
            params: Optional[dict] = None,
            workspace_id: Optional[str] = None,
            ceiling_value: Optional[float] = None) -> None:
        if method_info(method).sensitive:
            self.check_approval(method, token, job_id=job_id,
                                params=params, workspace_id=workspace_id,
                                ceiling_value=ceiling_value)


# --------------------------------------------------------------------------
# Handshake messages (C.4)
# --------------------------------------------------------------------------

def build_hello(token: str, protocol_versions=(PROTOCOL_VERSION,),
                nonce: Optional[str] = None,
                grant: Optional[SessionGrant] = None,
                core_version: str = "1.2.0") -> dict:
    return {"kind": "hello", "protocol": PROTOCOL_NAME,
            "protocol_versions": list(protocol_versions),
            "core_version": core_version,
            "nonce": nonce or secrets.token_hex(16),
            "token": token,
            "session_grant": grant.to_dict() if grant else None}
