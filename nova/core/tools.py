"""Tool registry and the execution boundary (plan v1.4 §12, hardened v1.1).

Every tool call passes through exactly one gate:
1. Actor + emergency-stop check (unknown actors denied).
2. Registry lookup — unknown tools hard-fail; disabled tools are denied.
3. Schema-based validation of structured arguments (v1.1) — before any
   approval is queued or handler runs; signature binding is never the guard.
4. Autonomy gate by actor and risk class (sensitive always needs approval).
5. Approval queue with args pinned at queue time, expiring, CAS-claimed so
   concurrent approvals cannot double-execute.
6. A durable `operations` record BEFORE execution, deduplicated by
   idempotency_key = hash(tool, canonical args, intent_id).
7. Cooperative cancellation (v1.1): emergency stop cancels in-flight
   handlers via tokens (and cancels their asyncio tasks) and distinguishes
   interrupted-before-effect (cancelled) from effect-may-have-occurred
   (interrupted / verify-first). Interrupted ops with a verify callable are
   verify-resolved promptly, not only at restart.
8. Verify-before-retry recovery under an atomic lease claim (encoded in the
   existing ``outcome`` column; the schema CHECK has no 'recovering' state),
   re-running the full gate before any re-execution; audit log before and
   after, incl. denials.
9. A configurable per-tool execution timeout. On timeout the operation is
   interrupted (effect may have occurred); a synchronous handler thread
   cannot be killed and is abandoned -- it may still produce its effect
   later, which is why the op stays verify-first instead of being marked
   cancelled/failed. An abandoned-handler lease delays recovery re-runs
   and is heartbeat-renewed for as long as the abandoned handler is
   actually alive, so lease expiry alone never reclaims a live handler.
"""

from __future__ import annotations

import asyncio
import contextvars
import datetime as _dt
import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nova.config import AgentConfig
from nova.core.actor_auth import ActorAuthError
from nova.core.cancellation import CancellationToken, OperationCancelled
from nova.core.schema_validation import SchemaError, validate_args, validate_schema
from nova.core.tool_docs import apply_tool_docs
from nova.db import Database

logger = logging.getLogger(__name__)

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
APPROVAL_TTL_HOURS = 24
VALID_ACTORS = ("user", "user_delegated", "agent")
VALID_RISK = ("low", "medium", "sensitive")


class ToolError(RuntimeError):
    pass


class UnknownTool(ToolError):
    pass


class ToolDisabled(ToolError):
    pass


class PermissionDenied(ToolError):
    pass


class EmergencyStopped(ToolError):
    pass


class InvalidArguments(ToolError, ValueError):
    pass


class ToolTimeout(ToolError):
    """Handler exceeded its execution timeout; outcome is unknown."""


class InvalidHandlerArguments(InvalidArguments):
    """Argument binding failed before the handler body ran (pre-effect)."""


class ApprovalRequired(ToolError):
    def __init__(self, op_id: str, message: str = "") -> None:
        super().__init__(message or f"operation {op_id} requires user approval")
        self.op_id = op_id


@dataclass
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., Any]
    risk_class: str = "low"          # low | medium | sensitive
    idempotent: bool = False
    provider_idempotency: str | None = None
    verify: Callable[[dict], str] | None = None   # 'done' | 'absent' | 'unknown'
    metadata: dict = field(default_factory=dict)
    input_schema: dict | None = None  # JSON-schema-style arg validation (v1.1)
    timeout_seconds: float | None = None  # per-tool execution timeout override
    # Optional per-call risk escalation: callable(args) ->
    # (risk_class, category, summary) | None.  Lets run_command stay
    # medium for declared local commands but sensitive (per-action
    # approval, exact argv shown) for network/install categories.
    # It may only ESCALATE, never lower the static risk_class.
    dynamic_risk: Callable[[dict], Any] | None = None


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def canonical_args(args: dict) -> str:
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


def idempotency_key(tool_name: str, args: dict, intent_id: str) -> str:
    payload = f"{tool_name}|{canonical_args(args)}|{intent_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# -- built-in notes tools (sandboxed under config.notes_dir) ------------------

_MAX_NOTE_BYTES = 200_000


_HASHED_NOTE_RE = re.compile(r"^(?P<slug>[A-Za-z0-9][A-Za-z0-9\-_ ]*)"
                             r"~(?P<digest>[0-9a-f]{16})$")


def _slug_and_path(root: Path, title: str) -> tuple[Path, Path]:
    """Return (path for this exact title, legacy plain-slug path).

    Slugification is lossy ("a!" and "a?" both slugify to "a_"), so a lossy
    title gets a deterministic ``<slug>~<title-hash>.md`` filename. The ``~``
    cannot appear in any slug (slug charset is alnum/-/_/space), so a hashed
    name can never collide with the plain filename of an exact title either.
    A title containing uppercase is hashed too: "Title" and "title" are
    distinct notes but the same plain filename on case-insensitive
    filesystems (Windows/default macOS), where they would overwrite each
    other. Only an exact all-lowercase slug keeps its plain ``<slug>.md``
    name. The legacy path is the pre-fix plain name, used only as a
    read/verify fallback.

    The ``<slug>~<hash>`` stem that ``note_list`` returns is itself a
    readable/writable address for that note (round-trip): passing it back
    as the title resolves to the same file instead of being re-slugified
    (``~`` -> ``_``) into a different, missing note.
    """
    if ".." in title or "/" in title or "\\" in title:
        raise PermissionDenied("sandbox escape blocked")
    root_resolved = root.resolve()
    if _HASHED_NOTE_RE.match(title):
        addressed = (root_resolved / f"{title}.md").resolve()
        if os.path.commonpath([str(addressed), str(root_resolved)]) \
                != str(root_resolved):
            raise PermissionDenied("sandbox escape blocked")
        return addressed, addressed
    slug = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip()
    if not slug:
        raise ToolError("note title must not be empty")
    plain = (root_resolved / f"{slug}.md").resolve()
    if os.path.commonpath([str(plain), str(root_resolved)]) != str(root_resolved):
        raise PermissionDenied("sandbox escape blocked")
    if slug == title and title.casefold() == title:
        return plain, plain
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
    hashed = (root_resolved / f"{slug}~{digest}.md").resolve()
    if os.path.commonpath([str(hashed), str(root_resolved)]) != str(root_resolved):
        raise PermissionDenied("sandbox escape blocked")
    return hashed, plain


def _sandbox_path(root: Path, title: str) -> Path:
    return _slug_and_path(root, title)[0]


class BuiltinTools:
    def __init__(self, notes_dir: str | Path) -> None:
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def note_write(self, title: str = "note", content: str = "",
                   cancellation_token: CancellationToken | None = None) -> dict:
        if cancellation_token is not None:
            cancellation_token.checkpoint()  # no effect yet
        if not isinstance(title, str) or not isinstance(content, str):
            raise InvalidArguments("note title and content must be strings")
        # The byte cap is authoritative: the schema maxLength counts
        # characters (JSON Schema), so multibyte content can pass the
        # schema yet exceed the byte budget and is rejected here,
        # before any effect.
        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_NOTE_BYTES:
            raise InvalidArguments(
                f"note content too large: {len(encoded)} bytes "
                f"(limit {_MAX_NOTE_BYTES} bytes)")
        path = _sandbox_path(self.notes_dir, title)
        if cancellation_token is not None:
            # Last checkpoint immediately before the effect boundary.
            cancellation_token.checkpoint()
            cancellation_token.mark_effect_started()
        tmp = path.with_suffix(f".tmp-{uuid.uuid4().hex[:8]}")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)  # atomic; no partial notes
        except BaseException:
            # Never leak the temp file on write/replace failure.
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return {"path": str(path), "bytes": len(encoded)}

    def note_read(self, title: str = "note",
                  cancellation_token: CancellationToken | None = None) -> dict:
        if cancellation_token is not None:
            cancellation_token.checkpoint()  # read-only: never an effect
        path, legacy = _slug_and_path(self.notes_dir, title)
        if not path.exists() and legacy != path and legacy.exists():
            path = legacy  # note written before slug disambiguation
        if not path.exists():
            raise ToolError(f"note {title!r} does not exist")
        return {"title": title, "content": path.read_text(encoding="utf-8")}

    def note_list(self, cancellation_token: CancellationToken | None = None) -> list[str]:
        if cancellation_token is not None:
            cancellation_token.checkpoint()
        return sorted(p.stem for p in self.notes_dir.glob("*.md"))

    def note_verify(self, args: dict) -> str:
        path, legacy = _slug_and_path(self.notes_dir, str(args.get("title", "")))
        expected = args.get("content")
        if path.exists():
            if expected is None or path.read_text(encoding="utf-8") == expected:
                return "done"
            return "unknown"
        if legacy != path and legacy.exists() and expected is not None \
                and legacy.read_text(encoding="utf-8") == expected:
            return "done"  # written under the pre-fix plain slug name
        return "absent"


_NOTE_WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 1, "maxLength": 200},
        "content": {"type": "string", "maxLength": _MAX_NOTE_BYTES},
    },
    "required": ["title", "content"],
    "additionalProperties": False,
}
_NOTE_READ_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 200}},
    "required": ["title"],
    "additionalProperties": False,
}
_NOTE_LIST_SCHEMA = {"type": "object", "properties": {},
                     "additionalProperties": False}


# Reserved outcome-envelope keys. A handler result containing any of
# these is wrapped in {"_nova_result": ...} before storage so user data
# can never be mistaken for a lease / completion envelope (and vice
# versa) when the outcome column is read back.
_RESERVED_OUTCOME_KEYS = frozenset({
    "_nova_lease", "_nova_result", "_nova_completed_after_cancel_request",
    "completed_after_cancel_request"})
_LEASE_KINDS = frozenset({"execution", "recovery", "abandoned_handler"})


def _strict_lease(data: object) -> dict | None:
    """Lease dict only for the exact envelope shape this module writes.

    A handler result like {"_nova_lease": {...arbitrary...}} (stored
    before envelope escaping, or written by other code) is user data,
    not a lease, unless it matches the full shape exactly.
    """
    if not isinstance(data, dict) or set(data) != {"_nova_lease"}:
        return None
    lease = data["_nova_lease"]
    if not isinstance(lease, dict) or set(lease) != {
            "kind", "owner", "expires_at", "previous_outcome"}:
        return None
    if lease["kind"] not in _LEASE_KINDS:
        return None
    if not isinstance(lease["owner"], str) or not lease["owner"]:
        return None
    expires = lease["expires_at"]
    if isinstance(expires, bool) or not isinstance(expires, (int, float)) \
            or not math.isfinite(float(expires)):
        return None
    return lease


def unwrap_operation_outcome(outcome: object) -> tuple[Any, bool]:
    """Decode a stored operations.outcome.

    Returns (result, completed_after_cancel_request). Lease envelopes
    unwrap to their previous outcome, escaped handler results unwrap
    to the exact handler value, and the completion envelope unwraps
    to its result with the flag set. Anything else (verified/user
    resolution records, plain handler results, non-JSON text) is
    returned as-is.
    """
    if outcome is None:
        return None, False
    data = outcome
    if isinstance(outcome, str):
        if not outcome:
            return None, False
        try:
            data = json.loads(outcome)
        except ValueError:
            return outcome, False
    lease = _strict_lease(data)
    if lease is not None:
        return unwrap_operation_outcome(lease["previous_outcome"])
    if isinstance(data, dict) and set(data) == {"_nova_result"}:
        return data["_nova_result"], False
    if isinstance(data, dict) and set(data) == {
            "_nova_completed_after_cancel_request"}:
        inner = data["_nova_completed_after_cancel_request"]
        if isinstance(inner, dict) and set(inner) == {"result"}:
            return inner["result"], True
    if isinstance(data, dict) and set(data) == {
            "result", "completed_after_cancel_request"} \
            and data["completed_after_cancel_request"] is True:
        # Legacy completion wrapper written before envelope escaping.
        return data["result"], True
    return data, False


def _encode_handler_result(result: Any,
                           completed_after_cancel: bool = False) -> Any:
    if completed_after_cancel:
        # Legacy wrapper shape; unambiguous because a handler result
        # containing this key is _nova_result-escaped above/below.
        return {"result": result, "completed_after_cancel_request": True}
    if isinstance(result, dict) and _RESERVED_OUTCOME_KEYS & set(result):
        return {"_nova_result": result}
    return result


class ToolRegistry:
    """Execution boundary. All tool calls — user or agent — go through execute()."""

    # Defaults; overridable per-registry, per-tool (ToolSpec.timeout_seconds)
    # or via config attributes tool_execution_timeout_seconds /
    # tool_recovery_lease_seconds (getattr, so no config-schema change).
    DEFAULT_TIMEOUT_SECONDS = 60.0
    DEFAULT_LEASE_SECONDS = 300.0

    def __init__(self, config: AgentConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self._tools: dict[str, ToolSpec] = {}
        self._active: dict[str, CancellationToken] = {}
        self._active_tasks: dict[str, tuple[Any, Any]] = {}
        self.execution_timeout_seconds: float | None = None
        self.recovery_lease_seconds: float | None = None
        # F-B7: when set (AgentCore wires it in production), privileged
        # actor kinds (user / user_delegated) must present a valid
        # server-minted actor token; a bare string is refused.
        self.actor_authority = None
        # Session-scoped approval memory (Kai 2026-12-31): category ->
        # expiry epoch.  In-memory only (dies with the process =
        # session), audited on grant/revoke/use, revocable.  Sensitive
        # / network / install / destructive / push categories can
        # never be session-remembered (enforced in grant + gate).
        self._session_approvals: dict[str, float] = {}
        # M16: abandoned-handler lease heartbeats, op_id ->
        # (daemon thread, cancellation token, lease owner).  A thread
        # (not an asyncio task) so renewal survives the execution
        # task/loop ending while a sync handler thread runs on.
        self._abandoned_heartbeats: dict[str, tuple] = {}
        self._abandoned_lock = threading.Lock()

    def _timeout_for(self, spec: ToolSpec) -> float:
        for value in (spec.timeout_seconds, self.execution_timeout_seconds,
                      getattr(self.config, "tool_execution_timeout_seconds", None),
                      getattr(self.config, "tool_timeout_seconds", None)):
            if value is not None:
                if isinstance(value, bool) \
                        or not isinstance(value, (int, float)) \
                        or not math.isfinite(float(value)) or value <= 0:
                    raise ToolError(f"invalid tool timeout {value!r}")
                return float(value)
        return self.DEFAULT_TIMEOUT_SECONDS

    def _lease_seconds(self) -> float:
        for value in (self.recovery_lease_seconds,
                      getattr(self.config, "tool_recovery_lease_seconds", None)):
            if value is not None:
                try:
                    return max(0.05, float(value))
                except (TypeError, ValueError):
                    return self.DEFAULT_LEASE_SECONDS
        return self.DEFAULT_LEASE_SECONDS

    # -- registry ---------------------------------------------------------

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not TOOL_NAME_RE.match(spec.name):
            raise ToolError(
                "tool name must match [A-Za-z0-9_-]+ (no spaces or markup)")
        if spec.risk_class not in VALID_RISK:
            raise ToolError(f"invalid risk_class {spec.risk_class!r}")
        if spec.timeout_seconds is not None and (
                isinstance(spec.timeout_seconds, bool)
                or not isinstance(spec.timeout_seconds, (int, float))
                or not math.isfinite(float(spec.timeout_seconds))
                or spec.timeout_seconds <= 0):
            raise ToolError(
                f"invalid timeout_seconds for {spec.name}: {spec.timeout_seconds!r}")
        # ACI: builtin tools get the rich model-facing documentation
        # from tool_docs (description + parameter descriptions only;
        # handler/risk/schema semantics unchanged).  Custom/MCP tools
        # keep their author-provided description.
        spec.description, spec.input_schema = apply_tool_docs(
            spec.name, spec.description, spec.input_schema)
        if spec.input_schema is not None:
            try:
                validate_schema(spec.input_schema)
            except SchemaError as exc:
                raise ToolError(f"invalid input_schema for {spec.name}: {exc}") from exc
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        """Remove a tool and its permission row (MCP disconnect path)."""
        self._tools.pop(name, None)
        self.db.execute("DELETE FROM tool_permissions WHERE tool_name = ?", (name,))

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def validate_args(self, tool_name: str, args: dict) -> None:
        """Schema-validate args for a registered tool (raises InvalidArguments)."""
        spec = self._tools.get(tool_name)
        if spec is None:
            raise UnknownTool(tool_name)
        if not isinstance(args, dict):
            raise InvalidArguments(f"{tool_name}: arguments must be an object")
        try:
            validate_args(args, spec.input_schema)
        except SchemaError as exc:
            raise InvalidArguments(f"{tool_name}: {exc}") from exc

    def list_tools(self) -> list[dict]:
        rows = {r["tool_name"]: r for r in self.db.query("SELECT * FROM tool_permissions")}
        out = []
        for name, spec in sorted(self._tools.items()):
            perm = rows.get(name)
            out.append({
                "name": name,
                "description": spec.description,
                "risk_class": spec.risk_class,
                "idempotent": spec.idempotent,
                "allowed": bool(perm["allowed"]) if perm else False,
                "source": spec.metadata.get("source", "builtin"),
                "input_schema": spec.input_schema,
            })
        return out

    def set_permission(self, name: str, allowed: bool) -> None:
        """User-controlled enable/disable. Autonomy can never grant this."""
        if name not in self._tools:
            raise UnknownTool(name)
        self.db.execute(
            "INSERT INTO tool_permissions(tool_name, allowed, risk_class, updated_at) "
            "VALUES(?,?,?,?) "
            "ON CONFLICT(tool_name) DO UPDATE SET allowed = excluded.allowed,"
            " risk_class = excluded.risk_class, updated_at = excluded.updated_at",
            (name, 1 if allowed else 0, self._tools[name].risk_class, _now()),
        )
        self._audit("user", "tool_permission", f"{name} allowed={allowed}")

    def is_allowed(self, name: str) -> bool:
        row = self.db.query_one(
            "SELECT allowed FROM tool_permissions WHERE tool_name = ?", (name,)
        )
        return bool(row and row["allowed"])

    def register_builtins(self) -> None:
        builtins = BuiltinTools(self.config.notes_dir)
        specs = [
            ToolSpec("note_write", "Write or overwrite a personal note "
                     "(markdown, max 200000 bytes).",
                     builtins.note_write, risk_class="low", idempotent=True,
                     verify=builtins.note_verify, input_schema=_NOTE_WRITE_SCHEMA),
            ToolSpec("note_read", "Read one personal note.", builtins.note_read,
                     risk_class="low", idempotent=True,
                     input_schema=_NOTE_READ_SCHEMA),
            ToolSpec("note_list", "List personal note titles.", builtins.note_list,
                     risk_class="low", idempotent=True,
                     input_schema=_NOTE_LIST_SCHEMA),
        ]
        for spec in specs:
            self.register(spec)
            # Seed permission ONLY when no row exists: an explicit user
            # disable must survive restarts (review H1).
            row = self.db.query_one(
                "SELECT allowed FROM tool_permissions WHERE tool_name = ?",
                (spec.name,))
            if row is None:
                self.set_permission(spec.name, True)

    # -- audit --------------------------------------------------------------

    def _audit(self, actor: str, action: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) VALUES(?,?,?,?)",
            (actor, action, detail, _now()),
        )

    # -- dynamic risk / session approvals / batch ---------------------------

    _RISK_RANK = {"low": 0, "medium": 1, "sensitive": 2}
    #: Categories that must ALWAYS get explicit per-action approval.
    NEVER_SESSION_CATEGORIES = frozenset({
        "sensitive", "network", "install", "destructive", "push",
        "system-install", "delete", "purge"})
    SESSION_CATEGORIES = frozenset({"low", "medium", "read", "build", "test"})
    SESSION_APPROVAL_MAX_TTL = 12 * 3600.0

    def _effective_risk(self, spec: ToolSpec, args: dict):
        """(risk_class, category, summary); dynamic may only escalate."""
        risk, category, summary = spec.risk_class, spec.risk_class, ""
        if spec.dynamic_risk is not None:
            try:
                dyn = spec.dynamic_risk(args)
            except Exception as exc:  # fail closed: approval, not allow
                return "sensitive", "sensitive", f"risk check failed: {exc}"
            if dyn:
                d_risk, d_cat, d_sum = dyn
                if d_risk in self._RISK_RANK and \
                        self._RISK_RANK[d_risk] > self._RISK_RANK[risk]:
                    risk = d_risk
                category = str(d_cat or category)
                summary = str(d_sum or "")
                if category in self.NEVER_SESSION_CATEGORIES:
                    risk = "sensitive"
        return risk, category, summary

    def grant_session_approval(self, category: str,
                               ttl_seconds: float = 4 * 3600.0) -> dict:
        """Kai-only (dashboard enforces actor/step-up): remember a
        low/medium category for this session.  Sensitive, network,
        install, destructive and push categories are refused here
        AND in the gate, so no caller can session-remember them."""
        cat = str(category or "").strip().lower()
        if cat in self.NEVER_SESSION_CATEGORIES or \
                cat not in self.SESSION_CATEGORIES:
            raise PermissionDenied(
                f"category {cat!r} cannot be session-remembered; "
                "sensitive/network/install/destructive/push always "
                "need explicit per-action approval")
        if isinstance(ttl_seconds, bool) or not isinstance(
                ttl_seconds, (int, float)) or not math.isfinite(
                float(ttl_seconds)) or ttl_seconds <= 0:
            raise ToolError("ttl_seconds must be a positive number")
        ttl = min(float(ttl_seconds), self.SESSION_APPROVAL_MAX_TTL)
        expires = _dt.datetime.now(_dt.timezone.utc).timestamp() + ttl
        self._session_approvals[cat] = expires
        self._audit("user", "session_approval_granted",
                    f"category={cat} ttl_seconds={ttl:.0f}")
        return {"category": cat, "ttl_seconds": ttl,
                "expires_at": _dt.datetime.fromtimestamp(
                    expires, _dt.timezone.utc).isoformat(timespec="seconds")}

    def revoke_session_approval(self, category: str) -> dict:
        cat = str(category or "").strip().lower()
        existed = self._session_approvals.pop(cat, None) is not None
        self._audit("user", "session_approval_revoked",
                    f"category={cat} existed={existed}")
        return {"category": cat, "revoked": existed}

    def list_session_approvals(self) -> list[dict]:
        now = _dt.datetime.now(_dt.timezone.utc).timestamp()
        out = []
        for cat, expires in sorted(self._session_approvals.items()):
            if expires <= now:
                continue
            out.append({"category": cat,
                        "expires_at": _dt.datetime.fromtimestamp(
                            expires, _dt.timezone.utc).isoformat(
                                timespec="seconds"),
                        "seconds_remaining": int(expires - now)})
        return out

    def _session_approved(self, category: str, risk_class: str) -> bool:
        if risk_class == "sensitive" or \
                category in self.NEVER_SESSION_CATEGORIES:
            return False
        expires = self._session_approvals.get(category)
        if expires is None:
            # A medium grant also covers its read/build/test subcats
            # only when explicitly granted; no implicit widening.
            return False
        if expires <= _dt.datetime.now(_dt.timezone.utc).timestamp():
            self._session_approvals.pop(category, None)
            self._audit("system", "session_approval_expired",
                        f"category={category}")
            return False
        return True

    @staticmethod
    def batch_plan_hash(ops: list[dict]) -> str:
        """Hash binding a batch approval to the exact op set + args."""
        from nova.approval_binding import canonical_params_hash
        return canonical_params_hash([
            {"id": o["id"], "tool_name": o["tool_name"],
             "args": json.loads(o["args_json"])}
            for o in sorted(ops, key=lambda o: o["id"])])

    @staticmethod
    def _recorded_op_result(op: dict) -> dict:
        """Per-op batch entry for an op that is no longer awaiting
        approval: its recorded outcome, never a re-execution (M15)."""
        state = op["state"]
        value, completed = unwrap_operation_outcome(op.get("outcome"))
        entry: dict = {"op_id": op["id"], "state": state,
                       "ok": state == "done", "already_executed": True,
                       "duplicate": True}
        if state == "done":
            entry["result"] = value
            if completed:
                entry["completed_after_cancel_request"] = True
        elif isinstance(value, dict):
            error = value.get("error") or value.get("cancelled") \
                or value.get("interrupted") or value.get("reason")
            if error:
                entry["error"] = str(error)
            entry["outcome"] = value
        elif value is not None:
            entry["outcome"] = value
        return entry

    async def approve_batch(self, op_ids: list,
                            expected_plan_hash: str) -> dict:
        """Approve a batch (e.g. one goal's queued steps) in one action.

        Bound to the exact set + args via plan hash: an unlisted or
        mutated action cannot ride along.  Sensitive/network/install
        ops still awaiting approval are refused for batching
        (per-action approval only) and refuse the WHOLE batch before
        anything new executes, so nothing partially smuggles through.

        Partial failure / idempotent re-approval (M15): ops execute
        sequentially and execution stops at the first NEW failure or
        non-done outcome (later steps may depend on it), but the
        caller always gets per-op ``results`` instead of a bare
        exception losing which ops completed.  Re-approving the same
        batch (same ids + plan hash) returns the recorded outcome
        for ops already executed -- done, failed, cancelled,
        interrupted or needs_review -- without re-executing them,
        and resumes past terminal outcomes with any ops still
        awaiting approval (non-terminal recorded outcomes stop the
        batch until review is resolved).  Hash and
        sensitive checks still bind the whole set on every call.

        Return shape is backward compatible (``approved`` /
        ``results`` / ``plan_hash``; the dashboard ignores the body
        beyond success) with additive fields: ``partial``,
        ``complete``, ``executed``, ``already_executed``, ``failed``
        and per-result ``ok`` / ``already_executed`` /
        ``not_attempted`` / ``error``.  ``approved`` counts ops in
        state ``done`` (including recorded ones on a retry).
        """
        if not isinstance(op_ids, list) or not op_ids or \
                len(op_ids) > 50 or len(set(op_ids)) != len(op_ids) or \
                not all(isinstance(i, str) and i for i in op_ids):
            raise ToolError("op_ids must be 1-50 unique operation ids")
        self._expire_stale_approvals()
        ops = []
        for op_id in op_ids:
            # Any state: already-executed ops are part of a legitimate
            # batch retry and must hash-bind exactly like queued ones.
            op = self.db.query_one(
                "SELECT * FROM operations WHERE id = ?", (op_id,))
            if not op:
                raise ToolError(f"no operation {op_id!r}")
            ops.append(dict(op))
        if self.batch_plan_hash(ops) != expected_plan_hash:
            self._audit("user", "batch_approval_denied",
                        "plan hash mismatch (set or args changed)")
            raise PermissionDenied(
                "batch plan hash mismatch: the operation set or "
                "arguments changed since review; re-review the batch")
        for op in ops:
            if op["state"] != "awaiting_approval":
                continue  # recorded outcome only; nothing executes
            spec = self._tools.get(op["tool_name"])
            args = json.loads(op["args_json"])
            risk, category, _ = (self._effective_risk(spec, args)
                                 if spec else ("sensitive", "sensitive", ""))
            if risk == "sensitive" or op["risk_class"] == "sensitive" or \
                    category in self.NEVER_SESSION_CATEGORIES:
                self._audit("user", "batch_approval_denied",
                            f"{op['tool_name']} op={op['id']} category="
                            f"{category} is per-action only")
                raise PermissionDenied(
                    f"operation {op['id']} ({op['tool_name']}, "
                    f"{category}) requires explicit per-action approval "
                    "and cannot be batch-approved")
        self._audit("user", "batch_approval_granted",
                    f"ops={len(ops)} plan_hash={expected_plan_hash[:12]}")
        results: list[dict] = []
        executed = 0
        stopped = False
        for op in ops:
            # Re-read: state may have moved since validation
            # (concurrent approval, emergency stop, expiry).
            current = self.db.query_one(
                "SELECT * FROM operations WHERE id = ?", (op["id"],))
            if current is None:
                results.append({"op_id": op["id"], "state": "failed",
                                "ok": False, "already_executed": False,
                                "error": "operation no longer exists"})
                stopped = True
                continue
            current = dict(current)
            if stopped:
                if current["state"] == "awaiting_approval":
                    results.append({"op_id": op["id"],
                                    "state": "awaiting_approval",
                                    "ok": False, "already_executed": False,
                                    "not_attempted": True})
                else:
                    results.append(self._recorded_op_result(current))
                continue
            if current["state"] != "awaiting_approval":
                # Recorded outcome; a retry resumes past terminal
                # outcomes (a prior failure must not brick the
                # remaining ops forever) but stops at non-terminal
                # ones (running/interrupted/needs_review: effect
                # unknown, resolve review first, then re-approve).
                results.append(self._recorded_op_result(current))
                if current["state"] not in ("done", "failed", "cancelled"):
                    stopped = True
                continue
            executed += 1
            try:
                outcome = await self.approve_operation(op["id"])
            except asyncio.CancelledError:
                # Caller cancellation propagates; the batch can be
                # re-approved to read recorded outcomes + resume.
                raise
            except Exception as exc:  # noqa: BLE001 -- per-op reporting
                row = self.db.query_one(
                    "SELECT * FROM operations WHERE id = ?", (op["id"],))
                if row is not None and row["state"] != "awaiting_approval":
                    entry = self._recorded_op_result(dict(row))
                    entry["already_executed"] = False
                    entry.pop("duplicate", None)
                else:
                    entry = {"op_id": op["id"],
                             "state": row["state"] if row
                             else "awaiting_approval",
                             "ok": False, "already_executed": False}
                entry["ok"] = False
                entry["error"] = str(exc)
                entry["error_type"] = type(exc).__name__
                results.append(entry)
                stopped = True
                continue
            entry = dict(outcome)
            entry.setdefault("op_id", op["id"])
            entry["ok"] = entry.get("state") == "done"
            entry["already_executed"] = False
            results.append(entry)
            if not entry["ok"]:
                # Interrupted/cancelled/needs-review: effect state is
                # not cleanly done, so later steps do not run yet.
                stopped = True
        approved = sum(1 for r in results if r.get("state") == "done")
        already = sum(1 for r in results if r.get("already_executed"))
        failed = sum(1 for r in results
                     if not r.get("ok") and not r.get("not_attempted"))
        complete = all(r.get("ok") for r in results)
        if not complete:
            self._audit("user", "batch_approval_partial",
                        f"ops={len(ops)} approved={approved} "
                        f"executed={executed} already_executed={already} "
                        f"failed={failed} "
                        f"plan_hash={expected_plan_hash[:12]}")
        return {"approved": approved, "results": results,
                "plan_hash": expected_plan_hash,
                "partial": not complete, "complete": complete,
                "executed": executed, "already_executed": already,
                "failed": failed}

    # -- autonomy gate --------------------------------------------------------

    def _gate(self, actor: str, risk_class: str) -> str:
        if actor not in VALID_ACTORS:
            raise PermissionDenied(f"unknown actor {actor!r}")
        if actor in ("user", "user_delegated"):
            return "allow" if risk_class != "sensitive" else "approval"
        level = self.config.autonomy_level
        if risk_class == "sensitive":
            return "approval"
        if risk_class == "medium":
            # Levels 3 and 4 share this gate. Level 4 grants no extra
            # permission and never auto-runs sensitive tools.
            return "allow" if level >= 3 else "approval"
        return "allow" if level >= 2 else "approval"

    def _local_day_start_utc(self) -> str:
        """UTC instant of local midnight in the configured timezone.

        The daily autonomous-action budget follows the operator's local
        day, matching quiet hours. An invalid timezone fails closed by
        using a far-future start so no further autonomous actions count
        as still inside yesterday's leftover window.
        """
        tz_name = getattr(self.config, "timezone", "UTC") or "UTC"
        try:
            from nova.timezones import resolve_timezone
            tz = resolve_timezone(tz_name)
        except Exception:  # noqa: BLE001
            logger.error(
                "invalid timezone %r; autonomous budget day cannot be "
                "resolved, treating budget as exhausted", tz_name)
            return "9999-12-31T00:00:00+00:00"
        now_local = _dt.datetime.now(tz)
        start_local = now_local.replace(
            hour=0, minute=0, second=0, microsecond=0)
        return start_local.astimezone(_dt.timezone.utc).isoformat(
            timespec="seconds")

    def _autonomous_actions_today(self, conn=None, exclude_op_id=None) -> int:
        """Agent attempts today, in *every* state.

        Failed, cancelled and awaiting-approval attempts count: they consumed
        an autonomous decision, and ignoring them let 5 executions through a
        budget of 1 by failing/queueing each time. The day boundary is local
        midnight in the configured timezone.
        """
        sql = ("SELECT COUNT(*) AS n FROM operations WHERE actor = 'agent' "
               "AND created_at >= ?")
        params: list = [self._local_day_start_utc()]
        if exclude_op_id is not None:
            sql += " AND id != ?"
            params.append(exclude_op_id)
        if conn is not None:
            row = conn.execute(sql, params).fetchone()
            return int(row[0]) if row else 0
        row = self.db.query_one(sql, tuple(params))
        return int(row["n"]) if row else 0

    def _emergency_active(self) -> bool:
        return self.db.get_setting("emergency_stop") == "1"

    # -- execution / recovery leases -----------------------------------------
    # The operations.state CHECK has no 'recovering' value and db.py is owned
    # by another stream, so the claim lease is encoded in the existing
    # outcome column as JSON: {"_nova_lease": {kind, owner, expires_at,
    # previous_outcome}}. Claiming is a read-check-write inside
    # BEGIN IMMEDIATE (db.tx), which serializes across connections/processes
    # sharing the file, so exactly one claimer wins. A distinct 'recovering'
    # state + lease columns remain the cleaner long-term schema (documented
    # for the integrator); this encoding needs no migration.

    @staticmethod
    def _parse_lease(outcome) -> dict | None:
        if not outcome:
            return None
        try:
            data = json.loads(outcome)
        except (TypeError, ValueError):
            return None
        return _strict_lease(data)

    @staticmethod
    def _lease_outcome(kind: str, owner: str, expires_at: float,
                       previous_outcome) -> str:
        prev = None
        if previous_outcome:
            try:
                prev = json.loads(previous_outcome)
            except (TypeError, ValueError):
                prev = previous_outcome
            lease = _strict_lease(prev)
            if lease is not None:
                prev = lease.get("previous_outcome")
        return json.dumps({"_nova_lease": {
            "kind": kind, "owner": owner, "expires_at": expires_at,
            "previous_outcome": prev}})

    def _claim_lease(self, op_id: str, kind: str,
                     states: tuple = ("running", "interrupted")) -> str | None:
        """Atomically claim an op lease. Returns owner id, or None if a live
        lease (execution, recovery, or abandoned-handler) already holds it.

        An expired lease may be reclaimed, but reclaiming never by itself
        authorizes re-execution: recovery still verify-firsts and re-runs
        the full gate before any handler runs.
        """
        if self._abandoned_handler_alive(op_id):
            # M16: a live abandoned handler in this process owns the
            # op even if a delayed renewal let the lease lapse.
            return None
        owner = uuid.uuid4().hex
        now = _dt.datetime.now(_dt.timezone.utc).timestamp()
        placeholders = ",".join("?" for _ in states)
        with self.db.tx() as conn:
            row = conn.execute(
                f"SELECT state, outcome FROM operations WHERE id = ?"
                f" AND state IN ({placeholders})",
                (op_id, *states)).fetchone()
            if row is None:
                return None
            lease = self._parse_lease(row[1])
            if lease is not None and float(lease.get("expires_at") or 0) > now:
                return None
            conn.execute(
                "UPDATE operations SET outcome = ?, updated_at = ? WHERE id = ?",
                (self._lease_outcome(kind, owner, now + self._lease_seconds(),
                                     row[1]),
                 _now(), op_id))
        return owner

    def _renew_lease(self, op_id: str, owner: str) -> bool:
        now = _dt.datetime.now(_dt.timezone.utc).timestamp()
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT outcome FROM operations WHERE id = ?"
                " AND state IN ('running','interrupted')", (op_id,)).fetchone()
            if row is None:
                return False
            lease = self._parse_lease(row[0])
            if lease is None or lease.get("owner") != owner:
                return False
            conn.execute(
                "UPDATE operations SET outcome = ?, updated_at = ? WHERE id = ?",
                (self._lease_outcome(str(lease.get("kind") or "execution"),
                                     owner, now + self._lease_seconds(), row[0]),
                 _now(), op_id))
        return True

    def _lease_is_mine(self, op_id: str, owner: str | None) -> bool:
        if owner is None:
            return True
        row = self.db.query_one(
            "SELECT outcome FROM operations WHERE id = ?", (op_id,))
        lease = self._parse_lease(row["outcome"]) if row else None
        return lease is not None and lease.get("owner") == owner

    def _update_op(self, op_id: str, state: str, outcome: dict,
                   effect_state: str, lease_owner: str | None = None,
                   from_states: tuple = ("running",),
                   cancel_requested: int | None = None,
                   abandoned: bool = False) -> bool:
        """CAS state transition; with a lease owner, only the lease holder
        may transition, so a stale executor/recoverer cannot overwrite the
        winner's resolution. ``abandoned`` keeps a lease on the interrupted
        row so recovery does not re-run while a handler thread may still
        produce its effect."""
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT state, outcome FROM operations WHERE id = ?",
                (op_id,)).fetchone()
            if row is None or row[0] not in from_states:
                return False
            if lease_owner is not None:
                lease = self._parse_lease(row[1])
                if lease is None or lease.get("owner") != lease_owner:
                    return False
            if abandoned:
                now = _dt.datetime.now(_dt.timezone.utc).timestamp()
                outcome_text = json.dumps({"_nova_lease": {
                    "kind": "abandoned_handler",
                    "owner": lease_owner or uuid.uuid4().hex,
                    "expires_at": now + self._lease_seconds(),
                    "previous_outcome": outcome}})
            else:
                outcome_text = json.dumps(outcome, default=str)
            sql = ("UPDATE operations SET state = ?, outcome = ?,"
                   " effect_state = ?, updated_at = ?")
            params: list = [state, outcome_text, effect_state, _now()]
            if cancel_requested is not None:
                sql += ", cancel_requested = ?"
                params.append(cancel_requested)
            sql += " WHERE id = ?"
            params.append(op_id)
            conn.execute(sql, params)
        return True

    # -- execute ----------------------------------------------------------------

    async def execute(
        self,
        actor: str,
        tool_name: str,
        args: dict,
        intent_id: str | None = None,
        source: str = "conversation",
        actor_token: str | None = None,
    ) -> dict:
        if actor not in VALID_ACTORS:
            self._audit(str(actor), "tool_denied", f"{tool_name}: unknown actor")
            raise PermissionDenied(f"unknown actor {actor!r}")
        if self.actor_authority is not None:
            try:
                self.actor_authority.require(actor, actor_token)
            except ActorAuthError as exc:
                self._audit(actor, "tool_denied",
                            f"{tool_name}: actor authentication failed: {exc}")
                raise PermissionDenied(str(exc)) from exc
        elif actor == "user_delegated":
            # Delegated identity only exists as a minted token; without
            # an authority there is nothing to verify it against.
            self._audit(actor, "tool_denied",
                        f"{tool_name}: user_delegated requires actor auth")
            raise PermissionDenied(
                "user_delegated requires an actor authority")
        if self._emergency_active():
            self._audit(actor, "tool_denied", f"{tool_name}: emergency stop active")
            raise EmergencyStopped("emergency stop is active")
        spec = self._tools.get(tool_name)
        if spec is None:
            self._audit(actor, "tool_denied", f"{tool_name}: unknown tool")
            raise UnknownTool(tool_name)
        if not self.is_allowed(tool_name):
            self._audit(actor, "tool_denied", f"{tool_name}: tool disabled by user")
            raise ToolDisabled(tool_name)
        # Schema validation BEFORE approval queue / idempotency / execution.
        try:
            self.validate_args(tool_name, args)
        except InvalidArguments as exc:
            self._audit(actor, "tool_denied", f"{tool_name}: invalid arguments: {exc}")
            raise

        eff_risk, eff_category, eff_summary = self._effective_risk(spec, args)
        intent_id = intent_id or uuid.uuid4().hex
        key = idempotency_key(tool_name, args, intent_id)
        op_id = uuid.uuid4().hex

        # Atomic attempt admission: idempotency lookup, daily autonomous
        # budget count (all states) and the operation insert happen in one
        # BEGIN IMMEDIATE transaction, so concurrent agent attempts cannot
        # check-then-act past the budget and duplicates cannot double-count.
        existing = None
        budget_denied = False
        decision = None
        retry_of = None
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT * FROM operations WHERE idempotency_key = ?",
                (key,)).fetchone()
            if row is not None and row["state"] in ("failed", "cancelled"):
                # Intent retry: a failed/cancelled attempt under this
                # intent may re-execute (stable intents like autonomy's
                # task:{id} must not brick forever). Exactly-once is
                # preserved for done/running/awaiting_approval (handled
                # as duplicates below) and needs_review/interrupted stay
                # blocked for review. The old row is kept for history and
                # budget counting; its idempotency key is archived so the
                # fresh attempt can take the canonical key. Admission
                # (gate + daily budget, counting the old attempt) is
                # re-checked first, atomically in this transaction.
                decision = self._gate(actor, eff_risk)
                if actor == "agent" and self._autonomous_actions_today(conn) \
                        >= self.config.daily_autonomous_actions:
                    budget_denied = True
                else:
                    retry_of = row["id"]
                    conn.execute(
                        "UPDATE operations SET idempotency_key = ?"
                        " WHERE id = ? AND state IN ('failed','cancelled')",
                        (f"{key}:archived:{row['id']}", row["id"]))
                    if decision == "approval" and self._session_approved(
                            eff_category, eff_risk):
                        decision = "allow"
                        self._audit(actor, "session_approval_used",
                                    f"{tool_name} category={eff_category}")
                    state = "awaiting_approval" if decision == "approval" \
                        else "running"
                    conn.execute(
                        "INSERT INTO operations(id, intent_id, tool_name,"
                        " args_json, idempotency_key, state, risk_class, actor,"
                        " source, created_at, updated_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (op_id, intent_id, tool_name, canonical_args(args), key,
                         state, eff_risk, actor, source, _now(), _now()))
            elif row is not None:
                existing = dict(row)
            else:
                decision = self._gate(actor, eff_risk)
                if actor == "agent" and self._autonomous_actions_today(conn) \
                        >= self.config.daily_autonomous_actions:
                    budget_denied = True
                else:
                    if decision == "approval" and self._session_approved(
                            eff_category, eff_risk):
                        decision = "allow"
                        self._audit(actor, "session_approval_used",
                                    f"{tool_name} category={eff_category}")
                    state = "awaiting_approval" if decision == "approval" \
                        else "running"
                    conn.execute(
                        "INSERT INTO operations(id, intent_id, tool_name,"
                        " args_json, idempotency_key, state, risk_class, actor,"
                        " source, created_at, updated_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (op_id, intent_id, tool_name, canonical_args(args), key,
                         state, eff_risk, actor, source, _now(), _now()))
        if existing is not None:
            return await self._handle_existing(spec, existing)
        if budget_denied:
            self._audit("agent", "tool_denied",
                        f"{tool_name}: daily autonomous budget")
            raise PermissionDenied("daily autonomous action budget reached")
        if decision == "approval":
            self._audit(actor, "tool_approval_required",
                        f"{tool_name} op={op_id} category={eff_category} "
                        f"{eff_summary}".strip())
            raise ApprovalRequired(op_id)
        self._audit(actor, "tool_execution_start",
                    f"{tool_name} op={op_id} intent={intent_id} source={source}"
                    + (f" retry_of={retry_of}" if retry_of else ""))
        return await self._execute_operation(spec, op_id, args, actor)

    async def _handle_existing(self, spec: ToolSpec, existing: dict) -> dict:
        state = existing["state"]
        if state == "done":
            parsed, completed = unwrap_operation_outcome(existing["outcome"])
            duplicate = {"op_id": existing["id"], "state": "done",
                         "result": parsed, "duplicate": True}
            if completed:
                duplicate["completed_after_cancel_request"] = True
            return duplicate
        if state == "awaiting_approval":
            raise ApprovalRequired(existing["id"])
        if state in ("running", "interrupted"):
            if existing["id"] in self._active:
                return {"op_id": existing["id"], "state": state,
                        "duplicate": True}
            return await self._recover_running(spec, existing)
        # needs_review / interrupted (and failed/cancelled reaching here
        # via a race): never silently re-execute; review first. Ordinary
        # failed/cancelled retries are re-admitted in execute().
        raise ToolError(
            f"operation {existing['id']} already exists in state {state!r}; "
            "resolve it or use a new intent")

    async def _execute_operation(self, spec: ToolSpec, op_id: str, args: dict,
                                 actor: str,
                                 lease_owner: str | None = None) -> dict:
        if lease_owner is None:
            lease_owner = self._claim_lease(op_id, "execution",
                                            states=("running",))
            if lease_owner is None:
                row = self.db.query_one(
                    "SELECT state FROM operations WHERE id = ?", (op_id,))
                return {"op_id": op_id,
                        "state": row["state"] if row else "running",
                        "duplicate": True}
        token = CancellationToken(op_id)
        self._active[op_id] = token
        try:
            self._active_tasks[op_id] = (
                asyncio.get_running_loop(), asyncio.current_task())
        except RuntimeError:
            pass
        heartbeat = asyncio.ensure_future(
            self._lease_heartbeat(op_id, lease_owner, token))
        try:
            # Emergency stop / disable may have landed between queueing and
            # running; _run rechecks both again immediately before invoking
            # the handler (disable TOCTOU).
            if self._emergency_active():
                token.cancel("emergency stop")
                raise OperationCancelled("emergency stop before execution",
                                         effect_may_have_occurred=False)
            timeout = self._timeout_for(spec)
            # Shield the handler task: asyncio.wait_for cancellation
            # semantics differ across Python versions (pre-3.12 wait_for
            # discards a result the handler returns after catching
            # CancelledError, and can hang awaiting it — CI 3.11 marked
            # a completed op 'interrupted', 3.10 hung). With a shield we
            # decide deterministically: emergency-stop cancellation
            # wakes the handler, then we give it a bounded grace to
            # report its truthful outcome (done vs cancelled).
            handler_task = asyncio.ensure_future(
                self._run(spec, args, token))
            try:
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(handler_task), timeout=timeout)
                except asyncio.CancelledError:
                    handler_task.cancel()
                    if not token.is_cancelled():
                        handler_task.add_done_callback(
                            lambda t: None if t.cancelled()
                            else t.exception())
                        raise  # caller cancelled; propagate as before
                    try:
                        result = await asyncio.wait_for(
                            asyncio.shield(handler_task), timeout=5.0)
                    except (asyncio.CancelledError,
                            asyncio.TimeoutError, TimeoutError):
                        # Handler truly cancelled, or ignored the
                        # cancellation past the grace bound: abandoned,
                        # effect may have occurred -> interrupted below.
                        raise asyncio.CancelledError from None
            except (asyncio.TimeoutError, TimeoutError) as exc:
                handler_task.cancel()
                handler_task.add_done_callback(
                    lambda t: None if t.cancelled() else t.exception())
                token.cancel("tool execution timeout")
                abandoned = token.handler_started and not token.handler_finished
                return await self._finish_interrupted(
                    spec, op_id, actor, lease_owner,
                    f"tool execution timed out after {timeout}s; handler "
                    "thread/task abandoned, effect may still occur",
                    abandoned=abandoned, timed_out=True, token=token)
        except OperationCancelled as exc:
            return await self._finish_cancelled(
                spec, op_id, actor, exc, lease_owner, token=token)
        except asyncio.CancelledError:
            # Signal the cooperative token FIRST so a sync handler still
            # running in its thread (or an async handler at its next
            # checkpoint) learns about the cancellation; previously the
            # op was recorded cancelled while the handler ran on unaware.
            token_was_cancelled = token.is_cancelled()
            if not token_was_cancelled:
                token.cancel("caller cancelled")
            exc = OperationCancelled(
                "task cancelled",
                effect_may_have_occurred=token.effect_may_have_occurred)
            abandoned = token.handler_started and not token.handler_finished \
                and exc.effect_may_have_occurred
            finished = await asyncio.shield(self._finish_cancelled(
                spec, op_id, actor, exc, lease_owner, abandoned=abandoned,
                token=token))
            if token_was_cancelled:
                # Emergency stop / timeout initiated this cancellation of
                # the execution task; report the durable resolution instead
                # of propagating a bare CancelledError to the caller.
                return finished
            raise
        except (ToolDisabled, EmergencyStopped) as exc:
            # Revoked immediately before handler invocation: no effect.
            self._update_op(
                op_id, "cancelled",
                {"cancelled": str(exc), "effect_may_have_occurred": False},
                "none", lease_owner=lease_owner, cancel_requested=1)
            self._audit(actor, "tool_denied",
                        f"{spec.name} op={op_id}: revoked before execution: {exc}")
            if isinstance(exc, EmergencyStopped):
                return {"op_id": op_id, "state": "cancelled",
                        "effect_may_have_occurred": False}
            raise
        except InvalidHandlerArguments as exc:
            # Argument binding failed before the handler body ran: known,
            # pre-effect failure.
            self._update_op(op_id, "failed", {"error": str(exc)}, "none",
                            lease_owner=lease_owner)
            self._audit(actor, "tool_execution_result",
                        f"{spec.name} op={op_id} state=failed: {exc}")
            raise
        except ToolError as exc:
            # Deliberate handler failure (e.g. note not found): known outcome.
            self._update_op(
                op_id, "failed", {"error": str(exc)},
                "may_have_occurred" if token.effect_may_have_occurred else "none",
                lease_owner=lease_owner)
            self._audit(actor, "tool_execution_result",
                        f"{spec.name} op={op_id} state=failed: {exc}")
            raise
        except Exception as exc:  # noqa: BLE001 — unknown outcome, verify first
            # Includes handler-internal TypeError: binding already succeeded,
            # so this is post-start and the effect state is unknown.
            self._needs_review({"id": op_id, "tool_name": spec.name},
                               f"handler raised {type(exc).__name__}: {exc}",
                               lease_owner=lease_owner)
            self._audit(actor, "tool_execution_result",
                        f"{spec.name} op={op_id} state=needs_review: {exc}")
            raise ToolError(
                f"{spec.name} failed with unknown outcome; marked needs_review"
            ) from exc
        finally:
            heartbeat.cancel()
            self._active.pop(op_id, None)
            self._active_tasks.pop(op_id, None)
        if not self._lease_is_mine(op_id, lease_owner):
            # Lease expired and was reclaimed while the handler ran; the
            # recoverer owns resolution now (verify-first). Do not overwrite.
            row = self.db.query_one(
                "SELECT state FROM operations WHERE id = ?", (op_id,))
            self._audit(actor, "tool_execution_result",
                        f"{spec.name} op={op_id} lease lost during execution")
            return {"op_id": op_id, "state": row["state"] if row else "running",
                    "duplicate": True, "lease_lost": True}
        completed_after_cancel = token.is_cancelled()
        if completed_after_cancel:
            # Handler ignored/completed after cancel request: the effect
            # DID occur, so 'done' is the truthful state. Persist the
            # flag in the outcome (wrapper around the result) and return
            # it; previously it was built and then discarded.
            outcome = _encode_handler_result(result, True)
        else:
            outcome = _encode_handler_result(result)
        self._update_op(op_id, "done", outcome, "confirmed",
                        lease_owner=lease_owner)
        self._audit(actor, "tool_execution_result",
                    f"{spec.name} op={op_id} state=done")
        done = {"op_id": op_id, "state": "done", "result": result,
                "duplicate": False}
        if completed_after_cancel:
            done["completed_after_cancel_request"] = True
        return done

    async def _lease_heartbeat(self, op_id: str, owner: str,
                               token: CancellationToken) -> None:
        interval = max(0.02, min(30.0, self._lease_seconds() / 3.0))
        try:
            while True:
                await asyncio.sleep(interval)
                if not self._renew_lease(op_id, owner):
                    token.cancel("execution lease lost")
                    return
        except asyncio.CancelledError:
            return

    # -- abandoned-handler lease heartbeat (M16) -----------------------------
    # A sync handler thread cannot be killed on timeout/cancel.  It used
    # to park under a fixed abandoned lease; a handler running longer
    # than the lease let recovery reclaim, verify 'absent' and
    # re-execute while the original could still produce its effect.
    # Now the lease is renewed by a daemon heartbeat thread for exactly
    # as long as the handler is alive (token.handler_finished is set by
    # the sync thread itself on return/raise, by _run for async
    # handlers, and by a done-callback for sync-returned awaitables).
    # Recovery/resolve_review additionally refuse to reclaim in-process
    # while a heartbeat is live, even if a renewal was delayed past
    # expiry (DB stall / clock jump).  After a process restart no
    # heartbeat exists -- but neither does the handler thread -- so
    # plain lease expiry remains the correct recovery path there.

    def _abandoned_handler_alive(self, op_id: str) -> bool:
        with self._abandoned_lock:
            entry = self._abandoned_heartbeats.get(op_id)
        if entry is None:
            return False
        thread, token, _owner = entry
        return thread.is_alive() and not token.handler_finished

    def _start_abandoned_heartbeat(self, op_id: str,
                                   owner: str | None,
                                   token: CancellationToken | None) -> None:
        if token is None:
            return
        if owner is None:
            row = self.db.query_one(
                "SELECT outcome FROM operations WHERE id = ?", (op_id,))
            lease = self._parse_lease(row["outcome"]) if row else None
            if lease is None or lease.get("kind") != "abandoned_handler":
                return
            owner = str(lease["owner"])
        if token.handler_finished:
            # Finished before the heartbeat started: no renewal
            # needed, and recovery need not wait out the lease.
            try:
                self._expire_abandoned_lease(op_id, owner)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "abandoned lease expiry failed for op %s: %s",
                    op_id, exc)
            return
        with self._abandoned_lock:
            existing = self._abandoned_heartbeats.get(op_id)
            if existing is not None and existing[0].is_alive() \
                    and not existing[1].handler_finished:
                return
            thread = threading.Thread(
                target=self._abandoned_heartbeat_loop,
                args=(op_id, owner, token),
                name=f"nova-abandoned-lease-{op_id[:8]}", daemon=True)
            self._abandoned_heartbeats[op_id] = (thread, token, owner)
        thread.start()

    def _expire_abandoned_lease(self, op_id: str, owner: str) -> None:
        """Handler finished: no effect can still arrive from it, so
        shorten its abandoned lease to expire now instead of leaving
        recovery/review blocked for a full lease period.  Only ever
        shortens, and only our own abandoned lease."""
        now = _dt.datetime.now(_dt.timezone.utc).timestamp()
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT state, outcome FROM operations WHERE id = ?",
                (op_id,)).fetchone()
            if row is None or row[0] not in ("running", "interrupted"):
                return
            lease = self._parse_lease(row[1])
            if lease is None or lease.get("owner") != owner \
                    or lease.get("kind") != "abandoned_handler" \
                    or float(lease["expires_at"]) <= now:
                return
            conn.execute(
                "UPDATE operations SET outcome = ?, updated_at = ?"
                " WHERE id = ?",
                (self._lease_outcome("abandoned_handler", owner, now,
                                     row[1]),
                 _now(), op_id))

    def _abandoned_heartbeat_loop(self, op_id: str, owner: str,
                                  token: CancellationToken) -> None:
        interval = max(0.02, min(30.0, self._lease_seconds() / 3.0))
        next_renew = time.monotonic() + interval
        try:
            while not token.handler_finished:
                # Poll liveness in short slices so the thread exits
                # promptly when the handler finishes (no leaked
                # threads), renewing well before lease expiry.
                time.sleep(min(0.05, interval))
                if token.handler_finished:
                    break
                if time.monotonic() < next_renew:
                    continue
                try:
                    renewed = self._renew_lease(op_id, owner)
                except Exception as exc:  # noqa: BLE001 -- keep trying
                    # A transient DB failure must not silently drop
                    # the only thing preventing re-execution of a
                    # live handler; retry at the next interval.
                    logger.warning(
                        "abandoned lease renewal failed for op %s: %s",
                        op_id, exc)
                    next_renew = time.monotonic() + interval
                    continue
                if not renewed:
                    # Lease lost / op resolved by someone else: that
                    # owner is responsible for resolution now.
                    return
                next_renew = time.monotonic() + interval
            # Handler finished while we owned the lease.
            try:
                self._expire_abandoned_lease(op_id, owner)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "abandoned lease expiry failed for op %s: %s",
                    op_id, exc)
        finally:
            with self._abandoned_lock:
                entry = self._abandoned_heartbeats.get(op_id)
                if entry is not None and entry[0] is threading.current_thread():
                    del self._abandoned_heartbeats[op_id]

    async def _finish_cancelled(self, spec: ToolSpec, op_id: str, actor: str,
                                exc: OperationCancelled,
                                lease_owner: str | None = None,
                                abandoned: bool = False,
                                token: CancellationToken | None = None) -> dict:
        if exc.effect_may_have_occurred:
            return await self._finish_interrupted(
                spec, op_id, actor, lease_owner, str(exc),
                abandoned=abandoned, token=token)
        self._update_op(
            op_id, "cancelled",
            {"cancelled": str(exc), "effect_may_have_occurred": False},
            "none", lease_owner=lease_owner, cancel_requested=1)
        self._audit(actor, "operation_cancelled",
                    f"{spec.name} op={op_id}: interrupted before effect")
        return {"op_id": op_id, "state": "cancelled",
                "effect_may_have_occurred": False}

    async def _finish_interrupted(self, spec: ToolSpec, op_id: str, actor: str,
                                  lease_owner: str | None, reason: str,
                                  abandoned: bool = False,
                                  timed_out: bool = False,
                                  token: CancellationToken | None = None) -> dict:
        """Record interrupted, then promptly verify-resolve when safe.

        Verify 'done' resolves to done immediately (no restart needed).
        Verify 'absent' resolves to cancelled only for non-idempotent ops
        whose handler actually stopped; idempotent ops stay interrupted so
        recovery can re-run them through the full gate, and abandoned
        handler threads stay interrupted under a lease because they may
        still produce the effect. Unknown/no verify stays interrupted for
        recovery / user review.
        """
        self._update_op(
            op_id, "interrupted",
            {"interrupted": reason, "effect_may_have_occurred": True,
             "timed_out": timed_out, "abandoned_handler": abandoned},
            "may_have_occurred", lease_owner=lease_owner, cancel_requested=1,
            abandoned=abandoned)
        self._audit(actor, "operation_interrupted",
                    f"{spec.name} op={op_id}: {reason}")
        if abandoned:
            # M16: keep the abandoned lease fresh while the handler
            # is actually alive; renewal is owner/state-checked, so
            # racing the prompt verify below cannot corrupt it.
            self._start_abandoned_heartbeat(op_id, lease_owner, token)
        result = {"op_id": op_id, "state": "interrupted",
                  "effect_may_have_occurred": True}
        if timed_out:
            result["timed_out"] = True
        if spec.verify is None:
            return result
        op = self.db.query_one("SELECT * FROM operations WHERE id = ?",
                               (op_id,))
        if op is None or op["state"] != "interrupted":
            return result
        try:
            args = json.loads(op["args_json"])
            verification = await self._call_verify(spec, args)
        except Exception as exc:  # noqa: BLE001 — verify is best-effort here
            logger.warning("prompt verify failed for %s: %s", spec.name, exc)
            return result
        if verification == "done":
            if self._update_op(op_id, "done", {"verified_after_interrupt": True},
                               "confirmed", from_states=("interrupted",)):
                self._audit(actor, "operation_verified_done",
                            f"{spec.name} op={op_id}: verify=done")
                return {"op_id": op_id, "state": "done",
                        "effect_may_have_occurred": True, "verified": True}
        elif verification == "absent" and not spec.idempotent and not abandoned:
            if self._update_op(op_id, "cancelled", {"verified_absent": True},
                               "none", from_states=("interrupted",),
                               cancel_requested=1):
                return {"op_id": op_id, "state": "cancelled",
                        "effect_may_have_occurred": False, "verified": True}
        return result

    async def _run(self, spec: ToolSpec, args: dict,
                   token: CancellationToken | None = None) -> Any:
        token = token or CancellationToken()
        if "cancellation_token" in args:
            # Reserved namespace: the registry injects the token under
            # this name, so a user-supplied value would be silently
            # overwritten (or leak the token object into the handler).
            raise InvalidHandlerArguments(
                f"{spec.name}: 'cancellation_token' is a reserved argument")
        kwargs = dict(args)
        try:
            signature = inspect.signature(spec.handler)
            params = signature.parameters
        except (TypeError, ValueError):
            signature = None
            params = {}
        token_param = params.get("cancellation_token")
        cooperative = token_param is not None and token_param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY)
        if cooperative:
            kwargs["cancellation_token"] = token
        # Bind arguments *before* invoking: a binding TypeError is a
        # pre-effect invalid-arguments failure, distinguishable from a
        # TypeError raised inside the handler body (post-start, unknown
        # effect -> needs_review). Schema validation already ran, so binding
        # failure means signature drift.
        if signature is not None:
            try:
                signature.bind(**kwargs)
            except TypeError as exc:
                raise InvalidHandlerArguments(
                    f"invalid arguments for {spec.name}: {exc}") from exc
        # Final revocation recheck immediately before handler invocation
        # (disable / emergency-stop TOCTOU).
        if self._emergency_active():
            token.cancel("emergency stop")
            raise EmergencyStopped("emergency stop is active")
        if not self.is_allowed(spec.name):
            raise ToolDisabled(spec.name)
        if token.is_cancelled():
            raise OperationCancelled(
                f"cancelled: {token.reason or 'requested'}",
                effect_may_have_occurred=False)
        source = str(spec.metadata.get("source", ""))
        if source.startswith("mcp:"):
            # MCP dispatch is the effect boundary: the remote call may take
            # effect as soon as it is sent, and the MCP handler (owned by
            # mcp_client.py) does not mark it. Marking here makes
            # cancellation during the remote call interrupted/verify-first,
            # while cancellation before dispatch stays clean.
            token.mark_handler_started(cooperative=True)
            token.mark_effect_started()
        else:
            token.mark_handler_started(cooperative=cooperative)
        awaitable_phase = False
        try:
            if inspect.iscoroutinefunction(spec.handler):
                result = await spec.handler(**kwargs)
            else:
                def _call_sync():
                    try:
                        result = spec.handler(**kwargs)
                    except BaseException:
                        token.mark_handler_finished()
                        raise
                    if not inspect.isawaitable(result):
                        token.mark_handler_finished()
                    # A sync handler returning an awaitable is NOT
                    # finished yet: the awaitable is the handler body
                    # still to run. Marking finished here made timeout/
                    # cancel treat it as stopped (no abandoned lease)
                    # while the awaitable could still produce effects.
                    return result
                # copy_context: approved-operation context (exact-argv
                # approval for network/install) must reach the handler
                # thread; a bare executor thread would lose it and
                # approved commands would refuse themselves.
                ctx = contextvars.copy_context()
                result = await asyncio.get_running_loop().run_in_executor(
                    None, ctx.run, _call_sync)
                if inspect.isawaitable(result):
                    awaitable_phase = True
                    # Wrap so handler_finished tracks the awaitable's
                    # real completion (M16 heartbeat liveness): if
                    # this task is cancelled but the awaitable
                    # suppresses it and runs on, the callback fires
                    # only when it truly stops; if it is cancelled,
                    # it fires promptly instead of leaving the token
                    # unfinished (and the lease renewed) forever.
                    inner = asyncio.ensure_future(result)

                    def _awaitable_done(done_task,
                                        _token=token) -> None:
                        if not done_task.cancelled():
                            done_task.exception()  # retrieve, no warning
                        _token.mark_handler_finished()

                    inner.add_done_callback(_awaitable_done)
                    result = await inner
            token.mark_handler_finished()
            return result
        except BaseException as exc:
            # Async handler stopped (raised/cancelled): no thread remains.
            # Sync handler: _call_sync marked finished only on a plain
            # return/raise; if the awaiting task was cancelled/timed out
            # while the thread (or its returned awaitable) may still run,
            # handler_finished stays False -> abandoned lease. An
            # awaitable that itself raised (not via cancellation of this
            # task) has finished.
            if inspect.iscoroutinefunction(spec.handler) or (
                    awaitable_phase
                    and not isinstance(exc, asyncio.CancelledError)):
                token.mark_handler_finished()
            raise



    # -- approval queue ---------------------------------------------------------

    def _expire_stale_approvals(self) -> int:
        cutoff = (_dt.datetime.now(_dt.timezone.utc)
                  - _dt.timedelta(hours=APPROVAL_TTL_HOURS)).isoformat(
                      timespec="seconds")
        cur = self.db.execute(
            "UPDATE operations SET state = 'failed', outcome = ?, updated_at = ?"
            " WHERE state = 'awaiting_approval' AND created_at < ?",
            (json.dumps({"expired": True}), _now(), cutoff))
        return cur.rowcount

    def pending_approvals(self) -> list[dict]:
        self._expire_stale_approvals()
        rows = [dict(r) for r in self.db.query(
            "SELECT * FROM operations WHERE state = 'awaiting_approval'"
            " ORDER BY created_at, rowid")]
        out = []
        for row in rows:
            public = self._public_op(row)
            spec = self._tools.get(row["tool_name"])
            try:
                args = json.loads(row["args_json"])
            except (TypeError, ValueError):
                args = {}
            risk, category, summary = (self._effective_risk(spec, args)
                                       if spec else
                                       (row["risk_class"], row["risk_class"], ""))
            public["approval_category"] = category
            public["approval_summary"] = summary or (
                f"{row['tool_name']} ({risk}) with exact arguments shown")
            public["batch_eligible"] = (
                risk != "sensitive" and row["risk_class"] != "sensitive"
                and category not in self.NEVER_SESSION_CATEGORIES)
            public["params_hash"] = self.batch_plan_hash([row])
            out.append(public)
        return out

    def pending_batch_hash(self, op_ids: list) -> str:
        ops = []
        for op_id in op_ids:
            op = self.db.query_one(
                "SELECT * FROM operations WHERE id = ? AND "
                "state = 'awaiting_approval'", (op_id,))
            if not op:
                raise ToolError(f"no operation {op_id!r} awaiting approval")
            ops.append(dict(op))
        return self.batch_plan_hash(ops)

    async def approve_operation(self, op_id: str) -> dict:
        """User approval executes with args pinned at queue time.

        Re-checks emergency stop, tool permission and schema, and CAS-claims
        the operation so concurrent approvals execute exactly once.
        """
        self._expire_stale_approvals()
        op = self.db.query_one(
            "SELECT * FROM operations WHERE id = ? AND state = 'awaiting_approval'",
            (op_id,))
        if not op:
            raise ToolError(f"no operation {op_id!r} awaiting approval")
        if self._emergency_active():
            self._audit("user", "tool_denied",
                        f"{op['tool_name']} op={op_id}: approve under emergency stop")
            raise EmergencyStopped("emergency stop is active; approval not executed")
        spec = self._tools.get(op["tool_name"])
        if spec is None:
            raise UnknownTool(op["tool_name"])
        if not self.is_allowed(op["tool_name"]):
            self._audit("user", "tool_denied",
                        f"{op['tool_name']} op={op_id}: approve while disabled")
            raise ToolDisabled(op["tool_name"])
        args = json.loads(op["args_json"])
        self.validate_args(op["tool_name"], args)
        cur = self.db.execute(
            "UPDATE operations SET state = 'running', updated_at = ?"
            " WHERE id = ? AND state = 'awaiting_approval'",
            (_now(), op_id))
        if cur.rowcount != 1:
            raise ToolError(f"operation {op_id!r} was already claimed")
        self._audit("user", "tool_approved", f"{op['tool_name']} op={op_id}")
        from nova.approval_binding import (clear_approved_operation,
                                           set_approved_operation)
        token = set_approved_operation(op["tool_name"], args)
        try:
            return await self._execute_operation(spec, op_id, args, "user")
        finally:
            clear_approved_operation(token)

    def decline_operation(self, op_id: str) -> None:
        cur = self.db.execute(
            "UPDATE operations SET state = 'failed', outcome = ?, updated_at = ?"
            " WHERE id = ? AND state = 'awaiting_approval'",
            (json.dumps({"declined": True}), _now(), op_id))
        if cur.rowcount != 1:
            raise ToolError(f"no operation {op_id!r} awaiting approval")
        op = self.db.query_one("SELECT tool_name FROM operations WHERE id = ?",
                               (op_id,))
        self._audit("user", "tool_declined",
                    f"{op['tool_name'] if op else '?'} op={op_id}")

    # -- recovery -----------------------------------------------------------------

    async def recover(self) -> list[dict]:
        """Startup pass: resolve operations left running/interrupted by a crash.

        Each op is claimed under an atomic lease first, so concurrent
        recoverers (threads, registries, processes sharing the DB) cannot
        double-execute: the loser observes the live lease and reports the
        op's current state without running anything. Ops under a live
        execution lease (another process is really running them) or an
        abandoned-handler lease are likewise left alone until expiry.
        """
        recovered = []
        for op in self.db.query(
                "SELECT * FROM operations WHERE state IN ('running','interrupted')"):
            if op["id"] in self._active:
                continue
            spec = self._tools.get(op["tool_name"])
            if spec is None:
                owner = self._claim_lease(op["id"], "recovery")
                if owner is None:
                    recovered.append({"op_id": op["id"],
                                      "resolution": op["state"]})
                    continue
                self._needs_review(op, "tool no longer registered",
                                   lease_owner=owner)
                recovered.append({"op_id": op["id"], "resolution": "needs_review"})
                continue
            resolution = await self._recover_running(spec, dict(op))
            recovered.append({"op_id": op["id"], "resolution": resolution["state"]})
        return recovered

    async def _recover_running(self, spec: ToolSpec, op: dict) -> dict:
        """Verify-first recovery; never blindly re-runs an external effect.

        Claim first (lease), verify, and only re-execute when verification
        says 'absent', the tool is idempotent, and the *full* gate passes
        again at recovery time: emergency stop, disabled, schema, actor,
        autonomy level / risk class (the more restrictive of the stored and
        current risk), and the daily autonomous budget. Anything that would
        need approval today goes back to the approval queue instead of
        executing; emergency stop likewise queues rather than executes.
        """
        owner = self._claim_lease(op["id"], "recovery")
        if owner is None:
            row = self.db.query_one(
                "SELECT state FROM operations WHERE id = ?", (op["id"],))
            return {"op_id": op["id"],
                    "state": row["state"] if row else op["state"],
                    "duplicate": True, "recovery_claimed": False}
        try:
            args = json.loads(op["args_json"])
            if not isinstance(args, dict):
                raise ValueError("stored args are not an object")
        except (TypeError, ValueError) as exc:
            self._needs_review(op, f"stored args unreadable: {exc}",
                               lease_owner=owner)
            return {"op_id": op["id"], "state": "needs_review"}
        verification = "unknown"
        if spec.verify is not None:
            try:
                verification = await self._call_verify(spec, args)
            except Exception as exc:  # noqa: BLE001
                logger.warning("verify failed for %s: %s", op["tool_name"], exc)
                verification = "unknown"
        if verification not in ("done", "absent", "unknown"):
            verification = "unknown"
        if verification == "done":
            self._update_op(op["id"], "done", {"verified_after_crash": True},
                            "confirmed", lease_owner=owner,
                            from_states=("running", "interrupted"))
            return {"op_id": op["id"], "state": "done"}
        if verification == "absent" and not spec.idempotent:
            # Verified no effect occurred and it cannot be safely re-run
            # automatically: interrupted-before-effect is truthful.
            self._update_op(op["id"], "cancelled", {"verified_absent": True},
                            "none", lease_owner=owner,
                            from_states=("running", "interrupted"))
            return {"op_id": op["id"], "state": "cancelled"}
        if verification != "absent":
            self._needs_review(
                op, f"verification={verification} idempotent={spec.idempotent}",
                lease_owner=owner)
            return {"op_id": op["id"], "state": "needs_review"}

        # Verified absent + idempotent: re-running is a fresh execution and
        # must pass the full gate as it stands now.
        actor = op.get("actor") or "agent"
        risk_order = {"low": 0, "medium": 1, "sensitive": 2}
        stored_risk = op.get("risk_class") if op.get("risk_class") in risk_order \
            else "sensitive"
        risk = max((stored_risk, spec.risk_class), key=lambda r: risk_order[r])
        if actor not in VALID_ACTORS:
            self._needs_review(op, f"unknown stored actor {actor!r}; not re-run",
                               lease_owner=owner, effect_state="none")
            return {"op_id": op["id"], "state": "needs_review"}
        try:
            self.validate_args(spec.name, args)
        except InvalidArguments as exc:
            self._needs_review(op, f"stored args no longer valid: {exc}",
                               lease_owner=owner, effect_state="none")
            return {"op_id": op["id"], "state": "needs_review"}
        if not self.is_allowed(spec.name):
            self._needs_review(
                op, "verified absent but tool disabled; not re-run",
                lease_owner=owner, effect_state="none")
            return {"op_id": op["id"], "state": "needs_review"}
        decision = self._gate(actor, risk)
        budget_exhausted = actor == "agent" and \
            self._autonomous_actions_today(exclude_op_id=op["id"]) \
            >= self.config.daily_autonomous_actions
        if self._emergency_active() or decision == "approval" or budget_exhausted:
            # Never bypass: queue for explicit user approval. Approval
            # itself rechecks emergency stop / disabled / schema, so this
            # cannot execute while the stop is active. Refresh created_at
            # so the approval TTL and today's attempt count start now.
            reason = ("emergency stop active" if self._emergency_active()
                      else "approval required at current autonomy/risk"
                      if decision == "approval"
                      else "daily autonomous budget reached")
            with self.db.tx() as conn:
                row = conn.execute(
                    "SELECT state, outcome FROM operations WHERE id = ?",
                    (op["id"],)).fetchone()
                lease = self._parse_lease(row[1]) if row else None
                if row is None or row[0] not in ("running", "interrupted") \
                        or lease is None or lease.get("owner") != owner:
                    current = self.db.query_one(
                        "SELECT state FROM operations WHERE id = ?", (op["id"],))
                    return {"op_id": op["id"],
                            "state": current["state"] if current else "running",
                            "duplicate": True}
                conn.execute(
                    "UPDATE operations SET state = 'awaiting_approval',"
                    " outcome = ?, effect_state = 'none', cancel_requested = 0,"
                    " risk_class = ?, created_at = ?, updated_at = ?"
                    " WHERE id = ?",
                    (json.dumps({"recovery_requeued": reason,
                                 "verified_absent": True}),
                     risk, _now(), _now(), op["id"]))
            self._audit(actor, "tool_approval_required",
                        f"{spec.name} op={op['id']} recovery requeued: {reason}")
            return {"op_id": op["id"], "state": "awaiting_approval"}
        # Gate passed. Stamp the attempt as today's (it consumes today's
        # autonomous budget) and re-execute under the recovery lease; _run
        # rechecks emergency stop / disabled immediately before invoking.
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT outcome FROM operations WHERE id = ?",
                (op["id"],)).fetchone()
            lease = self._parse_lease(row[0]) if row else None
            if lease is None or lease.get("owner") != owner:
                current = self.db.query_one(
                    "SELECT state FROM operations WHERE id = ?", (op["id"],))
                return {"op_id": op["id"],
                        "state": current["state"] if current else "running",
                        "duplicate": True}
            conn.execute(
                "UPDATE operations SET state = 'running', risk_class = ?,"
                " cancel_requested = 0, created_at = ?, updated_at = ?"
                " WHERE id = ?",
                (risk, _now(), _now(), op["id"]))
        self._audit(actor, "tool_execution_start",
                    f"{spec.name} op={op['id']} recovery re-execution")
        return await self._execute_operation(spec, op["id"], args, actor,
                                             lease_owner=owner)

    async def _call_verify(self, spec: ToolSpec, args: dict) -> str:
        """Call verify with the tool timeout; sync verify runs in an executor
        so a hanging verify cannot block the loop (its thread is abandoned
        on timeout, like a handler thread). Verify must be read-only."""
        timeout = self._timeout_for(spec)
        if inspect.iscoroutinefunction(spec.verify):
            return await asyncio.wait_for(spec.verify(args), timeout=timeout)
        result = await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(
                None, lambda: spec.verify(args)),
            timeout=timeout)
        if inspect.isawaitable(result):
            result = await asyncio.wait_for(result, timeout=timeout)
        return result

    def _needs_review(self, op: dict, reason: str,
                      lease_owner: str | None = None,
                      effect_state: str = "may_have_occurred") -> None:
        updated = self._update_op(
            op["id"], "needs_review", {"reason": reason}, effect_state,
            lease_owner=lease_owner,
            from_states=("running", "interrupted", "awaiting_approval"))
        if updated:
            self._audit("system", "operation_needs_review",
                        f"{op['tool_name']} op={op['id']}: {reason}")


    @staticmethod
    def _public_op(row: dict) -> dict:
        """Row copy with any lease envelope unwrapped from outcome, so
        internal lease owner/expiry never leaks to callers/UI."""
        if row.get("outcome") is not None:
            value, completed = unwrap_operation_outcome(row["outcome"])
            if completed:
                value = {"result": value,
                         "completed_after_cancel_request": True}
            row = {**row, "outcome": json.dumps(value, default=str)}
        return row

    def operations_needing_review(self) -> list[dict]:
        return [self._public_op(row) for row in self.db.query(
            "SELECT * FROM operations WHERE state IN ('needs_review','interrupted')"
            " ORDER BY created_at, rowid")]

    def resolve_review(self, op_id: str, resolution: str,
                       user_result: str | None = None) -> None:
        """User decides the outcome of an unverifiable operation."""
        if resolution not in ("mark_done", "abandon"):
            raise ToolError("resolution must be 'mark_done' or 'abandon'")
        state = "done" if resolution == "mark_done" else "failed"
        outcome = user_result or ("confirmed by user" if resolution == "mark_done"
                                  else "abandoned by user")
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT state, outcome FROM operations WHERE id = ?"
                " AND state IN ('needs_review','interrupted')",
                (op_id,)).fetchone()
            if row is None:
                raise ToolError(f"no operation {op_id!r} in needs_review")
            lease = self._parse_lease(row[1])
            now = _dt.datetime.now(_dt.timezone.utc).timestamp()
            if self._abandoned_handler_alive(op_id):
                raise ToolError(
                    f"operation {op_id!r} has a live abandoned handler; "
                    "retry review resolution after it finishes")
            if lease is not None and float(lease["expires_at"]) > now:
                # A live lease (e.g. an abandoned handler thread that may
                # still produce its effect, or a recoverer mid-flight)
                # owns resolution. Overriding it here would let an
                # 'abandon' + retry duplicate an effect still in flight.
                raise ToolError(
                    f"operation {op_id!r} is under a live "
                    f"{lease['kind']} lease; retry review resolution "
                    "after the lease expires")
            conn.execute(
                "UPDATE operations SET state = ?, outcome = ?, updated_at = ?"
                " WHERE id = ? AND state IN ('needs_review','interrupted')",
                (state, json.dumps({"user_resolution": outcome}), _now(), op_id))
        self._audit("user", "review_resolution", f"op={op_id} -> {resolution}")

    # -- emergency stop / cooperative cancellation --------------------------------

    def emergency_stop(self) -> dict:
        """Halt execution and cooperatively cancel in-flight operations.

        Awaiting-approval ops (no effect yet) are cancelled outright.
        Running ops get their cancellation token signalled and their
        asyncio execution task cancelled (thread-safely), so even an async
        handler that ignores its token stops at its next await point; the
        execution boundary reports the durable resolution to its caller
        instead of propagating a bare CancelledError. Final state
        distinguishes interrupted-before-effect (cancelled) from
        effect-may-have-occurred (interrupted -> prompt verify / recovery).
        Sync handlers in executor threads cannot be force-killed; they are
        abandoned under a lease and may still produce their effect, so
        their ops stay verify-first until recovery reconciles them.
        New execution, approval and recovery re-execution are all blocked
        while the stop is active.
        """
        with self.db.tx():
            self.db.set_setting("emergency_stop", "1")
            awaiting = self.db.query(
                "SELECT id, tool_name FROM operations"
                " WHERE state = 'awaiting_approval'")
            self.db.execute(
                "UPDATE operations SET state = 'cancelled', outcome = ?,"
                " effect_state = 'none', cancel_requested = 1, updated_at = ?"
                " WHERE state = 'awaiting_approval'",
                (json.dumps({"cancelled": "emergency stop before approval",
                             "effect_may_have_occurred": False}), _now()))
            running = self.db.query(
                "SELECT id, tool_name FROM operations WHERE state = 'running'")
            self.db.execute(
                "UPDATE operations SET cancel_requested = 1, updated_at = ?"
                " WHERE state = 'running'", (_now(),))
        interrupted = []
        for op in running:
            token = self._active.get(op["id"])
            if token is not None:
                token.cancel("emergency stop")
                entry = self._active_tasks.get(op["id"])
                if entry is not None:
                    loop, task = entry
                    try:
                        current = asyncio.current_task()
                    except RuntimeError:
                        current = None
                    if task is not None and task is not current \
                            and not task.done() and not loop.is_closed():
                        try:
                            loop.call_soon_threadsafe(task.cancel)
                        except RuntimeError:
                            pass  # loop closed between check and call
                interrupted.append({
                    "op_id": op["id"], "tool_name": op["tool_name"],
                    "effect_may_have_occurred": token.effect_may_have_occurred})
            else:
                interrupted.append({
                    "op_id": op["id"], "tool_name": op["tool_name"],
                    "effect_may_have_occurred": True,
                    "note": "not active in this process; verify on recovery"})
        summary = {
            "cancelled_awaiting_approval": [op["id"] for op in awaiting],
            "interrupted_running": interrupted,
        }
        self._audit("user", "emergency_stop",
                    f"halted; cancelled {len(awaiting)} awaiting approval, "
                    f"interrupted {len(interrupted)} running")
        return summary

    def clear_emergency_stop(self) -> None:
        self.db.set_setting("emergency_stop", "0")
        self._audit("user", "emergency_stop_cleared", "tool execution resumed")

    def active_operations(self) -> list[str]:
        return list(self._active)
