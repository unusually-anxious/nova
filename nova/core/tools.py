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
   handlers via tokens and distinguishes interrupted-before-effect
   (cancelled) from effect-may-have-occurred (needs_review / verify-first).
8. Verify-before-retry recovery; audit log before and after, incl. denials.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import inspect
import json
import logging
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nova.config import AgentConfig
from nova.core.cancellation import CancellationToken, OperationCancelled
from nova.core.schema_validation import SchemaError, validate_args, validate_schema
from nova.db import Database

logger = logging.getLogger(__name__)

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
APPROVAL_TTL_HOURS = 24
VALID_ACTORS = ("user", "agent")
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


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def canonical_args(args: dict) -> str:
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


def idempotency_key(tool_name: str, args: dict, intent_id: str) -> str:
    payload = f"{tool_name}|{canonical_args(args)}|{intent_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# -- built-in notes tools (sandboxed under config.notes_dir) ------------------

_MAX_NOTE_BYTES = 200_000


def _sandbox_path(root: Path, title: str) -> Path:
    if ".." in title or "/" in title or "\\" in title:
        raise PermissionDenied("sandbox escape blocked")
    slug = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip()
    if not slug:
        raise ToolError("note title must not be empty")
    root_resolved = root.resolve()
    path = (root_resolved / f"{slug}.md").resolve()
    if os.path.commonpath([str(path), str(root_resolved)]) != str(root_resolved):
        raise PermissionDenied("sandbox escape blocked")
    # Slug collisions (e.g. "a!" vs "a?") must not silently overwrite a
    # different note: if the slug file exists but this title slugifies
    # lossily, use a title-hashed filename deterministically.
    if slug != title.strip() and path.exists():
        digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:8]
        hashed = (root_resolved / f"{slug}-{digest}.md").resolve()
        # Prefer the plain slug file if it already holds this exact note
        # (written before hashing existed); verify() uses the same rule.
        if hashed.exists():
            return hashed
    return path


class BuiltinTools:
    def __init__(self, notes_dir: str | Path) -> None:
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def note_write(self, title: str = "note", content: str = "",
                   cancellation_token: CancellationToken | None = None) -> dict:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if len(content.encode("utf-8")) > _MAX_NOTE_BYTES:
            raise ToolError("note content too large")
        path = _sandbox_path(self.notes_dir, title)
        if cancellation_token is not None:
            cancellation_token.mark_effect_started()
        tmp = path.with_suffix(f".tmp-{uuid.uuid4().hex[:8]}")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)  # atomic; no partial notes
        return {"path": str(path), "bytes": len(content.encode("utf-8"))}

    def note_read(self, title: str = "note") -> dict:
        path = _sandbox_path(self.notes_dir, title)
        if not path.exists():
            raise ToolError(f"note {title!r} does not exist")
        return {"title": title, "content": path.read_text(encoding="utf-8")}

    def note_list(self) -> list[str]:
        return sorted(p.stem for p in self.notes_dir.glob("*.md"))

    def note_verify(self, args: dict) -> str:
        path = _sandbox_path(self.notes_dir, str(args.get("title", "")))
        if path.exists():
            expected = args.get("content")
            if expected is None or path.read_text(encoding="utf-8") == expected:
                return "done"
            return "unknown"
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


class ToolRegistry:
    """Execution boundary. All tool calls — user or agent — go through execute()."""

    def __init__(self, config: AgentConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self._tools: dict[str, ToolSpec] = {}
        self._active: dict[str, CancellationToken] = {}

    # -- registry ---------------------------------------------------------

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not TOOL_NAME_RE.match(spec.name):
            raise ToolError(
                "tool name must match [A-Za-z0-9_-]+ (no spaces or markup)")
        if spec.risk_class not in VALID_RISK:
            raise ToolError(f"invalid risk_class {spec.risk_class!r}")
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
            ToolSpec("note_write", "Write or overwrite a personal note (markdown).",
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

    # -- autonomy gate --------------------------------------------------------

    def _gate(self, actor: str, risk_class: str) -> str:
        if actor not in VALID_ACTORS:
            raise PermissionDenied(f"unknown actor {actor!r}")
        if actor == "user":
            return "allow" if risk_class != "sensitive" else "approval"
        level = self.config.autonomy_level
        if risk_class == "sensitive":
            return "approval"
        if risk_class == "medium":
            return "allow" if level >= 3 else "approval"
        return "allow" if level >= 2 else "approval"

    def _autonomous_actions_today(self) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM operations WHERE actor = 'agent' "
            "AND state IN ('running','done','needs_review','interrupted') "
            "AND created_at >= ?",
            (_now()[:10],),
        )
        return int(row["n"]) if row else 0

    def _emergency_active(self) -> bool:
        return self.db.get_setting("emergency_stop") == "1"

    # -- execute ----------------------------------------------------------------

    async def execute(
        self,
        actor: str,
        tool_name: str,
        args: dict,
        intent_id: str | None = None,
        source: str = "conversation",
    ) -> dict:
        if actor not in VALID_ACTORS:
            self._audit(str(actor), "tool_denied", f"{tool_name}: unknown actor")
            raise PermissionDenied(f"unknown actor {actor!r}")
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

        intent_id = intent_id or uuid.uuid4().hex
        key = idempotency_key(tool_name, args, intent_id)

        existing = self.db.query_one(
            "SELECT * FROM operations WHERE idempotency_key = ?", (key,))
        if existing is not None:
            return await self._handle_existing(spec, dict(existing))

        decision = self._gate(actor, spec.risk_class)
        if decision == "approval":
            op_id = uuid.uuid4().hex
            try:
                self._write_operation(op_id, intent_id, tool_name, args, key,
                                      "awaiting_approval", spec.risk_class,
                                      actor, source)
            except sqlite3.IntegrityError:
                existing = self.db.query_one(
                    "SELECT * FROM operations WHERE idempotency_key = ?", (key,))
                if existing is not None:
                    return await self._handle_existing(spec, dict(existing))
                raise
            self._audit(actor, "tool_approval_required", f"{tool_name} op={op_id}")
            raise ApprovalRequired(op_id)
        if actor == "agent" and \
                self._autonomous_actions_today() >= self.config.daily_autonomous_actions:
            self._audit("agent", "tool_denied", f"{tool_name}: daily autonomous budget")
            raise PermissionDenied("daily autonomous action budget reached")

        op_id = uuid.uuid4().hex
        try:
            self._write_operation(op_id, intent_id, tool_name, args, key,
                                  "running", spec.risk_class, actor, source)
        except sqlite3.IntegrityError:
            existing = self.db.query_one(
                "SELECT * FROM operations WHERE idempotency_key = ?", (key,))
            if existing is not None:
                return await self._handle_existing(spec, dict(existing))
            raise
        self._audit(actor, "tool_execution_start",
                    f"{tool_name} op={op_id} intent={intent_id} source={source}")
        return await self._execute_operation(spec, op_id, args, actor)

    async def _handle_existing(self, spec: ToolSpec, existing: dict) -> dict:
        state = existing["state"]
        if state == "done":
            return {"op_id": existing["id"], "state": "done",
                    "result": json.loads(existing["outcome"] or "null"),
                    "duplicate": True}
        if state == "awaiting_approval":
            raise ApprovalRequired(existing["id"])
        if state == "running":
            if existing["id"] in self._active:
                return {"op_id": existing["id"], "state": "running",
                        "duplicate": True}
            return await self._recover_running(spec, existing)
        # failed / needs_review / cancelled / interrupted: never silently
        # re-execute under the same intent; caller must use a new intent
        # after review.
        raise ToolError(
            f"operation {existing['id']} already exists in state {state!r}; "
            "resolve it or use a new intent")

    async def _execute_operation(self, spec: ToolSpec, op_id: str, args: dict,
                                 actor: str) -> dict:
        token = CancellationToken(op_id)
        self._active[op_id] = token
        try:
            # Emergency stop may have landed between queueing and running.
            if self._emergency_active():
                token.cancel("emergency stop")
                raise OperationCancelled("emergency stop before execution",
                                         effect_may_have_occurred=False)
            result = await self._run(spec, args, token)
        except OperationCancelled as exc:
            return self._finish_cancelled(spec, op_id, actor, exc)
        except asyncio.CancelledError:
            exc = OperationCancelled(
                "task cancelled",
                effect_may_have_occurred=token.effect_may_have_occurred)
            self._finish_cancelled(spec, op_id, actor, exc)
            raise
        except ToolError as exc:
            # Deliberate handler failure (e.g. note not found): known outcome.
            self.db.execute(
                "UPDATE operations SET state = 'failed', outcome = ?,"
                " effect_state = ?, updated_at = ? WHERE id = ? AND state = 'running'",
                (json.dumps({"error": str(exc)}),
                 "may_have_occurred" if token.effect_may_have_occurred else "none",
                 _now(), op_id))
            self._audit(actor, "tool_execution_result",
                        f"{spec.name} op={op_id} state=failed: {exc}")
            raise
        except Exception as exc:  # noqa: BLE001 — unknown outcome, verify first
            self._needs_review({"id": op_id, "tool_name": spec.name},
                               f"handler raised {type(exc).__name__}: {exc}")
            self._audit(actor, "tool_execution_result",
                        f"{spec.name} op={op_id} state=needs_review: {exc}")
            raise ToolError(
                f"{spec.name} failed with unknown outcome; marked needs_review"
            ) from exc
        finally:
            self._active.pop(op_id, None)
        outcome = {"result": result}
        if token.is_cancelled():
            # Handler ignored/completed after cancel request: the effect
            # DID occur, so 'done' is the truthful state.
            outcome["completed_after_cancel_request"] = True
        self.db.execute(
            "UPDATE operations SET state = 'done', outcome = ?,"
            " effect_state = 'confirmed', updated_at = ?"
            " WHERE id = ? AND state = 'running'",
            (json.dumps(result, default=str), _now(), op_id))
        self._audit(actor, "tool_execution_result",
                    f"{spec.name} op={op_id} state=done")
        return {"op_id": op_id, "state": "done", "result": result,
                "duplicate": False}

    def _finish_cancelled(self, spec: ToolSpec, op_id: str, actor: str,
                          exc: OperationCancelled) -> dict:
        if exc.effect_may_have_occurred:
            # Handler had started: external effect may already have
            # occurred — never blindly mark cancelled.
            self.db.execute(
                "UPDATE operations SET state = 'interrupted', outcome = ?,"
                " effect_state = 'may_have_occurred', cancel_requested = 1,"
                " updated_at = ? WHERE id = ? AND state = 'running'",
                (json.dumps({"interrupted": str(exc),
                             "effect_may_have_occurred": True}), _now(), op_id))
            self._audit(actor, "operation_interrupted",
                        f"{spec.name} op={op_id}: effect may have occurred")
            # Immediately attempt verify-first resolution.
            return {"op_id": op_id, "state": "interrupted",
                    "effect_may_have_occurred": True}
        self.db.execute(
            "UPDATE operations SET state = 'cancelled', outcome = ?,"
            " effect_state = 'none', cancel_requested = 1, updated_at = ?"
            " WHERE id = ? AND state = 'running'",
            (json.dumps({"cancelled": str(exc),
                         "effect_may_have_occurred": False}), _now(), op_id))
        self._audit(actor, "operation_cancelled",
                    f"{spec.name} op={op_id}: interrupted before effect")
        return {"op_id": op_id, "state": "cancelled",
                "effect_may_have_occurred": False}

    async def _run(self, spec: ToolSpec, args: dict,
                   token: CancellationToken | None = None) -> Any:
        token = token or CancellationToken()
        token.mark_handler_started()
        kwargs = dict(args)
        try:
            params = inspect.signature(spec.handler).parameters
        except (TypeError, ValueError):
            params = {}
        if "cancellation_token" in params:
            kwargs["cancellation_token"] = token
        try:
            if inspect.iscoroutinefunction(spec.handler):
                return await spec.handler(**kwargs)
            return await asyncio.get_running_loop().run_in_executor(
                None, lambda: spec.handler(**kwargs))
        except TypeError as exc:
            # Schema validation already ran; a TypeError here is a handler
            # bug or signature drift, surfaced as invalid arguments only if
            # it is about the call shape.
            raise ToolError(f"invalid arguments for {spec.name}: {exc}") from exc

    def _write_operation(self, op_id, intent_id, tool_name, args, key, state,
                         risk, actor="agent", source=None) -> None:
        self.db.execute(
            "INSERT INTO operations(id, intent_id, tool_name, args_json,"
            " idempotency_key, state, risk_class, actor, source, created_at,"
            " updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (op_id, intent_id, tool_name, canonical_args(args), key, state,
             risk, actor, source, _now(), _now()),
        )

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
        return self.db.query(
            "SELECT * FROM operations WHERE state = 'awaiting_approval'"
            " ORDER BY created_at")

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
        return await self._execute_operation(spec, op_id, args, "user")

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
        """Startup pass: resolve operations left running/interrupted by a crash."""
        recovered = []
        for op in self.db.query(
                "SELECT * FROM operations WHERE state IN ('running','interrupted')"):
            if op["id"] in self._active:
                continue
            spec = self._tools.get(op["tool_name"])
            if spec is None:
                self._needs_review(op, "tool no longer registered")
                recovered.append({"op_id": op["id"], "resolution": "needs_review"})
                continue
            resolution = await self._recover_running(spec, dict(op))
            recovered.append({"op_id": op["id"], "resolution": resolution["state"]})
        return recovered

    async def _recover_running(self, spec: ToolSpec, op: dict) -> dict:
        """Verify-first recovery; never blindly re-runs an external effect."""
        args = json.loads(op["args_json"])
        verification = "unknown"
        if spec.verify is not None:
            try:
                verification = await self._call_verify(spec, args)
            except Exception as exc:  # noqa: BLE001
                logger.warning("verify failed for %s: %s", op["tool_name"], exc)
                verification = "unknown"
        if verification == "done":
            self.db.execute(
                "UPDATE operations SET state = 'done', outcome = ?,"
                " effect_state = 'confirmed', updated_at = ? WHERE id = ?",
                (json.dumps({"verified_after_crash": True}), _now(), op["id"]))
            return {"op_id": op["id"], "state": "done"}
        if verification == "absent" and spec.idempotent:
            # Re-running is an execution: revocation controls apply.
            if self._emergency_active() or not self.is_allowed(spec.name):
                self._needs_review(
                    op, "verified absent but emergency stop/disabled; not re-run")
                return {"op_id": op["id"], "state": "needs_review"}
            try:
                self.validate_args(spec.name, args)
            except InvalidArguments as exc:
                self._needs_review(op, f"stored args no longer valid: {exc}")
                return {"op_id": op["id"], "state": "needs_review"}
            cur = self.db.execute(
                "UPDATE operations SET state = 'running', updated_at = ?"
                " WHERE id = ? AND state IN ('running','interrupted')",
                (_now(), op["id"]))
            if cur.rowcount != 1:
                return {"op_id": op["id"], "state": "needs_review"}
            return await self._execute_operation(spec, op["id"], args, "agent")
        if verification == "absent" and not spec.idempotent:
            # Verified no effect occurred and it cannot be safely re-run
            # automatically: interrupted-before-effect is truthful.
            self.db.execute(
                "UPDATE operations SET state = 'cancelled', outcome = ?,"
                " effect_state = 'none', updated_at = ? WHERE id = ?",
                (json.dumps({"verified_absent": True}), _now(), op["id"]))
            return {"op_id": op["id"], "state": "cancelled"}
        self._needs_review(op, f"verification={verification} idempotent={spec.idempotent}")
        return {"op_id": op["id"], "state": "needs_review"}

    async def _call_verify(self, spec: ToolSpec, args: dict) -> str:
        if inspect.iscoroutinefunction(spec.verify):
            return await spec.verify(args)
        return spec.verify(args)

    def _needs_review(self, op: dict, reason: str) -> None:
        self.db.execute(
            "UPDATE operations SET state = 'needs_review', outcome = ?,"
            " effect_state = 'may_have_occurred', updated_at = ? WHERE id = ?",
            (json.dumps({"reason": reason}), _now(), op["id"]))
        self._audit("system", "operation_needs_review",
                    f"{op['tool_name']} op={op['id']}: {reason}")

    def operations_needing_review(self) -> list[dict]:
        return self.db.query(
            "SELECT * FROM operations WHERE state IN ('needs_review','interrupted')"
            " ORDER BY created_at")

    def resolve_review(self, op_id: str, resolution: str,
                       user_result: str | None = None) -> None:
        """User decides the outcome of an unverifiable operation."""
        if resolution not in ("mark_done", "abandon"):
            raise ToolError("resolution must be 'mark_done' or 'abandon'")
        state = "done" if resolution == "mark_done" else "failed"
        outcome = user_result or ("confirmed by user" if resolution == "mark_done"
                                  else "abandoned by user")
        cur = self.db.execute(
            "UPDATE operations SET state = ?, outcome = ?, updated_at = ?"
            " WHERE id = ? AND state IN ('needs_review','interrupted')",
            (state, json.dumps({"user_resolution": outcome}), _now(), op_id))
        if cur.rowcount != 1:
            raise ToolError(f"no operation {op_id!r} in needs_review")
        self._audit("user", "review_resolution", f"op={op_id} -> {resolution}")

    # -- emergency stop / cooperative cancellation --------------------------------

    def emergency_stop(self) -> dict:
        """Halt execution and cooperatively cancel in-flight operations.

        Awaiting-approval ops (no effect yet) are cancelled outright.
        Running ops get their cancellation token signalled; their final
        state distinguishes interrupted-before-effect (cancelled) from
        effect-may-have-occurred (interrupted -> verify/needs_review).
        Sync handlers in executor threads cannot be force-killed; they are
        reported as interrupted and resolve when the thread returns.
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
