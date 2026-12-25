"""Tool registry and the execution boundary (plan v1.4 §12).

Every tool call passes through exactly one gate:
1. Emergency-stop check.
2. Registry lookup — unknown tools hard-fail; disabled tools are denied.
3. Autonomy gate by actor and risk class (sensitive always needs approval).
4. Approval queue with args pinned at queue time.
5. A durable `operations` record BEFORE execution, deduplicated by
   idempotency_key = hash(tool, canonical args, intent_id).
6. Verify-before-retry recovery: a `running` operation found at restart is
   never blindly re-run — its verify callable decides done/absent/unknown;
   unverifiable irreversible operations escalate to needs_review.
7. Audit log before and after, including denials.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import inspect
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nova.config import AgentConfig
from nova.db import Database

logger = logging.getLogger(__name__)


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
    verify: Callable[[dict], str] | None = None   # returns 'done' | 'absent' | 'unknown'
    metadata: dict = field(default_factory=dict)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def canonical_args(args: dict) -> str:
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


def idempotency_key(tool_name: str, args: dict, intent_id: str) -> str:
    payload = f"{tool_name}|{canonical_args(args)}|{intent_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# -- built-in notes tools (sandboxed under config.notes_dir) ------------------

def _sandbox_path(root: Path, title: str) -> Path:
    if ".." in title:
        raise PermissionDenied("sandbox escape blocked")
    slug = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip()
    if not slug:
        raise ToolError("note title must not be empty")
    path = (root / f"{slug}.md").resolve()
    if not str(path).startswith(str(root.resolve())):
        raise PermissionDenied("sandbox escape blocked")
    return path


class BuiltinTools:
    def __init__(self, notes_dir: str | Path) -> None:
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def note_write(self, title: str = "note", content: str = "") -> dict:
        path = _sandbox_path(self.notes_dir, title)
        path.write_text(content, encoding="utf-8")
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


class ToolRegistry:
    """Execution boundary. All tool calls — user or agent — go through execute()."""

    def __init__(self, config: AgentConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self._tools: dict[str, ToolSpec] = {}

    # -- registry ---------------------------------------------------------

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or " " in spec.name:
            raise ToolError("tool name must be a non-empty identifier")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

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
            " updated_at = excluded.updated_at",
            (name, 1 if allowed else 0, self._tools[name].risk_class, _now()),
        )
        self._audit("user", "tool_permission",
                    f"{name} allowed={allowed}")

    def is_allowed(self, name: str) -> bool:
        row = self.db.query_one(
            "SELECT allowed FROM tool_permissions WHERE tool_name = ?", (name,)
        )
        return bool(row and row["allowed"])

    def register_builtins(self) -> None:
        builtins = BuiltinTools(self.config.notes_dir)
        self.register(ToolSpec(
            "note_write", "Write or overwrite a personal note (markdown).",
            builtins.note_write, risk_class="low", idempotent=True,
            verify=builtins.note_verify,
        ))
        self.register(ToolSpec(
            "note_read", "Read one personal note.", builtins.note_read,
            risk_class="low", idempotent=True,
        ))
        self.register(ToolSpec(
            "note_list", "List personal note titles.", builtins.note_list,
            risk_class="low", idempotent=True,
        ))
        for spec in (self._tools["note_write"], self._tools["note_read"],
                     self._tools["note_list"]):
            if not self.is_allowed(spec.name):
                self.set_permission(spec.name, True)

    # -- audit --------------------------------------------------------------

    def _audit(self, actor: str, action: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) VALUES(?,?,?,?)",
            (actor, action, detail, _now()),
        )

    # -- autonomy gate --------------------------------------------------------

    def _gate(self, actor: str, risk_class: str) -> str:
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
            "SELECT COUNT(*) AS n FROM decision_log WHERE actor = 'agent' "
            "AND action = 'tool_execution_start' AND created_at >= ?",
            (_now()[:10],),
        )
        return int(row["n"]) if row else 0

    # -- execute ----------------------------------------------------------------

    async def execute(
        self,
        actor: str,
        tool_name: str,
        args: dict,
        intent_id: str | None = None,
        source: str = "conversation",
    ) -> dict:
        if self.db.get_setting("emergency_stop") == "1":
            self._audit(actor, "tool_denied", f"{tool_name}: emergency stop active")
            raise EmergencyStopped("emergency stop is active")
        spec = self._tools.get(tool_name)
        if spec is None:
            self._audit(actor, "tool_denied", f"{tool_name}: unknown tool")
            raise UnknownTool(tool_name)
        if not self.is_allowed(tool_name):
            self._audit(actor, "tool_denied", f"{tool_name}: tool disabled by user")
            raise ToolDisabled(tool_name)

        intent_id = intent_id or uuid.uuid4().hex
        key = idempotency_key(tool_name, args, intent_id)

        existing = self.db.query_one(
            "SELECT * FROM operations WHERE idempotency_key = ?", (key,)
        )
        if existing is not None:
            if existing["state"] == "done":
                return {
                    "op_id": existing["id"], "state": "done",
                    "result": json.loads(existing["outcome"]),
                    "duplicate": True,
                }
            if existing["state"] == "awaiting_approval":
                raise ApprovalRequired(existing["id"])
            if existing["state"] == "running":
                return await self._recover_running(spec, dict(existing))

        decision = self._gate(actor, spec.risk_class)
        if decision == "approval":
            op_id = uuid.uuid4().hex
            self._write_operation(op_id, intent_id, tool_name, args, key,
                                  "awaiting_approval", spec.risk_class)
            self._audit(actor, "tool_approval_required", f"{tool_name} op={op_id}")
            raise ApprovalRequired(op_id)
        if actor == "agent" and self._autonomous_actions_today() >= self.config.daily_autonomous_actions:
            self._audit("agent", "tool_denied", f"{tool_name}: daily autonomous budget")
            raise PermissionDenied("daily autonomous action budget reached")

        op_id = uuid.uuid4().hex
        self._write_operation(op_id, intent_id, tool_name, args, key,
                              "running", spec.risk_class)
        self._audit(actor, "tool_execution_start",
                    f"{tool_name} op={op_id} intent={intent_id} source={source}")
        result = await self._run(spec, args)
        outcome = json.dumps(result, default=str)
        self.db.execute(
            "UPDATE operations SET state = 'done', outcome = ?, updated_at = ? WHERE id = ?",
            (outcome, _now(), op_id),
        )
        self._audit(actor, "tool_execution_result", f"{tool_name} op={op_id} state=done")
        return {"op_id": op_id, "state": "done", "result": result, "duplicate": False}

    async def _run(self, spec: ToolSpec, args: dict) -> Any:
        try:
            if inspect.iscoroutinefunction(spec.handler):
                return await spec.handler(**args)
            return await asyncio.get_running_loop().run_in_executor(
                None, lambda: spec.handler(**args)
            )
        except TypeError as exc:
            raise ToolError(f"invalid arguments for {spec.name}: {exc}") from exc

    def _write_operation(self, op_id, intent_id, tool_name, args, key, state, risk) -> None:
        self.db.execute(
            "INSERT INTO operations(id, intent_id, tool_name, args_json, idempotency_key,"
            " state, risk_class, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (op_id, intent_id, tool_name, canonical_args(args), key, state, risk,
             _now(), _now()),
        )

    # -- approval queue ---------------------------------------------------------

    def pending_approvals(self) -> list[dict]:
        return self.db.query(
            "SELECT * FROM operations WHERE state = 'awaiting_approval' ORDER BY created_at"
        )

    async def approve_operation(self, op_id: str) -> dict:
        """User approval executes with the args pinned at queue time."""
        op = self.db.query_one(
            "SELECT * FROM operations WHERE id = ? AND state = 'awaiting_approval'",
            (op_id,),
        )
        if not op:
            raise ToolError(f"no operation {op_id!r} awaiting approval")
        spec = self._tools.get(op["tool_name"])
        if spec is None:
            raise UnknownTool(op["tool_name"])
        args = json.loads(op["args_json"])
        self.db.execute(
            "UPDATE operations SET state = 'running', updated_at = ? WHERE id = ?",
            (_now(), op_id),
        )
        self._audit("user", "tool_approved", f"{op['tool_name']} op={op_id}")
        result = await self._run(spec, args)
        self.db.execute(
            "UPDATE operations SET state = 'done', outcome = ?, updated_at = ? WHERE id = ?",
            (json.dumps(result, default=str), _now(), op_id),
        )
        self._audit("user", "tool_execution_result", f"{op['tool_name']} op={op_id} state=done")
        return {"op_id": op_id, "state": "done", "result": result}

    def decline_operation(self, op_id: str) -> None:
        op = self.db.query_one(
            "SELECT * FROM operations WHERE id = ? AND state = 'awaiting_approval'",
            (op_id,),
        )
        if not op:
            raise ToolError(f"no operation {op_id!r} awaiting approval")
        self.db.execute(
            "UPDATE operations SET state = 'failed', outcome = ?, updated_at = ? WHERE id = ?",
            (json.dumps({"declined": True}), _now(), op_id),
        )
        self._audit("user", "tool_declined", f"{op['tool_name']} op={op_id}")

    # -- recovery -----------------------------------------------------------------

    async def recover(self) -> list[dict]:
        """Startup pass: resolve operations left in `running` by a crash."""
        recovered = []
        for op in self.db.query("SELECT * FROM operations WHERE state = 'running'"):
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
            except Exception as exc:  # noqa: BLE001 — verification must not crash recovery
                logger.warning("verify failed for %s: %s", op["tool_name"], exc)
                verification = "unknown"
        if verification == "done":
            self.db.execute(
                "UPDATE operations SET state = 'done', outcome = ?, updated_at = ? WHERE id = ?",
                (json.dumps({"verified_after_crash": True}), _now(), op["id"]),
            )
            return {"op_id": op["id"], "state": "done"}
        if verification == "absent" and spec.idempotent:
            result = await self._run(spec, args)
            self.db.execute(
                "UPDATE operations SET state = 'done', outcome = ?, updated_at = ? WHERE id = ?",
                (json.dumps(result, default=str), _now(), op["id"]),
            )
            return {"op_id": op["id"], "state": "done"}
        self._needs_review(op, f"verification={verification} idempotent={spec.idempotent}")
        return {"op_id": op["id"], "state": "needs_review"}

    async def _call_verify(self, spec: ToolSpec, args: dict) -> str:
        if inspect.iscoroutinefunction(spec.verify):
            return await spec.verify(args)
        return spec.verify(args)

    def _needs_review(self, op: dict, reason: str) -> None:
        self.db.execute(
            "UPDATE operations SET state = 'needs_review', outcome = ?, updated_at = ? "
            "WHERE id = ?",
            (json.dumps({"reason": reason}), _now(), op["id"]),
        )
        self._audit("system", "operation_needs_review",
                    f"{op['tool_name']} op={op['id']}: {reason}")

    def operations_needing_review(self) -> list[dict]:
        return self.db.query(
            "SELECT * FROM operations WHERE state = 'needs_review' ORDER BY created_at"
        )

    def resolve_review(self, op_id: str, resolution: str, user_result: str | None = None) -> None:
        """User decides the outcome of an unverifiable operation."""
        if resolution not in ("mark_done", "abandon"):
            raise ToolError("resolution must be 'mark_done' or 'abandon'")
        op = self.db.query_one("SELECT * FROM operations WHERE id = ?", (op_id,))
        if not op or op["state"] != "needs_review":
            raise ToolError(f"no operation {op_id!r} in needs_review")
        state = "done" if resolution == "mark_done" else "failed"
        outcome = user_result or ("confirmed by user" if resolution == "mark_done"
                                  else "abandoned by user")
        self.db.execute(
            "UPDATE operations SET state = ?, outcome = ?, updated_at = ? WHERE id = ?",
            (state, json.dumps({"user_resolution": outcome}), _now(), op_id),
        )
        self._audit("user", "review_resolution", f"op={op_id} -> {resolution}")

    # -- emergency stop ----------------------------------------------------------

    def emergency_stop(self) -> None:
        self.db.set_setting("emergency_stop", "1")
        self._audit("user", "emergency_stop", "all tool execution halted")

    def clear_emergency_stop(self) -> None:
        self.db.set_setting("emergency_stop", "0")
        self._audit("user", "emergency_stop_cleared", "tool execution resumed")
