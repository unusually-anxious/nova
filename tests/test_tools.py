from __future__ import annotations

import json

import pytest

from nova.config import AgentConfig
from nova.core.tools import (
    ApprovalRequired, BuiltinTools, EmergencyStopped, PermissionDenied,
    ToolDisabled, ToolError, ToolRegistry, ToolSpec, _now, canonical_args,
    idempotency_key,
)
from nova.db import Database


@pytest.fixture()
def registry(tmp_ws):
    db = Database()
    config = AgentConfig(autonomy_level=2)
    reg = ToolRegistry(config, db)
    reg.register_builtins()
    yield reg, db
    db.close()


def _insert_running_op(db, op_id, tool_name, args, intent, key):
    db.execute(
        "INSERT INTO operations(id, intent_id, tool_name, args_json, idempotency_key,"
        " state, risk_class, created_at, updated_at) "
        "VALUES(?,?,?,?,?,'running','low',?,?)",
        (op_id, intent, tool_name, canonical_args(args), key, _now(), _now()),
    )


class TestBuiltins:
    @pytest.mark.asyncio
    async def test_note_write_read_list(self, registry):
        reg, _ = registry
        write = await reg.execute("user", "note_write",
                                  {"title": "todo", "content": "# TODO\nbuy tea"})
        read = await reg.execute("user", "note_read", {"title": "todo"})
        listing = await reg.execute("user", "note_list", {})
        assert write["state"] == "done"
        assert read["result"]["content"].startswith("# TODO")
        assert "todo" in listing["result"]

    def test_sandbox_escape_blocked(self, registry):
        reg, _ = registry
        tools = BuiltinTools(reg.config.notes_dir)
        with pytest.raises(PermissionDenied):
            tools.note_write("../evil", "x")

    @pytest.mark.asyncio
    async def test_read_missing_note(self, registry):
        reg, _ = registry
        with pytest.raises(ToolError):
            await reg.execute("user", "note_read", {"title": "nope"})


@pytest.mark.asyncio
class TestGate:
    async def test_unknown_tool_hard_fails(self, registry):
        reg, _ = registry
        with pytest.raises(ToolError):
            await reg.execute("user", "nonexistent", {})

    async def test_disabled_tool_denied_mid_session(self, registry):
        reg, _ = registry
        reg.set_permission("note_write", False)
        with pytest.raises(ToolDisabled):
            await reg.execute("user", "note_write", {"title": "a", "content": "b"})

    async def test_emergency_stop_blocks_all(self, registry):
        reg, _ = registry
        reg.emergency_stop()
        with pytest.raises(EmergencyStopped):
            await reg.execute("user", "note_list", {})
        reg.clear_emergency_stop()
        await reg.execute("user", "note_list", {})

    async def test_agent_level2_low_risk_allowed(self, registry):
        reg, _ = registry
        assert reg.config.autonomy_level == 2
        result = await reg.execute("agent", "note_write",
                                   {"title": "agent-note", "content": "hi"},
                                   source="autonomy")
        assert result["state"] == "done"

    async def test_agent_level1_low_risk_needs_approval(self, tmp_ws):
        db = Database()
        reg = ToolRegistry(AgentConfig(autonomy_level=1), db)
        reg.register_builtins()
        with pytest.raises(ApprovalRequired) as exc_info:
            await reg.execute("agent", "note_write",
                              {"title": "n", "content": "c"}, source="autonomy")
        assert exc_info.value.op_id
        pending = reg.pending_approvals()
        assert len(pending) == 1
        assert pending[0]["state"] == "awaiting_approval"
        db.close()

    async def test_sensitive_always_needs_approval_even_for_user(self, registry):
        reg, _ = registry
        reg.register(ToolSpec(
            "wipe_everything", "destructive test op",
            lambda: "wiped", risk_class="sensitive",
        ))
        reg.set_permission("wipe_everything", True)
        with pytest.raises(ApprovalRequired):
            await reg.execute("user", "wipe_everything", {})

    async def test_agent_medium_risk_needs_approval_at_level2(self, registry):
        reg, _ = registry
        reg.register(ToolSpec("medium_op", "medium test", lambda: 1, risk_class="medium"))
        reg.set_permission("medium_op", True)
        with pytest.raises(ApprovalRequired):
            await reg.execute("agent", "medium_op", {}, source="autonomy")

    async def test_agent_medium_risk_allowed_at_level3(self, tmp_ws):
        db = Database()
        reg = ToolRegistry(AgentConfig(autonomy_level=3), db)
        reg.register_builtins()
        reg.register(ToolSpec("medium_op", "medium test", lambda: 1, risk_class="medium"))
        reg.set_permission("medium_op", True)
        result = await reg.execute("agent", "medium_op", {}, source="autonomy")
        assert result["state"] == "done"
        db.close()

    async def test_agent_budget_blocks(self, tmp_ws):
        db = Database()
        reg = ToolRegistry(AgentConfig(autonomy_level=2, daily_autonomous_actions=1), db)
        reg.register_builtins()
        reg.register(ToolSpec("low_op", "low test", lambda: 1, risk_class="low"))
        reg.set_permission("low_op", True)
        await reg.execute("agent", "low_op", {}, source="autonomy")
        with pytest.raises(PermissionDenied):
            await reg.execute("agent", "low_op", {}, source="autonomy")
        db.close()


@pytest.mark.asyncio
class TestIdempotency:
    async def test_duplicate_intent_suppressed(self, registry):
        reg, db = registry
        intent = "note_write:2026-02-11"
        args = {"title": "standup", "content": "day 1"}
        r1 = await reg.execute("user", "note_write", args, intent_id=intent)
        r2 = await reg.execute("user", "note_write", args, intent_id=intent)
        assert r1["state"] == "done"
        assert r2["state"] == "done"
        assert r2["duplicate"] is True
        assert len(db.query("SELECT * FROM operations")) == 1

    async def test_same_args_new_intent_executes(self, registry):
        reg, db = registry
        args = {"title": "standup", "content": "day 1"}
        await reg.execute("user", "note_write", args, intent_id="daily:2026-02-11")
        r2 = await reg.execute("user", "note_write", args, intent_id="daily:2026-02-12")
        assert r2["duplicate"] is False
        assert len(db.query("SELECT * FROM operations")) == 2

    def test_key_is_intent_qualified(self):
        args = {"a": 1}
        assert idempotency_key("t", args, "i1") != idempotency_key("t", args, "i2")
        assert idempotency_key("t", args, "i") == idempotency_key("t", {"a": 1}, "i")


@pytest.mark.asyncio
class TestApprovalQueue:
    async def test_approval_executes_with_pinned_args(self, tmp_ws):
        db = Database()
        reg = ToolRegistry(AgentConfig(autonomy_level=1), db)
        reg.register_builtins()
        with pytest.raises(ApprovalRequired) as err:
            await reg.execute("agent", "note_write",
                              {"title": "approved", "content": "pinned"}, source="autonomy")
        result = await reg.approve_operation(err.value.op_id)
        assert result["state"] == "done"
        row = db.query_one("SELECT outcome FROM operations WHERE id = ?", (err.value.op_id,))
        assert json.loads(row["outcome"])["path"].endswith("approved.md")
        db.close()

    async def test_decline(self, tmp_ws):
        db = Database()
        reg = ToolRegistry(AgentConfig(autonomy_level=1), db)
        reg.register_builtins()
        with pytest.raises(ApprovalRequired) as err:
            await reg.execute("agent", "note_write", {"title": "x", "content": "y"})
        reg.decline_operation(err.value.op_id)
        row = db.query_one("SELECT state FROM operations WHERE id = ?", (err.value.op_id,))
        assert row["state"] == "failed"
        db.close()


@pytest.mark.asyncio
class TestRecovery:
    async def test_crashed_running_op_verified_done(self, registry):
        reg, db = registry
        calls = {"verify": 0, "handler": 0}

        def handler(title, content):
            calls["handler"] += 1
            return {"ok": True}

        def verify(args):
            calls["verify"] += 1
            return "done"

        reg.register(ToolSpec("flaky", "test", handler, idempotent=False, verify=verify))
        reg.set_permission("flaky", True)
        args = {"title": "t", "content": "c"}
        _insert_running_op(db, "op-crash", "flaky", args, "intent-1",
                           idempotency_key("flaky", args, "intent-1"))
        result = await reg.execute("user", "flaky", args, intent_id="intent-1")
        assert result["state"] == "done"
        assert calls["verify"] == 1
        assert calls["handler"] == 0, "verify must precede any handler call"

    async def test_unverifiable_irreversible_never_auto_rerun(self, registry):
        reg, db = registry
        calls = {"handler": 0}

        def handler():
            calls["handler"] += 1
            return "side effect"

        reg.register(ToolSpec("irreversible", "no verify", handler, idempotent=False))
        reg.set_permission("irreversible", True)
        _insert_running_op(db, "op2", "irreversible", {}, "intent-x",
                           idempotency_key("irreversible", {}, "intent-x"))
        await reg.execute("user", "irreversible", {}, intent_id="intent-x")
        assert calls["handler"] == 0, "unverifiable op must not be re-executed"
        row = db.query_one("SELECT state FROM operations WHERE id = 'op2'")
        assert row["state"] == "needs_review"

    async def test_recover_startup_pass(self, tmp_ws):
        db = Database()
        reg = ToolRegistry(AgentConfig(), db)
        reg.register_builtins()
        reg.register(ToolSpec("ghost", "removed tool", lambda: 1))
        reg._tools.pop("ghost")
        _insert_running_op(db, "op3", "ghost", {}, "i", "k")
        recovered = await reg.recover()
        assert recovered == [{"op_id": "op3", "resolution": "needs_review"}]
        db.close()

    async def test_resolve_review_by_user(self, registry):
        reg, db = registry
        db.execute(
            "INSERT INTO operations(id, intent_id, tool_name, args_json, idempotency_key,"
            " state, risk_class, created_at, updated_at) "
            "VALUES('op4','i','x','{}','k4','needs_review','low',?,?)",
            (_now(), _now()),
        )
        reg.resolve_review("op4", "mark_done", "user confirmed manually")
        row = db.query_one("SELECT state FROM operations WHERE id = 'op4'")
        assert row["state"] == "done"


class TestAudit:
    @pytest.mark.asyncio
    async def test_denials_are_logged(self, registry):
        reg, db = registry
        reg.emergency_stop()
        try:
            await reg.execute("user", "note_read", {"title": "x"})
        except EmergencyStopped:
            pass
        rows = db.query("SELECT * FROM decision_log WHERE action = 'tool_denied'")
        assert rows and "emergency stop" in rows[-1]["detail"]

    def test_permission_changes_logged(self, registry):
        reg, db = registry
        reg.set_permission("note_read", False)
        rows = db.query("SELECT * FROM decision_log WHERE action = 'tool_permission'")
        assert rows[-1]["detail"].startswith("note_read")
