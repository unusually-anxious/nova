"""v1.1.1 stabilization regressions: execution safety (workstream A).

Covers audit A2/A3/A5/B3/B10/B11 + note slug collisions. Mocked handlers
and temp DBs only.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from nova.config import AgentConfig
from nova.core.cancellation import CancellationToken, OperationCancelled
from nova.core.tools import (
    ApprovalRequired, BuiltinTools, EmergencyStopped, InvalidArguments,
    PermissionDenied, ToolDisabled, ToolError, ToolRegistry, ToolSpec, _now,
    canonical_args, idempotency_key,
)
from nova.db import Database


def _registry(tmp_ws, level=4, daily=10, db=None):
    cfg = AgentConfig(autonomy_level=level, daily_autonomous_actions=daily,
                      notes_dir=str(tmp_ws / "notes"))
    db = db or Database()
    reg = ToolRegistry(cfg, db)
    reg.register_builtins()
    return reg, db, cfg


def _seed_op(db, op_id, tool_name, args=None, state="running", actor="agent",
             risk="low", created_at=None):
    args = args or {}
    db.execute(
        "INSERT INTO operations(id, intent_id, tool_name, args_json,"
        " idempotency_key, state, risk_class, actor, created_at, updated_at)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)",
        (op_id, f"intent-{op_id}", tool_name, canonical_args(args),
         idempotency_key(tool_name, args, f"intent-{op_id}"), state, risk,
         actor, created_at or _now(), _now()))


def _expire_lease(db, op_id):
    row = db.query_one("SELECT outcome FROM operations WHERE id = ?", (op_id,))
    data = json.loads(row["outcome"])
    data["_nova_lease"]["expires_at"] = 0
    db.execute("UPDATE operations SET outcome = ? WHERE id = ?",
               (json.dumps(data), op_id))


# -- A2: concurrent recovery claim -------------------------------------------

def test_concurrent_recovery_two_registries_executes_once(tmp_ws):
    db_path = str(tmp_ws / "nova.db")
    db1 = Database(db_path)
    reg1, _, cfg = _registry(tmp_ws, db=db1)
    db2 = Database(db_path)
    reg2 = ToolRegistry(cfg, db2)
    effects = []
    lock = threading.Lock()

    def handler(x=0):
        with lock:
            effects.append(x)
        time.sleep(0.2)
        return {"x": x}

    for reg in (reg1, reg2):
        reg.register(ToolSpec("rec_tool", "r", handler, risk_class="low",
                              idempotent=True, verify=lambda args: "absent"))
        reg.set_permission("rec_tool", True)
    _seed_op(db1, "op1", "rec_tool", {"x": 1})
    threads = [threading.Thread(target=lambda r=r: asyncio.run(r.recover()))
               for r in (reg1, reg2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert effects == [1]
    assert db1.query_one(
        "SELECT state FROM operations WHERE id='op1'")["state"] == "done"
    db1.close()
    db2.close()


@pytest.mark.asyncio
async def test_live_lease_blocks_recovery_expired_lease_reclaims(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    calls = []
    reg.register(ToolSpec("rec_tool", "r", lambda x=0: calls.append(x) or {},
                          risk_class="low", idempotent=True,
                          verify=lambda args: "absent"))
    reg.set_permission("rec_tool", True)
    _seed_op(db, "op1", "rec_tool", {"x": 1})
    owner = reg._claim_lease("op1", "execution")
    assert owner
    recovered = await reg.recover()
    assert recovered == [{"op_id": "op1", "resolution": "running"}]
    assert calls == []
    _expire_lease(db, "op1")
    recovered = await reg.recover()
    assert recovered == [{"op_id": "op1", "resolution": "done"}]
    assert calls == [1]
    db.close()


@pytest.mark.asyncio
async def test_stale_lease_reclaim_never_blind_retries_unknown(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    calls = []
    reg.register(ToolSpec("rec_tool", "r", lambda x=0: calls.append(x) or {},
                          risk_class="low", idempotent=True,
                          verify=lambda args: "unknown"))
    reg.set_permission("rec_tool", True)
    _seed_op(db, "op1", "rec_tool", {"x": 1})
    assert reg._claim_lease("op1", "recovery")
    _expire_lease(db, "op1")  # crashed during recovery
    recovered = await reg.recover()
    assert recovered[0]["resolution"] == "needs_review"
    assert calls == []
    db.close()


# -- A3: recovery re-runs the full gate ---------------------------------------

@pytest.mark.asyncio
async def test_recovery_sensitive_at_autonomy0_goes_to_approval(tmp_ws):
    reg, db, _ = _registry(tmp_ws, level=0)
    calls = []
    reg.register(ToolSpec("sens", "s", lambda: calls.append(1) or {"ok": 1},
                          risk_class="sensitive", idempotent=True,
                          verify=lambda args: "absent"))
    reg.set_permission("sens", True)
    _seed_op(db, "op1", "sens", {}, risk="sensitive")
    recovered = await reg.recover()
    assert recovered == [{"op_id": "op1", "resolution": "awaiting_approval"}]
    assert calls == []
    assert len(reg.pending_approvals()) == 1
    result = await reg.approve_operation("op1")
    assert result["state"] == "done" and calls == [1]
    db.close()


@pytest.mark.asyncio
async def test_recovery_low_risk_below_autonomy_goes_to_approval(tmp_ws):
    reg, db, _ = _registry(tmp_ws, level=1)
    calls = []
    reg.register(ToolSpec("low_tool", "l", lambda: calls.append(1) or {},
                          risk_class="low", idempotent=True,
                          verify=lambda args: "absent"))
    reg.set_permission("low_tool", True)
    _seed_op(db, "op1", "low_tool", {})
    assert (await reg.recover())[0]["resolution"] == "awaiting_approval"
    assert calls == []
    db.close()


@pytest.mark.asyncio
async def test_recovery_under_emergency_stop_queues_not_executes(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    calls = []
    reg.register(ToolSpec("low_tool", "l", lambda: calls.append(1) or {},
                          risk_class="low", idempotent=True,
                          verify=lambda args: "absent"))
    reg.set_permission("low_tool", True)
    reg.emergency_stop()
    _seed_op(db, "op1", "low_tool", {})
    assert (await reg.recover())[0]["resolution"] == "awaiting_approval"
    assert calls == []
    with pytest.raises(EmergencyStopped):
        await reg.approve_operation("op1")
    assert calls == []
    reg.clear_emergency_stop()
    assert (await reg.approve_operation("op1"))["state"] == "done"
    assert calls == [1]
    db.close()


@pytest.mark.asyncio
async def test_recovery_budget_exhausted_goes_to_approval(tmp_ws):
    reg, db, _ = _registry(tmp_ws, daily=1)
    calls = []
    reg.register(ToolSpec("low_tool", "l", lambda: calls.append(1) or {},
                          risk_class="low", idempotent=True,
                          verify=lambda args: "absent"))
    reg.set_permission("low_tool", True)
    _seed_op(db, "other", "low_tool", {}, state="done")
    _seed_op(db, "op1", "low_tool", {}, created_at="2020-01-01T00:00:00+00:00")
    assert (await reg.recover())[0]["resolution"] == "awaiting_approval"
    assert calls == []
    db.close()


@pytest.mark.asyncio
async def test_recovery_disabled_or_bad_schema_needs_review(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    calls = []
    schema = {"type": "object", "properties": {"x": {"type": "integer"}},
              "required": ["x"], "additionalProperties": False}
    reg.register(ToolSpec("low_tool", "l", lambda x=0: calls.append(x) or {},
                          risk_class="low", idempotent=True,
                          verify=lambda args: "absent", input_schema=schema))
    reg.set_permission("low_tool", False)
    _seed_op(db, "op1", "low_tool", {"x": 1})
    assert (await reg.recover())[0]["resolution"] == "needs_review"
    reg.set_permission("low_tool", True)
    _seed_op(db, "op2", "low_tool", {"x": "bad"})
    assert (await reg.recover())[0]["resolution"] == "needs_review"
    assert calls == []
    rows = {r["id"]: r for r in db.query("SELECT * FROM operations")}
    assert rows["op1"]["effect_state"] == "none"  # verified absent
    db.close()


# -- A5: observable cancellation ----------------------------------------------

def test_note_write_cancelled_before_effect_is_clean(tmp_ws):
    tools = BuiltinTools(tmp_ws / "notes")
    token = CancellationToken("op")
    token.mark_handler_started(cooperative=True)
    token.cancel("emergency stop")
    with pytest.raises(OperationCancelled) as err:
        tools.note_write("a", "content", cancellation_token=token)
    assert err.value.effect_may_have_occurred is False
    assert not (tmp_ws / "notes" / "a.md").exists()


@pytest.mark.asyncio
async def test_registry_note_write_stop_before_effect_cancelled(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    spec = reg.get("note_write")
    original = spec.handler

    async def wrapper(title, content, cancellation_token=None):
        reg.emergency_stop()
        return original(title, content, cancellation_token)

    spec.handler = wrapper
    result = await reg.execute("user", "note_write",
                               {"title": "a", "content": "x"})
    assert result["state"] == "cancelled"
    assert result["effect_may_have_occurred"] is False
    op = db.query_one("SELECT * FROM operations")
    assert op["state"] == "cancelled" and op["effect_state"] == "none"
    assert not (tmp_ws / "notes" / "a.md").exists()
    db.close()


@pytest.mark.asyncio
async def test_registry_note_write_stop_after_effect_verify_resolves(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    spec = reg.get("note_write")
    original = spec.handler

    async def wrapper(title, content, cancellation_token=None):
        result = original(title, content, cancellation_token)
        reg.emergency_stop()
        cancellation_token.checkpoint()  # raises, effect already started
        return result

    spec.handler = wrapper
    result = await reg.execute("user", "note_write",
                               {"title": "a", "content": "x"})
    # Prompt verify (note exists with expected content) resolves to done
    # without waiting for a restart/recover().
    assert result["state"] == "done" and result.get("verified") is True
    assert db.query_one("SELECT state FROM operations")["state"] == "done"
    assert (tmp_ws / "notes" / "a.md").read_text() == "x"
    db.close()


@pytest.mark.asyncio
async def test_mcp_dispatch_cancellation_is_interrupted(tmp_ws):
    reg, db, _ = _registry(tmp_ws)

    async def mcp_handler(cancellation_token=None, **kwargs):
        cancellation_token.raise_if_cancelled()
        await asyncio.sleep(10)  # remote call in flight
        return {}

    reg.register(ToolSpec("mcp_srv_tool", "m", mcp_handler, risk_class="low",
                          metadata={"source": "mcp:srv"}))
    reg.set_permission("mcp_srv_tool", True)
    task = asyncio.create_task(reg.execute("agent", "mcp_srv_tool", {}))
    await asyncio.sleep(0.05)
    reg.emergency_stop()
    result = await task
    assert result["state"] == "interrupted"
    assert result["effect_may_have_occurred"] is True
    db.close()


@pytest.mark.asyncio
async def test_prompt_verify_absent_nonidempotent_cancelled_unknown_stays(tmp_ws):
    reg, db, _ = _registry(tmp_ws)

    async def effectful(cancellation_token=None):
        cancellation_token.mark_effect_started()
        await asyncio.sleep(10)

    reg.register(ToolSpec("eff_absent", "e", effectful, risk_class="low",
                          idempotent=False, verify=lambda args: "absent"))
    reg.set_permission("eff_absent", True)
    task = asyncio.create_task(reg.execute("agent", "eff_absent", {}))
    await asyncio.sleep(0.05)
    reg.emergency_stop()
    assert (await task)["state"] == "cancelled"
    reg.clear_emergency_stop()

    reg.register(ToolSpec("eff_unknown", "e", effectful, risk_class="low",
                          idempotent=True, verify=lambda args: "unknown"))
    reg.set_permission("eff_unknown", True)
    task = asyncio.create_task(reg.execute("agent", "eff_unknown", {}))
    await asyncio.sleep(0.05)
    reg.emergency_stop()
    assert (await task)["state"] == "interrupted"
    states = {r["tool_name"]: r["state"]
              for r in db.query("SELECT * FROM operations")}
    assert states == {"eff_absent": "cancelled", "eff_unknown": "interrupted"}
    db.close()


# -- B3: disable TOCTOU --------------------------------------------------------

@pytest.mark.asyncio
async def test_disable_toctou_direct_execute_and_approve(tmp_ws):
    reg, db, _ = _registry(tmp_ws, level=1)
    calls = []
    reg.register(ToolSpec("low_tool", "l", lambda: calls.append(1) or {},
                          risk_class="low"))
    reg.set_permission("low_tool", True)
    original_validate = reg.validate_args

    def disabling_validate(name, args):
        original_validate(name, args)
        reg.set_permission(name, False)

    reg.validate_args = disabling_validate
    with pytest.raises(ToolDisabled):
        await reg.execute("user", "low_tool", {}, intent_id="direct")
    assert calls == []

    reg.validate_args = original_validate
    reg.set_permission("low_tool", True)
    with pytest.raises(ApprovalRequired) as err:
        await reg.execute("agent", "low_tool", {}, intent_id="queued")
    reg.validate_args = disabling_validate
    with pytest.raises(ToolDisabled):
        await reg.approve_operation(err.value.op_id)
    assert calls == []
    states = [r["state"] for r in
              db.query("SELECT state FROM operations ORDER BY created_at")]
    assert states == ["cancelled", "cancelled"]
    db.close()


# -- B10: timeout + daily budget ----------------------------------------------

@pytest.mark.asyncio
async def test_async_handler_timeout_interrupted_and_verify_done(tmp_ws):
    reg, db, _ = _registry(tmp_ws)

    async def hang():
        await asyncio.sleep(30)
        return {}

    reg.register(ToolSpec("hang", "h", hang, risk_class="low",
                          timeout_seconds=0.05))
    reg.set_permission("hang", True)
    result = await reg.execute("agent", "hang", {})
    assert result["state"] == "interrupted" and result["timed_out"] is True

    reg.register(ToolSpec("hang_verified", "h", hang, risk_class="low",
                          timeout_seconds=0.05, verify=lambda args: "done"))
    reg.set_permission("hang_verified", True)
    result = await reg.execute("agent", "hang_verified", {})
    assert result["state"] == "done" and result.get("verified") is True
    db.close()


@pytest.mark.asyncio
async def test_sync_handler_timeout_abandons_thread_under_lease(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    effects = []

    def slow():
        time.sleep(0.25)
        effects.append(1)
        return {}

    reg.register(ToolSpec(
        "slow_sync", "s", slow, risk_class="low", idempotent=True,
        timeout_seconds=0.05,
        verify=lambda args: "done" if effects else "absent"))
    reg.set_permission("slow_sync", True)
    result = await reg.execute("agent", "slow_sync", {})
    assert result["state"] == "interrupted" and result["timed_out"] is True
    # Abandoned-handler lease: immediate recovery must not re-run.
    recovered = await reg.recover()
    assert recovered[0]["resolution"] == "interrupted"
    await asyncio.sleep(0.35)
    assert effects == [1]
    op = db.query_one("SELECT * FROM operations")
    _expire_lease(db, op["id"])
    recovered = await reg.recover()
    assert recovered[0]["resolution"] == "done"  # verify saw the effect
    assert effects == [1]  # handler ran exactly once
    db.close()


@pytest.mark.asyncio
async def test_daily_budget_counts_failed_and_awaiting_attempts(tmp_ws):
    reg, db, _ = _registry(tmp_ws, daily=2)

    def fail():
        raise ToolError("deliberate")

    reg.register(ToolSpec("fail_tool", "f", fail, risk_class="low"))
    reg.set_permission("fail_tool", True)
    for i in range(2):
        with pytest.raises(ToolError):
            await reg.execute("agent", "fail_tool", {}, intent_id=f"f{i}")
    with pytest.raises(PermissionDenied):
        await reg.execute("agent", "fail_tool", {}, intent_id="f2")
    assert len(db.query("SELECT * FROM operations")) == 2
    db.close()

    reg, db, _ = _registry(tmp_ws, level=1, daily=1)
    with pytest.raises(ApprovalRequired):
        await reg.execute("agent", "note_write",
                          {"title": "a", "content": "x"}, intent_id="a1")
    with pytest.raises(PermissionDenied):
        await reg.execute("agent", "note_write",
                          {"title": "b", "content": "y"}, intent_id="a2")
    db.close()


def test_daily_budget_concurrent_threads_atomic(tmp_ws):
    reg, db, _ = _registry(tmp_ws, daily=1)
    calls = []

    def handler():
        calls.append(1)
        time.sleep(0.1)
        return {}

    reg.register(ToolSpec("low_tool", "l", handler, risk_class="low"))
    reg.set_permission("low_tool", True)
    outcomes = []

    def worker(i):
        try:
            outcomes.append(asyncio.run(
                reg.execute("agent", "low_tool", {}, intent_id=f"i{i}")))
        except Exception as exc:  # noqa: BLE001
            outcomes.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(calls) == 1
    assert sum(1 for o in outcomes if isinstance(o, dict)) == 1
    assert sum(1 for o in outcomes if isinstance(o, PermissionDenied)) == 4
    db.close()


# -- B11: TypeError classification ---------------------------------------------

@pytest.mark.asyncio
async def test_handler_internal_typeerror_needs_review(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    effects = []

    def buggy(x=0):
        effects.append(x)
        raise TypeError("internal bug after effect")

    reg.register(ToolSpec("buggy", "b", buggy, risk_class="low"))
    reg.set_permission("buggy", True)
    with pytest.raises(ToolError):
        await reg.execute("agent", "buggy", {"x": 1})
    assert effects == [1]
    op = db.query_one("SELECT * FROM operations")
    assert op["state"] == "needs_review"
    db.close()


@pytest.mark.asyncio
async def test_binding_typeerror_is_pre_effect_failed(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    calls = []

    def needs_x(x):
        calls.append(x)
        return {}

    reg.register(ToolSpec("needs_x", "n", needs_x, risk_class="low"))
    reg.set_permission("needs_x", True)
    with pytest.raises(InvalidArguments):
        await reg.execute("agent", "needs_x", {})
    assert calls == []
    op = db.query_one("SELECT * FROM operations")
    assert op["state"] == "failed" and op["effect_state"] == "none"
    db.close()


# -- slug collisions -------------------------------------------------------------

@pytest.mark.asyncio
async def test_note_slug_collisions_never_overwrite(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    for title, content in (("a!", "first"), ("a?", "second"), ("a_", "third")):
        result = await reg.execute("user", "note_write",
                                   {"title": title, "content": content})
        assert result["state"] == "done"
    for title, content in (("a!", "first"), ("a?", "second"), ("a_", "third")):
        read = await reg.execute("user", "note_read", {"title": title})
        assert read["result"]["content"] == content
    assert len(list((tmp_ws / "notes").glob("*.md"))) == 3
    db.close()


@pytest.mark.asyncio
async def test_registry_configurable_timeout(tmp_ws):
    reg, db, cfg = _registry(tmp_ws)
    cfg.tool_execution_timeout_seconds = 0.05

    async def hang():
        await asyncio.sleep(30)

    reg.register(ToolSpec("hang_cfg", "h", hang, risk_class="low"))
    reg.set_permission("hang_cfg", True)
    result = await reg.execute("agent", "hang_cfg", {})
    assert result["state"] == "interrupted" and result["timed_out"] is True
    db.close()
