"""External-review batch 3: verdicts in verdicts-batch3.md.

Each test pins a confirmed claim's fix (or a FALSE claim's existing
bound) so the behavior cannot regress silently.
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import json
import threading
import time

import pytest

from nova.config import AgentConfig
from nova.core import tools as tools_mod
from nova.core.autonomy import DeliberationEngine, in_quiet_hours
from nova.core.cancellation import CancellationToken
from nova.core.schema_validation import (
    SchemaError, _compiled_pattern, validate_args, validate_schema)
from nova.core.tools import (
    BuiltinTools, InvalidArguments, ToolError, ToolRegistry, ToolSpec,
    _now, unwrap_operation_outcome)
from nova.db import Database


@pytest.fixture()
def reg(tmp_ws):
    db = Database()
    cfg = AgentConfig(autonomy_level=3)
    registry = ToolRegistry(cfg, db)
    registry.register_builtins()
    yield registry, db, cfg
    db.close()


def _add_tool(registry, name, handler, **kw):
    registry.register(ToolSpec(name, "t", handler, risk_class="low", **kw))
    registry.set_permission(name, True)


def _insert_op(db, op_id, state, outcome=None, intent="i1", tool="note_list",
               created=None):
    db.execute(
        "INSERT INTO operations(id, intent_id, tool_name, args_json,"
        " idempotency_key, state, risk_class, outcome, created_at, updated_at)"
        " VALUES(?,?,?,'{}',?,?,?,?,?,?)",
        (op_id, intent, tool, f"key-{op_id}", state, "low", outcome,
         created or _now(), _now()))


def _lease_outcome(kind="abandoned_handler", expires=None, previous=None):
    return json.dumps({"_nova_lease": {
        "kind": kind, "owner": "owner1",
        "expires_at": expires if expires is not None else time.time() + 600,
        "previous_outcome": previous}})


# -- completed_after_cancel + namespace collision ---------------------------

async def test_completed_after_cancel_flag_persisted_and_duplicate(reg):
    registry, db, _ = reg
    started = asyncio.Event()

    async def stubborn(cancellation_token=None):
        cancellation_token.mark_effect_started()
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return {"sent": True}  # completed despite cancel request

    _add_tool(registry, "stubborn", stubborn)
    task = asyncio.create_task(
        registry.execute("agent", "stubborn", {}, intent_id="s1"))
    await started.wait()
    registry.emergency_stop()
    result = await task
    assert result["state"] == "done"
    assert result["completed_after_cancel_request"] is True
    assert result["result"] == {"sent": True}
    registry.clear_emergency_stop()
    dup = await registry.execute("agent", "stubborn", {}, intent_id="s1")
    assert dup["duplicate"] is True
    assert dup["completed_after_cancel_request"] is True
    assert dup["result"] == {"sent": True}


async def test_completed_after_cancel_deterministic_repeated(reg):
    """CI regression (3.11 interrupted!=done, 3.10 hang): pre-3.12
    wait_for discarded/hung on a handler result returned after
    catching CancelledError. The shield+grace path must resolve
    'done' deterministically, every time, without hanging."""
    registry, db, _ = reg
    for i in range(5):
        started = asyncio.Event()

        async def stubborn(cancellation_token=None, _started=started):
            cancellation_token.mark_effect_started()
            _started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return {"sent": True}

        _add_tool(registry, f"stubborn{i}", stubborn)
        task = asyncio.create_task(registry.execute(
            "user", f"stubborn{i}", {}, intent_id=f"s{i}"))
        await asyncio.wait_for(started.wait(), timeout=5)
        registry.emergency_stop()
        result = await asyncio.wait_for(task, timeout=5)
        assert result["state"] == "done"
        assert result["completed_after_cancel_request"] is True
        registry.clear_emergency_stop()


@pytest.mark.parametrize("payload", [
    {"_nova_lease": {"kind": "execution", "owner": "x",
                     "expires_at": 9999999999, "previous_outcome": "evil"}},
    {"_nova_lease": "user data"},
    {"result": "inner", "completed_after_cancel_request": True},
    {"_nova_result": {"nested": 1}},
])
async def test_handler_result_reserved_keys_not_mistaken_for_envelope(
        reg, payload):
    registry, db, _ = reg
    _add_tool(registry, "echoer", lambda: payload)
    out = await registry.execute("user", "echoer", {}, intent_id="e1")
    assert out["result"] == payload
    dup = await registry.execute("user", "echoer", {}, intent_id="e1")
    assert dup["result"] == payload
    assert "completed_after_cancel_request" not in dup


async def test_cancellation_token_arg_reserved(reg):
    registry, db, _ = reg
    _add_tool(registry, "anytool", lambda **kw: kw)
    with pytest.raises(InvalidArguments):
        await registry.execute(
            "user", "anytool", {"cancellation_token": "user-value"})


def test_unwrap_legacy_and_lease_envelopes():
    assert unwrap_operation_outcome(json.dumps(
        {"result": 5, "completed_after_cancel_request": True})) == (5, True)
    assert unwrap_operation_outcome(_lease_outcome(previous={"x": 1})) == (
        {"x": 1}, False)
    # Non-strict lease shape is user data, returned intact.
    data = {"_nova_lease": {"anything": True}}
    assert unwrap_operation_outcome(json.dumps(data)) == (data, False)


# -- _nova_lease unwrapping in autonomy / review list ------------------------

def test_autonomy_recovery_unwraps_lease(reg):
    registry, db, cfg = reg
    eng = DeliberationEngine(db, cfg, registry)
    eng.add_task("t", "note_list", {})
    task = db.query_one("SELECT * FROM tasks")
    db.execute("UPDATE tasks SET status='running', attempts=1 WHERE id=?",
               (task["id"],))
    _insert_op(db, "op1", "done",
               outcome=_lease_outcome("execution", previous={"x": 1}),
               intent=f"task:{task['id']}")
    recovered = eng.recover_running_tasks()
    assert recovered[0]["status"] == "done"
    assert "_nova_lease" not in recovered[0]["result"]
    assert json.loads(recovered[0]["result"]) == {"x": 1}
    row = db.query_one("SELECT result FROM tasks WHERE id=?", (task["id"],))
    assert "_nova_lease" not in row["result"]


def test_operations_needing_review_unwraps_lease(reg):
    registry, db, _ = reg
    _insert_op(db, "op1", "interrupted",
               outcome=_lease_outcome(previous={"interrupted": "why"}))
    rows = registry.operations_needing_review()
    assert "_nova_lease" not in rows[0]["outcome"]
    assert json.loads(rows[0]["outcome"]) == {"interrupted": "why"}


# -- resolve_review vs abandoned lease ---------------------------------------

def test_resolve_review_blocked_by_live_abandoned_lease(reg):
    registry, db, _ = reg
    _insert_op(db, "op1", "interrupted", outcome=_lease_outcome())
    with pytest.raises(ToolError, match="live abandoned_handler lease"):
        registry.resolve_review("op1", "abandon")
    assert db.query_one(
        "SELECT state FROM operations WHERE id='op1'")["state"] == "interrupted"


def test_resolve_review_allowed_after_lease_expiry(reg):
    registry, db, _ = reg
    _insert_op(db, "op1", "interrupted",
               outcome=_lease_outcome(expires=time.time() - 1))
    registry.resolve_review("op1", "abandon")
    assert db.query_one(
        "SELECT state FROM operations WHERE id='op1'")["state"] == "failed"


# -- run_cycle guards / cancel reconciliation --------------------------------

async def test_run_cycle_does_not_overwrite_concurrent_resolution(reg):
    registry, db, cfg = reg
    eng = DeliberationEngine(db, cfg, registry)
    added = {}

    def changer():
        # Concurrent recovery/user resolution while handler runs.
        db.execute("UPDATE tasks SET status='done', result='concurrent'"
                   " WHERE id=?", (added["task_id"],))
        return {"mine": True}

    _add_tool(registry, "changer", changer)
    added.update(eng.add_task("t", "changer", {}))
    await eng.run_cycle()
    row = db.query_one("SELECT status, result FROM tasks WHERE id=?",
                       (added["task_id"],))
    assert row == {"status": "done", "result": "concurrent"}


async def test_run_cycle_cancel_reconciles_done_op_not_pending(reg):
    registry, db, cfg = reg

    class StubTools:
        def validate_args(self, name, args):
            pass

        def get(self, name):
            return None

        async def execute(self, actor, name, args, intent_id=None,
                          source=None):
            _insert_op(db, "opdone", "done", outcome='{"ok": true}',
                       intent=intent_id, tool=name)
            raise asyncio.CancelledError

    eng = DeliberationEngine(db, cfg, StubTools())
    added = eng.add_task("t", "whatever", {})
    with pytest.raises(asyncio.CancelledError):
        await eng.run_cycle()
    row = db.query_one("SELECT status, result FROM tasks WHERE id=?",
                       (added["task_id"],))
    assert row["status"] == "done"  # not reset to pending for re-execution
    assert json.loads(row["result"]) == {"ok": True}


# -- sync handler returning awaitable -----------------------------------------

async def test_sync_handler_awaitable_not_finished_early(reg):
    registry, db, _ = reg

    def sync_returning_coro():
        async def body():
            await asyncio.sleep(10)
            return {"late": True}
        return body()

    _add_tool(registry, "syncawait", sync_returning_coro,
              timeout_seconds=0.05)
    result = await registry.execute("user", "syncawait", {}, intent_id="sa1")
    assert result["state"] == "interrupted"
    op = db.query_one("SELECT outcome FROM operations WHERE id=?",
                      (result["op_id"],))
    lease = registry._parse_lease(op["outcome"])
    assert lease is not None and lease["kind"] == "abandoned_handler"


async def test_sync_handler_awaitable_completes(reg):
    registry, db, _ = reg

    def sync_returning_coro():
        async def body():
            return {"ok": 1}
        return body()

    _add_tool(registry, "syncawait2", sync_returning_coro)
    out = await registry.execute("user", "syncawait2", {})
    assert out["state"] == "done" and out["result"] == {"ok": 1}


# -- schema validation ---------------------------------------------------------

@pytest.mark.parametrize("value,schema", [
    (1, {"type": [123]}), (1, {"type": 123}), (1, {"type": []}),
    (5, {"minimum": "10"}), (5, {"minimum": None}),
    (5, {"maximum": 10 ** 400}), (5, {"exclusiveMinimum": "x"}),
    ("hi", {"minLength": "5"}), ("hi", {"minLength": None}),
    ("hi", {"maxLength": 1.5}), ([1], {"minItems": "2"}),
    ({}, {"minProperties": "1"}), ({}, {"required": "abc"}),
    ({}, {"required": [1]}), ({"a": 1}, {"properties": []}),
    ({"a": 1}, {"properties": {"a": None}}), ([1], {"items": None}),
    ({"a": 1}, {"additionalProperties": "no"}),
    ({"a": 1}, {"additionalProperties": None}),
    ("a", {"enum": "abc"}), ("a", {"enum": None}), ("a", {"enum": []}),
    (1, {"anyOf": {"type": "string"}}), (1, {"anyOf": [None]}),
    (1, {"allOf": "x"}), ([1, 1], {"uniqueItems": "yes"}),
    (5, {"multipleOf": "2"}), (5, {"multipleOf": 0}),
    (None, None), ([], None), ({}, "x"), ({}, []), ({}, True),
    ({"x": 10 ** 5000}, None), ({"x": 10 ** 5000}, {"type": "object"}),
    (float("nan"), {"minimum": 0}), (10 ** 400, {"minimum": 0}),
])
def test_schema_malformed_inputs_raise_schema_error(value, schema):
    with pytest.raises(SchemaError):
        validate_args(value, schema)


def test_validate_schema_malformed():
    for schema in ("x", [], True, {"properties": {1: {"type": "string"}}},
                   {"minimum": float("inf")}, {"maxLength": -1}):
        with pytest.raises(SchemaError):
            validate_schema(schema)
    validate_schema(None)  # no schema declared: allowed


def test_unique_items_semantics_and_scale():
    validate_args([1, True, "1", {"a": 1, "b": 2}],
                  {"type": "array", "uniqueItems": True})
    with pytest.raises(SchemaError):
        validate_args([1, 1.0], {"uniqueItems": True})
    with pytest.raises(SchemaError):
        validate_args([{"a": 1, "b": 2}, {"b": 2, "a": 1}],
                      {"uniqueItems": True})
    validate_args(list(range(1000)), {"uniqueItems": True})


def test_regex_cache_bounded():
    for i in range(300):
        validate_args(f"v{i}", {"type": "string", "pattern": f"^v{i}$"})
    info = _compiled_pattern.cache_info()
    assert info.maxsize == 128 and info.currsize <= 128


# -- propose_goal TOCTOU / escalation LIKE ------------------------------------

def test_propose_goal_concurrent_dedup(reg):
    registry, db, cfg = reg
    eng = DeliberationEngine(db, cfg, registry)
    results = []
    threads = [threading.Thread(
        target=lambda: results.append(eng.propose_goal("Same goal")))
        for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({r["goal_id"] for r in results}) == 1
    assert db.query_one(
        "SELECT COUNT(*) AS n FROM goals WHERE status='proposed'")["n"] == 1


def test_escalate_exact_json_match_not_like(reg):
    registry, db, cfg = reg
    eng = DeliberationEngine(db, cfg, registry)
    # LIKE pattern for task a%b would match aXb; exact match must not.
    db.execute(
        "INSERT INTO proposals(id,type,content,status,created_at)"
        " VALUES('p0','goal',?,'pending',?)",
        (json.dumps({"task_id": "aXb"}), _now()))
    db.execute(
        "INSERT INTO proposals(id,type,content,status,created_at)"
        " VALUES('bad','goal','not json','pending',?)", (_now(),))
    task = {"id": "a%b", "goal_id": None, "description": "d"}
    eng._escalate(task, "r")
    eng._escalate(task, "r")  # dedup exact
    rows = db.query(
        "SELECT content FROM proposals WHERE type='goal' AND status='pending'")
    mine = [r for r in rows
            if r["content"].startswith("{")
            and json.loads(r["content"]).get("task_id") == "a%b"]
    assert len(mine) == 1


# -- quiet hours ---------------------------------------------------------------

def test_quiet_hours_bad_timezone_fails_closed_not_utc(caplog):
    cfg = AgentConfig(quiet_hours=[22, 7])
    cfg.timezone = "Not/AZone"  # mutated after config validation
    noon_utc = _dt.datetime(2026, 2, 11, 12, 0, tzinfo=_dt.timezone.utc)
    with caplog.at_level("ERROR"):
        assert in_quiet_hours(cfg, noon_utc) is True
    assert "silently using UTC" in caplog.text


def test_quiet_hours_malformed_hours_fail_closed():
    cfg = AgentConfig(quiet_hours=[22, 7])
    cfg.quiet_hours = ("x", 7)
    assert in_quiet_hours(
        cfg, _dt.datetime(2026, 2, 11, 12, 0,
                          tzinfo=_dt.timezone.utc)) is True


# -- note_write ------------------------------------------------------------------

def test_note_write_byte_cap_and_types(tmp_path):
    notes = BuiltinTools(tmp_path / "notes")
    with pytest.raises(InvalidArguments, match="bytes"):
        notes.note_write("big", "\U0001f600" * 60_000)  # 240k bytes, 60k chars
    with pytest.raises(InvalidArguments):
        notes.note_write("x", b"bytes")  # type: ignore[arg-type]
    out = notes.note_write("ok", "é" * 10)
    assert out["bytes"] == 20


def test_note_write_tmp_not_leaked_on_replace_failure(tmp_path, monkeypatch):
    notes = BuiltinTools(tmp_path / "notes")

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(tools_mod.os, "replace", boom)
    with pytest.raises(OSError):
        notes.note_write("a", "content")
    assert list((tmp_path / "notes").iterdir()) == []


# -- call_soon_threadsafe shutdown race -------------------------------------------

def test_emergency_stop_loop_closed_race(reg):
    registry, db, _ = reg
    _insert_op(db, "op1", "running")
    token = CancellationToken("op1")
    registry._active["op1"] = token

    class ClosingLoop:
        def is_closed(self):
            return False

        def call_soon_threadsafe(self, fn):
            raise RuntimeError("Event loop is closed")

    class FakeTask:
        def done(self):
            return False

        def cancel(self):
            pass

    registry._active_tasks["op1"] = (ClosingLoop(), FakeTask())
    summary = registry.emergency_stop()  # must not raise
    assert summary["interrupted_running"][0]["op_id"] == "op1"
    assert token.is_cancelled()


# -- cancellation cooperative default ----------------------------------------------

def test_token_declared_but_never_checkpointed_is_not_clean():
    token = CancellationToken()
    token.mark_handler_started(cooperative=True)
    assert token.effect_may_have_occurred is True
    token.checkpoint()
    assert token.effect_may_have_occurred is False
    token.mark_effect_started()
    assert token.effect_may_have_occurred is True


async def test_handler_ignoring_token_interrupted_not_cancelled(reg):
    registry, db, _ = reg
    started = asyncio.Event()
    effects = []

    async def ignoring(cancellation_token=None):
        effects.append("sent")  # effect, never checkpoint/mark
        started.set()
        await asyncio.sleep(10)

    _add_tool(registry, "ignoring", ignoring)
    task = asyncio.create_task(registry.execute("agent", "ignoring", {}))
    await started.wait()
    registry.emergency_stop()
    result = await task
    assert result["state"] == "interrupted"
    assert result["effect_may_have_occurred"] is True


# -- _model_steps catalog / args -----------------------------------------------------

async def test_model_steps_catalog_filter_before_cap_and_args(reg):
    registry, db, cfg = reg
    for i in range(55):
        registry.register(ToolSpec(f"a{i:02d}", "disabled", lambda: None))
    _add_tool(registry, "zz_allowed", lambda: {"ok": True})
    captured = {}

    class FakeModel:
        async def chat(self, messages, **kwargs):
            captured["payload"] = json.loads(messages[1]["content"])
            return {"content": json.dumps([
                {"description": "good", "tool_name": "zz_allowed",
                 "args": {}},
                {"description": "bad args", "tool_name": "zz_allowed",
                 "args": "oops"},
                {"description": "unknown", "tool_name": "nope", "args": {}},
                {"description": "bad name", "tool_name": ["x"], "args": {}},
            ])}

    eng = DeliberationEngine(db, cfg, registry, model=FakeModel())
    steps = await eng._model_steps("g", "d")
    names = [t["name"] for t in captured["payload"]["available_tools"]]
    assert "zz_allowed" in names  # not dropped behind 55 disabled tools
    assert steps[0]["tool_name"] == "zz_allowed"
    assert steps[1]["tool_name"] is None  # malformed args never coerced
    assert steps[2]["tool_name"] == "nope"  # kept visible, parked later
    assert steps[3]["tool_name"] is None


# -- ordering ties / dead code ---------------------------------------------------------

def test_ordering_ties_deterministic_by_insertion(reg):
    registry, db, cfg = reg
    eng = DeliberationEngine(db, cfg, registry)
    same = "2026-01-01T00:00:00+00:00"
    for gid in ("zzz", "aaa", "mmm"):  # insertion order != id order
        db.execute(
            "INSERT INTO goals(id,title,description,status,priority,"
            "created_at,updated_at) VALUES(?,?,'','proposed',0.5,?,?)",
            (gid, gid, same, same))
    assert [g["id"] for g in eng.list_goals()] == ["zzz", "aaa", "mmm"]
    for op_id in ("opz", "opa"):
        _insert_op(db, op_id, "awaiting_approval", created=_now())
    assert [r["id"] for r in registry.pending_approvals()] == ["opz", "opa"]


def test_dead_code_removed():
    assert not hasattr(ToolRegistry, "_write_operation")
