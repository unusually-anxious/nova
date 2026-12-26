"""v1.1.1 stabilization regression tests: autonomy/background (workstream C).

Covers B10/B13 + A6 wiring. Temp DBs, mocked tools/models only.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json

import pytest

from nova.config import AgentConfig
from nova.core.agent_core import AgentCore
from nova.core.autonomy import DeliberationEngine
from nova.core.tools import ToolRegistry, ToolSpec
from nova.db import Database


def _engine(tmp_ws, level=2):
    db = Database()
    config = AgentConfig(autonomy_level=level)
    reg = ToolRegistry(config, db)
    reg.register_builtins()
    return DeliberationEngine(db, config, reg), db, reg


def _task(db, tid, tool, status="pending", attempts=0, goal_id=None, args="{}"):
    now = "2026-01-01T00:00:00+00:00"
    db.execute(
        "INSERT INTO tasks(id, goal_id, description, tool_name, tool_args_json,"
        " status, attempts, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
        (tid, goal_id, f"task {tid}", tool, args, status, attempts, now, now))


class TestTaskLifecycle:
    @pytest.mark.asyncio
    async def test_head_of_line_failure_does_not_starve_independent(self, tmp_ws):
        eng, db, reg = _engine(tmp_ws)

        def fail():
            raise RuntimeError("boom")

        reg.register(ToolSpec("fails", "x", fail, risk_class="low"))
        reg.set_permission("fails", True)
        _task(db, "t1", "fails")
        _task(db, "t2", "note_list")
        out = await eng.run_cycle()
        assert len(out["executed"]) == 1
        assert db.query_one(
            "SELECT status FROM tasks WHERE id='t2'")["status"] == "done"
        db.close()

    @pytest.mark.asyncio
    async def test_disabled_tool_does_not_burn_attempts_or_break(self, tmp_ws):
        eng, db, reg = _engine(tmp_ws)
        reg.set_permission("note_list", False)  # explicitly disabled
        _task(db, "t1", "note_list")
        _task(db, "t2", "note_read", args=json.dumps({"title": "missing"}))
        out = await eng.run_cycle()
        task = db.query_one("SELECT * FROM tasks WHERE id='t1'")
        assert task["status"] == "pending" and task["attempts"] == 0
        assert any(b["reason"] == "tool_disabled" for b in out["blocked"])
        # Independent second task was still attempted.
        assert db.query_one(
            "SELECT attempts FROM tasks WHERE id='t2'")["attempts"] >= 1
        db.close()

    @pytest.mark.asyncio
    async def test_cancelling_run_cycle_restores_task(self, tmp_ws):
        eng, db, reg = _engine(tmp_ws)
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.sleep(60)

        reg.register(ToolSpec("hangs", "x", hang, risk_class="low"))
        reg.set_permission("hangs", True)
        _task(db, "t1", "hangs")
        cycle = asyncio.create_task(eng.run_cycle())
        await asyncio.wait_for(started.wait(), timeout=5)
        cycle.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cycle
        task = db.query_one("SELECT * FROM tasks WHERE id='t1'")
        assert task["status"] == "pending" and task["attempts"] == 0
        db.close()

    def test_recover_running_tasks_reconciles_operations(self, tmp_ws):
        eng, db, reg = _engine(tmp_ws)
        now = "2026-01-01T00:00:00+00:00"
        _task(db, "done-task", "note_list", status="running", attempts=1)
        _task(db, "orphan", "note_list", status="running", attempts=1)
        _task(db, "review", "note_list", status="running", attempts=1)
        for tid, state in (("done-task", "done"), ("review", "needs_review")):
            db.execute(
                "INSERT INTO operations(id, intent_id, tool_name, args_json,"
                " idempotency_key, state, outcome, risk_class, created_at,"
                " updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (f"op-{tid}", f"task:{tid}", "note_list", "{}", f"k-{tid}",
                 state, '"ok"', "low", now, now))
        eng.recover_running_tasks()
        statuses = {r["id"]: (r["status"], r["attempts"])
                    for r in db.query("SELECT * FROM tasks")}
        assert statuses["done-task"][0] == "done"
        assert statuses["orphan"] == ("pending", 0)
        assert statuses["review"][0] == "need_user_input"
        db.close()

    @pytest.mark.asyncio
    async def test_level1_explicit_only_queues_for_approval(self, tmp_ws):
        eng, db, reg = _engine(tmp_ws, level=1)
        goal = eng.propose_goal("Approved", "desc")
        eng.approve_goal(goal["goal_id"], True)
        _task(db, "explicit", "note_list", goal_id=goal["goal_id"])
        _task(db, "scored", "note_list")
        out = await eng.run_cycle(explicit_only=True)
        assert db.query_one(
            "SELECT status FROM tasks WHERE id='explicit'")["status"] == "blocked"
        assert db.query_one(
            "SELECT status FROM tasks WHERE id='scored'")["status"] == "pending"
        ops = db.query("SELECT * FROM operations WHERE state='awaiting_approval'")
        assert len(ops) == 1
        db.close()


class TestBackgroundReliability:
    @pytest.mark.asyncio
    async def test_reminder_durable_until_acked(self, tmp_ws):
        core = AgentCore(AgentConfig(autonomy_level=0), base_dir=tmp_ws)
        try:
            due = (dt.datetime.now(dt.timezone.utc)
                   - dt.timedelta(seconds=5)).isoformat()
            core.scheduler.add_reminder("stretch", due)
            fired = await core.deliver_due_reminders()
            assert len(fired) == 1
            # No SSE subscriber consumed it: still pending for replay.
            pending = core.pending_notifications()
            assert len(pending) == 1 and pending[0]["message"] == "stretch"
            assert core.ack_notification(pending[0]["delivery_id"])
            assert core.pending_notifications() == []
        finally:
            await core.shutdown()

    @pytest.mark.asyncio
    async def test_maintenance_decay_prune_opt_in_default_off(self, tmp_ws):
        core = AgentCore(AgentConfig(autonomy_level=0), base_dir=tmp_ws)
        calls = []
        core.learning.apply_decay = lambda **kw: calls.append("decay")
        core.memory.prune = lambda keep_max=500, **kw: calls.append("prune") or 0
        try:
            task = asyncio.create_task(core._maintenance_loop())
            await asyncio.sleep(0.05)
            core._stopping.set()
            # _sleep wakes on _stopping and the loop exits cleanly; whether
            # a racing cancel() also lands is scheduler-dependent (flaked
            # on CI Python 3.11), so assert clean termination, not
            # CancelledError.
            await asyncio.wait_for(task, timeout=5)
            assert task.done() and not task.cancelled()
            assert calls == []  # default: nothing destroyed

            core.db.set_setting("maintenance_decay_enabled", "1")
            core.db.set_setting("maintenance_prune_enabled", "1")
            core._stopping = asyncio.Event()
            task = asyncio.create_task(core._maintenance_loop())
            await asyncio.sleep(0.05)
            core._stopping.set()
            await asyncio.wait_for(task, timeout=5)
            assert task.done() and not task.cancelled()
            assert calls == ["decay", "prune"]
        finally:
            await core.shutdown()

    @pytest.mark.asyncio
    async def test_loops_run_immediately_and_supervisor_restarts(self, tmp_ws):
        core = AgentCore(AgentConfig(autonomy_level=0), base_dir=tmp_ws)
        try:
            runs = []
            flaky_calls = {"n": 0}

            async def flaky():
                flaky_calls["n"] += 1
                if flaky_calls["n"] == 1:
                    raise RuntimeError("dead loop")
                runs.append("alive")
                await core._stopping.wait()

            core._stopping = asyncio.Event()
            task = asyncio.create_task(core._supervise("test", flaky))
            await asyncio.sleep(1.2)  # backoff 1s then restart
            assert runs == ["alive"]
            core._stopping.set()
            # Clean exit via _stopping may beat a racing cancel();
            # assert termination, not CancelledError (CI flake class).
            await asyncio.wait_for(task, timeout=5)
            assert task.done()
        finally:
            await core.shutdown()
