"""CodeRabbit-style review Majors M7/M8/M9 (cluster C).

M7: plan_review bypass via retry/escalation-accept — a rejected plan
    must never execute.
M8: replan_goal busy-check outside the transaction — must not cancel
    a running/blocked task or resurrect a terminal goal.
M9: concurrent run_cycle calls — the second must skip without parking
    the first cycle's running task or duplicating model spend.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from nova.config import AgentConfig
from nova.core.autonomy import DeliberationEngine
from nova.core.tools import ToolRegistry, ToolSpec
from nova.db import Database


class ScriptedModel:
    """Replies in order; records prompts so spend can be counted."""

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.prompts = []

    async def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        reply = self.replies.pop(0) if self.replies else '{"action":"continue"}'
        return {"content": reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


def _plan_reply(text="hi"):
    return json.dumps([{"description": f"echo {text}",
                        "tool_name": "echo_tool", "args": {"text": text}}])


@pytest.fixture()
def engine(tmp_ws):
    db = Database()
    config = AgentConfig(autonomy_level=3)
    reg = ToolRegistry(config, db)
    reg.register_builtins()
    calls = []
    control = {"started": asyncio.Event(), "release": asyncio.Event(),
               "block": False}

    async def echo(text: str = ""):
        calls.append(text)
        if control["block"]:
            control["started"].set()
            await control["release"].wait()
        return {"echoed": text}

    reg.register(ToolSpec("echo_tool", "echo", echo, risk_class="low"))
    reg.set_permission("echo_tool", True)
    eng = DeliberationEngine(db, config, reg, model=None)
    yield eng, db, reg, calls, control
    db.close()


def _goal(eng, title="Goal"):
    g = eng.propose_goal(title, "do the thing")
    eng.approve_goal(g["goal_id"], True)
    return g["goal_id"]


async def _plan_review(eng, text="hi"):
    """Goal in plan_review with one queued echo task; returns (gid, tid)."""
    gid = _goal(eng)
    eng.model = ScriptedModel([_plan_reply(text)])
    tasks = await eng.plan_goal(gid, require_plan_approval=True)
    assert tasks[0]["status"] == "queued"
    return gid, tasks[0]["task_id"]


def _task_status(db, tid):
    return db.query_one("SELECT status FROM tasks WHERE id = ?",
                        (tid,))["status"]


def _goal_status(db, gid):
    return db.query_one("SELECT status FROM goals WHERE id = ?",
                        (gid,))["status"]


# -- M7: rejected plan cannot execute ---------------------------------------

@pytest.mark.asyncio
class TestM7PlanReviewBypass:
    async def test_rejected_plan_cannot_execute_after_retry(self, engine):
        """Essential M7 regression: retry during plan_review, then the
        user rejects the plan — the retried step must not run."""
        eng, db, _, calls, _ = engine
        gid, tid = await _plan_review(eng)
        db.execute("UPDATE tasks SET status = 'need_user_input' WHERE id = ?",
                   (tid,))
        out = eng.retry_task(tid)
        # Re-queued behind plan approval, never made pending.
        assert out["status"] == "queued"
        assert _task_status(db, tid) == "queued"

        eng.approve_plan(gid, approved=False)
        assert _task_status(db, tid) == "cancelled"
        assert _goal_status(db, gid) == "active"

        # A later cycle may auto-plan the active goal again, but only
        # into plan_review; the rejected step itself never executes.
        eng.model = ScriptedModel([_plan_reply("hi")])
        result = await eng.run_cycle()
        assert result["executed"] == []
        assert calls == []
        assert _task_status(db, tid) == "cancelled"

    async def test_retry_in_plan_review_released_by_plan_approval(
            self, engine):
        eng, db, _, calls, _ = engine
        gid, tid = await _plan_review(eng)
        db.execute("UPDATE tasks SET status = 'cancelled' WHERE id = ?",
                   (tid,))
        assert eng.retry_task(tid)["status"] == "queued"
        # Still gated: a cycle before the decision executes nothing.
        eng.model = ScriptedModel([])
        assert (await eng.run_cycle())["executed"] == []
        assert calls == []

        eng.approve_plan(gid, approved=True)
        assert _task_status(db, tid) == "pending"
        result = await eng.run_cycle()
        assert len(result["executed"]) == 1
        assert calls == ["hi"]

    async def test_escalation_accept_in_plan_review_queues_not_pending(
            self, engine):
        eng, db, _, calls, _ = engine
        gid, tid = await _plan_review(eng)
        db.execute("UPDATE tasks SET status = 'need_user_input' WHERE id = ?",
                   (tid,))
        eng._escalate({"id": tid, "goal_id": gid, "description": "echo hi"},
                      "needs help")
        proposal = db.query_one(
            "SELECT * FROM proposals WHERE type = 'goal'"
            " AND status = 'pending'")
        eng.decide_goal_proposal(proposal["id"], True)
        assert _task_status(db, tid) == "queued"

        eng.approve_plan(gid, approved=False)
        assert _task_status(db, tid) == "cancelled"
        eng.model = ScriptedModel([_plan_reply("hi")])
        await eng.run_cycle()
        assert calls == []

    async def test_reject_plan_cancels_pending_task(self, engine):
        """Even a task already 'pending' during plan_review (legacy or
        raced state) is cancelled by rejection, not left to execute."""
        eng, db, _, calls, _ = engine
        gid, tid = await _plan_review(eng)
        db.execute("UPDATE tasks SET status = 'pending' WHERE id = ?", (tid,))
        eng.approve_plan(gid, approved=False)
        assert _task_status(db, tid) == "cancelled"
        eng.model = ScriptedModel([_plan_reply("hi")])
        await eng.run_cycle()
        assert calls == []

    async def test_retry_outside_plan_review_still_pending(self, engine):
        eng, db, _, calls, _ = engine
        gid, tid = await _plan_review(eng)
        eng.approve_plan(gid, approved=True)
        db.execute("UPDATE tasks SET status = 'need_user_input' WHERE id = ?",
                   (tid,))
        assert eng.retry_task(tid)["status"] == "pending"
        eng.model = ScriptedModel([])
        await eng.run_cycle()
        assert calls == ["hi"]


# -- M8: replan atomicity ----------------------------------------------------

@pytest.mark.asyncio
class TestM8ReplanAtomicity:
    @pytest.mark.parametrize("busy_status", ["running", "blocked"])
    async def test_replan_refuses_busy_and_leaves_everything_untouched(
            self, engine, busy_status):
        eng, db, _, _, _ = engine
        gid, tid = await _plan_review(eng)
        eng.approve_plan(gid, approved=True)
        # A second, still-pending step that a racy replan would cancel
        # before discovering the busy one.
        other = eng.add_task("echo other", "echo_tool", {"text": "other"},
                             goal_id=gid)
        db.execute("UPDATE tasks SET status = ? WHERE id = ?",
                   (busy_status, tid))
        eng.model = ScriptedModel([_plan_reply("new")])
        with pytest.raises(ValueError, match=busy_status):
            await eng.replan_goal(gid)
        # Nothing was cancelled, the goal was not reset, and no model
        # spend happened for a plan that was never going to be used.
        assert _task_status(db, tid) == busy_status
        assert _task_status(db, other["task_id"]) == "pending"
        assert _goal_status(db, gid) == "planned"
        assert eng.model.prompts == []

    @pytest.mark.parametrize("terminal", ["abandoned", "done", "proposed"])
    async def test_replan_does_not_resurrect_terminal_goal(
            self, engine, terminal):
        eng, db, _, _, _ = engine
        gid, tid = await _plan_review(eng)
        db.execute("UPDATE goals SET status = ? WHERE id = ?", (terminal, gid))
        eng.model = ScriptedModel([_plan_reply("new")])
        with pytest.raises(ValueError):
            await eng.replan_goal(gid)
        assert _goal_status(db, gid) == terminal
        assert _task_status(db, tid) == "queued"  # not cancelled either
        assert eng.model.prompts == []

    async def test_replan_still_replaces_unfinished_keeps_done(self, engine):
        eng, db, _, _, _ = engine
        gid, tid = await _plan_review(eng)
        eng.approve_plan(gid, approved=True)
        done = eng.add_task("echo done", "echo_tool", {"text": "done"},
                            goal_id=gid)
        db.execute("UPDATE tasks SET status = 'done' WHERE id = ?",
                   (done["task_id"],))
        eng.model = ScriptedModel([_plan_reply("new")])
        tasks = await eng.replan_goal(gid)
        assert _task_status(db, tid) == "cancelled"
        assert _task_status(db, done["task_id"]) == "done"
        assert tasks and tasks[0]["status"] == "queued"
        assert _goal_status(db, gid) == "plan_review"


# -- M9: concurrent run_cycle ------------------------------------------------

@pytest.mark.asyncio
class TestM9ConcurrentCycle:
    async def _planned_blocking_task(self, eng, db):
        gid, tid = await _plan_review(eng)
        eng.approve_plan(gid, approved=True)
        eng.model = ScriptedModel([])  # react step: continue
        return gid, tid

    async def test_concurrent_cycle_skips_without_parking_running_task(
            self, engine):
        eng, db, _, calls, control = engine
        gid, tid = await self._planned_blocking_task(eng, db)
        control["block"] = True
        first = asyncio.create_task(eng.run_cycle())
        await asyncio.wait_for(control["started"].wait(), timeout=5)
        row = db.query_one("SELECT status, attempts FROM tasks WHERE id = ?",
                           (tid,))
        assert row == {"status": "running", "attempts": 1}
        prompts_before = len(eng.model.prompts)

        # Second concurrent cycle: returns promptly, executes nothing,
        # spends nothing, and does not park/refund the running task.
        second = await asyncio.wait_for(eng.run_cycle(), timeout=5)
        assert second["executed"] == []
        assert second["skipped"] == ["autonomy cycle already running"]
        row = db.query_one("SELECT status, attempts FROM tasks WHERE id = ?",
                           (tid,))
        assert row == {"status": "running", "attempts": 1}
        assert len(eng.model.prompts) == prompts_before

        # Direct recovery mid-cycle is likewise a no-op.
        assert eng.recover_running_tasks() == []
        assert _task_status(db, tid) == "running"

        control["release"].set()
        result = await asyncio.wait_for(first, timeout=5)
        assert len(result["executed"]) == 1
        assert calls == ["hi"]  # exactly once
        assert _task_status(db, tid) == "done"

    async def test_cycle_lock_released_after_completion_and_cancel(
            self, engine):
        eng, db, _, calls, control = engine
        gid, tid = await self._planned_blocking_task(eng, db)
        control["block"] = True
        first = asyncio.create_task(eng.run_cycle())
        await asyncio.wait_for(control["started"].wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        # The lock must not leak: a later cycle runs normally. (The
        # cancelled task itself parks need_user_input on the next
        # cycle: its operation was interrupted, and the stable intent
        # makes the retry verify-first instead of re-executing.)
        control["block"] = False
        fresh = eng.add_task("echo fresh", "echo_tool", {"text": "fresh"})
        result = await asyncio.wait_for(eng.run_cycle(), timeout=5)
        assert "autonomy cycle already running" not in result["skipped"]
        assert _task_status(db, fresh["task_id"]) == "done"
        assert "fresh" in calls

    async def test_recovery_still_works_when_no_cycle_active(self, engine):
        eng, db, _, _, _ = engine
        gid, tid = await self._planned_blocking_task(eng, db)
        db.execute(
            "UPDATE tasks SET status = 'running', attempts = 1 WHERE id = ?",
            (tid,))
        recovered = eng.recover_running_tasks()
        assert [r["id"] for r in recovered] == [tid]
        row = db.query_one("SELECT status, attempts FROM tasks WHERE id = ?",
                           (tid,))
        assert row == {"status": "pending", "attempts": 0}
