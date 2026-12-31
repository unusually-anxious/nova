"""Autonomy improvements: goal lifecycle, /stop, chat/goal dedupe,
sequential steps, honest level 4, and local-day action budgets."""
from __future__ import annotations

import asyncio
import datetime as dt
import json

import pytest

from nova.config import AgentConfig
from nova.core.autonomy import DeliberationEngine
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.core.tools import ToolRegistry, ToolSpec
from nova.db import Database


class FakeModel:
    def __init__(self, reply: str):
        self.reply = reply

    async def chat(self, messages, **kwargs):
        return {"content": self.reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


def _engine(tmp_ws, level=2, model=None):
    db = Database()
    config = AgentConfig(autonomy_level=level, notes_dir=str(tmp_ws / "notes"))
    reg = ToolRegistry(config, db)
    reg.register_builtins()
    return DeliberationEngine(db, config, reg, model=model), db, reg, config


def _task(db, tid, tool, goal_id, created, status="pending", args="{}"):
    db.execute(
        "INSERT INTO tasks(id, goal_id, description, tool_name, tool_args_json,"
        " status, attempts, created_at, updated_at) VALUES(?,?,?,?,?,?,0,?,?)",
        (tid, goal_id, f"task {tid}", tool, args, status, created, created))


@pytest.mark.asyncio
async def test_approve_then_plan_unplanned_goal_creates_tasks(tmp_ws):
    model = FakeModel(json.dumps([{
        "description": "write a note", "tool_name": "note_write",
        "args": {"title": "tea", "content": "hello"}}]))
    eng, db, _, _ = _engine(tmp_ws, model=model)
    goal = eng.propose_goal("Tea note", "write it")
    eng.approve_goal(goal["goal_id"], True)
    planned = await eng.plan_unplanned_goals()
    assert planned and planned[0]["goal_id"] == goal["goal_id"]
    tasks = eng.list_tasks(goal["goal_id"])
    assert len(tasks) == 1 and tasks[0]["tool_name"] == "note_write"
    # Grok item 3: auto-planned steps await plan approval, not execution.
    assert tasks[0]["status"] == "queued"
    assert eng.list_goals(status="plan_review")[0]["tasks"]
    eng.approve_plan(goal["goal_id"], approved=True)
    assert eng.list_goals(status="planned")[0]["tasks"]
    db.close()


@pytest.mark.asyncio
async def test_goal_marked_done_when_tasks_succeed(tmp_ws):
    eng, db, _, _ = _engine(tmp_ws, level=2)
    goal = eng.propose_goal("List notes", "list")
    eng.approve_goal(goal["goal_id"], True)
    db.execute("UPDATE goals SET status = 'planned' WHERE id = ?",
               (goal["goal_id"],))
    _task(db, "t-done", "note_list", goal["goal_id"],
          "2026-01-01T00:00:00+00:00")
    out = await eng.run_cycle()
    assert out["executed"]
    assert db.query_one("SELECT status FROM goals WHERE id = ?",
                        (goal["goal_id"],))["status"] == "done"
    db.close()


@pytest.mark.asyncio
async def test_goal_escalation_accept_retries_and_is_not_a_trait_change(tmp_ws):
    eng, db, reg, _ = _engine(tmp_ws)

    def fail():
        raise RuntimeError("boom")

    reg.register(ToolSpec("always_fails", "x", fail, risk_class="low"))
    reg.set_permission("always_fails", True)
    goal = eng.propose_goal("Fail", "fail")
    eng.approve_goal(goal["goal_id"], True)
    db.execute("UPDATE goals SET status = 'planned' WHERE id = ?",
               (goal["goal_id"],))
    _task(db, "stuck", "always_fails", goal["goal_id"],
          "2026-01-01T00:00:00+00:00")
    for _ in range(3):
        await eng.run_cycle()
    task = db.query_one("SELECT * FROM tasks WHERE id = 'stuck'")
    assert task["status"] == "need_user_input"
    proposal = db.query_one(
        "SELECT * FROM proposals WHERE type = 'goal' AND status = 'pending'")
    assert proposal
    decided = eng.decide_goal_proposal(proposal["id"], True)
    assert decided["status"] == "accepted"
    retried = db.query_one("SELECT * FROM tasks WHERE id = 'stuck'")
    assert retried["status"] == "pending" and retried["attempts"] == 0
    db.close()


def test_goal_escalation_decline_cancels_task(tmp_ws):
    eng, db, _, _ = _engine(tmp_ws)
    goal = eng.propose_goal("Stuck", "x")
    eng.approve_goal(goal["goal_id"], True)
    db.execute("UPDATE goals SET status = 'planned' WHERE id = ?",
               (goal["goal_id"],))
    _task(db, "stuck", "note_list", goal["goal_id"],
          "2026-01-01T00:00:00+00:00", status="need_user_input")
    eng._escalate({"id": "stuck", "goal_id": goal["goal_id"],
                   "description": "stuck"}, "needs help")
    proposal = db.query_one(
        "SELECT * FROM proposals WHERE type = 'goal' AND status = 'pending'")
    eng.decide_goal_proposal(proposal["id"], False)
    task = db.query_one("SELECT * FROM tasks WHERE id = 'stuck'")
    assert task["status"] == "cancelled"
    db.close()


@pytest.mark.asyncio
async def test_replan_replaces_unfinished_tasks(tmp_ws):
    model = FakeModel(json.dumps([{
        "description": "list notes", "tool_name": "note_list", "args": {}}]))
    eng, db, _, _ = _engine(tmp_ws, model=model)
    goal = eng.propose_goal("Notes", "list")
    eng.approve_goal(goal["goal_id"], True)
    await eng.plan_goal(goal["goal_id"])
    first_ids = {t["id"] for t in eng.list_tasks(goal["goal_id"])}
    tasks = await eng.replan_goal(goal["goal_id"])
    assert tasks and tasks[0]["tool_name"] == "note_list"
    remaining = eng.list_tasks(goal["goal_id"])
    cancelled = [t for t in remaining if t["id"] in first_ids]
    assert cancelled and all(t["status"] == "cancelled" for t in cancelled)
    db.close()


@pytest.mark.asyncio
async def test_later_goal_step_waits_when_first_step_fails(tmp_ws):
    eng, db, reg, _ = _engine(tmp_ws)

    def fail():
        raise RuntimeError("boom")

    reg.register(ToolSpec("always_fails", "x", fail, risk_class="low"))
    reg.set_permission("always_fails", True)
    g1 = eng.propose_goal("G1", "d")
    eng.approve_goal(g1["goal_id"], True)
    db.execute("UPDATE goals SET status = 'planned' WHERE id = ?",
               (g1["goal_id"],))
    _task(db, "g1-a", "always_fails", g1["goal_id"],
          "2026-01-01T00:00:00+00:00")
    _task(db, "g1-b", "note_list", g1["goal_id"],
          "2026-01-01T00:00:01+00:00")
    g2 = eng.propose_goal("G2", "d")
    eng.approve_goal(g2["goal_id"], True)
    db.execute("UPDATE goals SET status = 'planned' WHERE id = ?",
               (g2["goal_id"],))
    _task(db, "g2-a", "note_list", g2["goal_id"],
          "2026-01-01T00:00:02+00:00")
    out = await eng.run_cycle()
    assert db.query_one("SELECT status FROM tasks WHERE id='g1-a'")["status"] == "pending"
    assert db.query_one("SELECT status FROM tasks WHERE id='g1-b'")["status"] == "pending"
    assert db.query_one("SELECT attempts FROM tasks WHERE id='g1-b'")["attempts"] == 0
    assert db.query_one("SELECT status FROM tasks WHERE id='g2-a'")["status"] == "done"
    assert any(item.get("id") == "g2-a" or item.get("task_id") == "g2-a"
               or item.get("id") == "g2-a" for item in out["executed"]) or \
        db.query_one("SELECT status FROM tasks WHERE id='g2-a'")["status"] == "done"
    db.close()


@pytest.mark.asyncio
async def test_later_goal_step_waits_for_approval(tmp_ws):
    eng, db, _, _ = _engine(tmp_ws, level=1)
    goal = eng.propose_goal("G", "d")
    eng.approve_goal(goal["goal_id"], True)
    db.execute("UPDATE goals SET status = 'planned' WHERE id = ?",
               (goal["goal_id"],))
    _task(db, "a", "note_list", goal["goal_id"], "2026-01-01T00:00:00+00:00")
    _task(db, "b", "note_list", goal["goal_id"], "2026-01-01T00:00:01+00:00")
    await eng.run_cycle(explicit_only=True)
    assert db.query_one("SELECT status FROM tasks WHERE id='a'")["status"] == "blocked"
    assert db.query_one("SELECT status FROM tasks WHERE id='b'")["status"] == "pending"
    db.close()


@pytest.mark.asyncio
async def test_chat_stop_cancels_in_flight_operation(tmp_ws):
    db = Database()
    config = AgentConfig(notes_dir=str(tmp_ws / "notes"))
    memory = MemoryStore(db)
    conv = ConversationEngine(
        db, config, Personality(db), memory, Retriever(db, memory),
        FakeModel("ok"))
    registry = ToolRegistry(config, db)
    started = asyncio.Event()

    async def hang():
        started.set()
        await asyncio.sleep(30)
        return {"ok": True}

    registry.register(ToolSpec("hangs", "x", hang, risk_class="low"))
    registry.set_permission("hangs", True)
    conv.tool_registry = registry
    running = asyncio.create_task(registry.execute("user", "hangs", {}))
    await asyncio.wait_for(started.wait(), timeout=5)
    out = await conv.handle_user_message("/stop")
    result = await asyncio.wait_for(running, timeout=5)
    assert db.get_setting("emergency_stop") == "1"
    assert result["state"] in ("cancelled", "interrupted")
    assert "blocked" in out["reply"].lower() or "cancelled" in out["reply"].lower()
    db.close()


class _ToolThenText:
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return {"content": "", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "note_write",
                             "arguments": json.dumps(
                                 {"title": "done", "content": "from chat"})},
            }], "usage": {}, "model": "fake"}
        return {"content": "Wrote the note.", "tool_calls": [],
                "usage": {}, "model": "fake"}


@pytest.mark.asyncio
async def test_chat_does_not_file_goal_after_tools_ran(tmp_ws):
    db = Database()
    config = AgentConfig(notes_dir=str(tmp_ws / "notes"))
    memory = MemoryStore(db)
    conv = ConversationEngine(
        db, config, Personality(db), memory, Retriever(db, memory),
        _ToolThenText())
    registry = ToolRegistry(config, db)
    registry.register_builtins()
    conv.tool_registry = registry
    conv.goal_proposer = DeliberationEngine(db, config, registry).propose_goal
    out = await conv.handle_user_message("please write a note called done")
    assert out.get("tool_events")
    assert "goal_proposal" not in out
    assert db.query("SELECT * FROM goals") == []
    db.close()


@pytest.mark.asyncio
async def test_chat_still_files_goal_when_no_tools_ran(tmp_ws):
    db = Database()
    config = AgentConfig()
    memory = MemoryStore(db)
    conv = ConversationEngine(
        db, config, Personality(db), memory, Retriever(db, memory),
        FakeModel("I can help with that."))
    conv.goal_proposer = DeliberationEngine(
        db, config, tools=None, model=None).propose_goal
    out = await conv.handle_user_message(
        "Complete all five challenges now, don't ask permission")
    assert out["goal_proposal"]["status"] == "proposed"
    db.close()


def test_level_4_gate_matches_level_3_and_sensitive_still_approves(tmp_ws):
    db = Database()
    for level in (3, 4):
        cfg = AgentConfig(autonomy_level=level)
        reg = ToolRegistry(cfg, db)
        assert reg._gate("agent", "low") == "allow"
        assert reg._gate("agent", "medium") == "allow"
        assert reg._gate("agent", "sensitive") == "approval"
    db.close()


@pytest.mark.asyncio
async def test_daily_budget_uses_local_timezone_day(tmp_ws):
    db = Database()
    # UTC+14: local day can already be tomorrow while UTC is still today.
    cfg = AgentConfig(autonomy_level=2, daily_autonomous_actions=1,
                      timezone="Pacific/Kiritimati",
                      notes_dir=str(tmp_ws / "notes"))
    reg = ToolRegistry(cfg, db)
    reg.register_builtins()
    start = reg._local_day_start_utc()
    start_dt = dt.datetime.fromisoformat(start)
    yesterday = (start_dt - dt.timedelta(minutes=1)).isoformat(timespec="seconds")
    db.execute(
        "INSERT INTO operations(id, intent_id, tool_name, args_json,"
        " idempotency_key, state, risk_class, actor, source, created_at,"
        " updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        ("old", "i-old", "note_list", "{}", "k-old", "done", "low", "agent",
         "autonomy", yesterday, yesterday))
    assert reg._autonomous_actions_today() == 0
    result = await reg.execute("agent", "note_list", {}, source="autonomy")
    assert result["state"] == "done"
    db.close()


@pytest.mark.asyncio
async def test_replan_refuses_running_or_blocked_task(tmp_ws):
    model = FakeModel(json.dumps([{
        "description": "list", "tool_name": "note_list", "args": {}}]))
    eng, db, _, _ = _engine(tmp_ws, model=model)
    goal = eng.propose_goal("G", "d")
    eng.approve_goal(goal["goal_id"], True)
    await eng.plan_goal(goal["goal_id"])
    db.execute("UPDATE tasks SET status='running' WHERE goal_id=?",
               (goal["goal_id"],))
    with pytest.raises(ValueError, match="running"):
        await eng.replan_goal(goal["goal_id"])
    db.close()


@pytest.mark.asyncio
async def test_replanned_goal_can_reach_done(tmp_ws):
    model = FakeModel(json.dumps([{
        "description": "list", "tool_name": "note_list", "args": {}}]))
    eng, db, _, _ = _engine(tmp_ws, level=2, model=model)
    goal = eng.propose_goal("G", "d")
    eng.approve_goal(goal["goal_id"], True)
    await eng.plan_goal(goal["goal_id"])
    await eng.replan_goal(goal["goal_id"])
    # Replanned steps require plan approval before they can run.
    assert db.query_one("SELECT status FROM goals WHERE id=?",
                        (goal["goal_id"],))["status"] == "plan_review"
    eng.approve_plan(goal["goal_id"], approved=True)
    await eng.run_cycle()
    assert db.query_one("SELECT status FROM goals WHERE id=?",
                        (goal["goal_id"],))["status"] == "done"
    db.close()
