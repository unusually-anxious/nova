from __future__ import annotations

import datetime as _dt
import json

import pytest

from nova.config import AgentConfig
from nova.core.autonomy import DeliberationEngine, in_quiet_hours
from nova.core.tools import ToolRegistry, ToolSpec
from nova.db import Database


class FakeModel:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        return {"content": self.reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


@pytest.fixture()
def engine(tmp_ws):
    db = Database()
    config = AgentConfig(autonomy_level=2)
    reg = ToolRegistry(config, db)
    reg.register_builtins()
    eng = DeliberationEngine(db, config, reg, model=None)
    yield eng, db, reg
    db.close()


class TestQuietHours:
    def test_in_range(self):
        cfg = AgentConfig(quiet_hours=[22, 7])
        assert in_quiet_hours(cfg, _dt.datetime(2026, 2, 11, 23, 0))
        assert in_quiet_hours(cfg, _dt.datetime(2026, 2, 11, 3, 0))

    def test_outside_range(self):
        cfg = AgentConfig(quiet_hours=[22, 7])
        assert not in_quiet_hours(cfg, _dt.datetime(2026, 2, 11, 12, 0))

    def test_wrap_around_boundaries(self):
        cfg = AgentConfig(quiet_hours=[22, 7])
        assert not in_quiet_hours(cfg, _dt.datetime(2026, 2, 11, 7, 0))
        assert in_quiet_hours(cfg, _dt.datetime(2026, 2, 11, 22, 0))

    def test_disabled(self):
        assert not in_quiet_hours(AgentConfig(), _dt.datetime(2026, 2, 11, 23, 0))


class TestGoalLifecycle:
    def test_propose_then_approve(self, engine):
        eng, db, _ = engine
        g = eng.propose_goal("Organize tea recipes", "Collect and sort recipes")
        assert g["status"] == "proposed"
        out = eng.approve_goal(g["goal_id"], approved=True)
        assert out["status"] == "active"
        assert eng.list_goals(status="active")[0]["title"] == "Organize tea recipes"

    def test_reject_abandons(self, engine):
        eng, _, _ = engine
        g = eng.propose_goal("Bad idea")
        out = eng.approve_goal(g["goal_id"], approved=False)
        assert out["status"] == "abandoned"

    def test_approve_requires_proposed(self, engine):
        eng, _, _ = engine
        g = eng.propose_goal("X")
        eng.approve_goal(g["goal_id"], True)
        with pytest.raises(ValueError):
            eng.approve_goal(g["goal_id"], True)

    def test_proposal_logged(self, engine):
        eng, db, _ = engine
        eng.propose_goal("Learn chess openings")
        rows = db.query("SELECT * FROM decision_log WHERE action = 'goal_proposed'")
        assert rows


@pytest.mark.asyncio
class TestPlanning:
    async def test_model_generates_steps(self, engine):
        eng, db, _ = engine
        g = eng.propose_goal("Plan tea tasting", "Sample four teas")
        eng.approve_goal(g["goal_id"], True)
        eng.model = FakeModel('["buy jasmine tea", "brew at 80C", "write tasting notes"]')
        steps = await eng.plan_goal(g["goal_id"])
        assert len(steps) == 3
        goal = eng.list_goals(status="planned")[0]
        assert goal["title"] == "Plan tea tasting"
        tasks = db.query("SELECT * FROM tasks")
        assert len(tasks) == 3

    async def test_bad_json_falls_back_to_one_task(self, engine):
        eng, db, _ = engine
        g = eng.propose_goal("Tidy notes", "Sort the notes folder")
        eng.approve_goal(g["goal_id"], True)
        eng.model = FakeModel("I cannot answer in JSON right now.")
        steps = await eng.plan_goal(g["goal_id"])
        assert len(steps) == 1

    async def test_plan_requires_active_goal(self, engine):
        eng, _, _ = engine
        with pytest.raises(ValueError):
            await eng.plan_goal("missing")


class TestPrioritization:
    def test_explicit_queue_before_scored(self, engine):
        eng, db, _ = engine
        g1 = eng.propose_goal("Low priority", "desc")
        eng.approve_goal(g1["goal_id"], True)
        db.execute("UPDATE goals SET priority = 0.1 WHERE id = ?", (g1["goal_id"],))
        g2 = eng.propose_goal("High priority", "desc")
        eng.approve_goal(g2["goal_id"], True)
        db.execute("UPDATE goals SET priority = 1.0 WHERE id = ?", (g2["goal_id"],))
        db.execute(
            "INSERT INTO tasks(id, goal_id, description, status, created_at, updated_at) "
            "VALUES('t-explicit', ?, 'explicit task', 'pending', '2026-01-01', '2026-01-01')",
            (g1["goal_id"],),
        )
        db.execute(
            "INSERT INTO tasks(id, goal_id, description, status, created_at, updated_at) "
            "VALUES('t-scored', NULL, 'note_list', 'pending', '2026-01-02', '2026-01-02')"
        )
        plan = eng.deliberate()
        assert plan["queued"][0]["task"]["id"] == "t-explicit"
        assert plan["queued"][0]["stage"] == "explicit"
        assert plan["queued"][1]["task"]["id"] == "t-scored"
        assert plan["queued"][1]["stage"] == "scored"

    def test_scored_items_have_unit_scores(self, engine):
        eng, db, _ = engine
        db.execute(
            "INSERT INTO tasks(id, goal_id, description, status, created_at, updated_at) "
            "VALUES('t1', NULL, 'note_list', 'pending', '2026-01-01', '2026-01-01')"
        )
        plan = eng.deliberate()
        scored = [q for q in plan["queued"] if q["stage"] == "scored"]
        assert scored and 0.0 <= scored[0]["task"]["score"] <= 1.0

    def test_level0_does_nothing(self, tmp_ws):
        db = Database()
        eng = DeliberationEngine(db, AgentConfig(autonomy_level=0), None)
        plan = eng.deliberate()
        assert plan["queued"] == []
        db.close()

    def test_quiet_hours_blocks(self, tmp_ws):
        db = Database()
        cfg = AgentConfig(autonomy_level=3, quiet_hours=(0, 23))
        eng = DeliberationEngine(db, cfg, None)
        plan = eng.deliberate(moment=_dt.datetime(2026, 1, 1, 12, tzinfo=_dt.timezone.utc))
        assert plan["queued"] == []
        assert "quiet hours" in plan["skipped"][0]
        db.close()


@pytest.mark.asyncio
class TestRunCycle:
    async def test_executes_low_risk_task_at_level2(self, engine):
        eng, db, reg = engine
        g = eng.propose_goal("Take a note", "desc")
        eng.approve_goal(g["goal_id"], True)
        eng.model = FakeModel(json.dumps([{
            "description": "write a test note", "tool_name": "note_write",
            "args": {"title": "test task", "content": "hello"}}]))
        await eng.plan_goal(g["goal_id"])  # structured; no DB rewrite (C1)
        out = await eng.run_cycle()
        assert len(out["executed"]) == 1
        task = db.query_one("SELECT * FROM tasks")
        assert task["status"] == "done"
        assert json.loads(task["result"])["path"].endswith(".md")

    async def test_three_failures_escalate_to_user(self, engine):
        eng, db, reg = engine
        reg.register(ToolSpec("always_fails", "test", self._fail, risk_class="low"))
        g = eng.propose_goal("Failing goal", "desc")
        eng.approve_goal(g["goal_id"], True)
        eng.model = FakeModel(json.dumps([{
            "description": "run failing tool", "tool_name": "always_fails",
            "args": {}}]))
        await eng.plan_goal(g["goal_id"])
        for _ in range(3):
            await eng.run_cycle()
        task = db.query_one("SELECT * FROM tasks")
        assert task["status"] == "need_user_input"
        escalations = db.query(
            "SELECT * FROM proposals WHERE type = 'goal' AND content LIKE '%user input%'"
        )
        assert escalations

    @staticmethod
    def _fail():
        raise RuntimeError("deliberate test failure")

    async def test_blocked_below_level2(self, tmp_ws):
        db = Database()
        cfg = AgentConfig(autonomy_level=1)
        reg = ToolRegistry(cfg, db)
        reg.register_builtins()
        eng = DeliberationEngine(db, cfg, reg)
        g = eng.propose_goal("G", "d")
        eng.approve_goal(g["goal_id"], True)
        db.execute(
            "INSERT INTO tasks(id, goal_id, description, tool_name, tool_args_json,"
            " status, created_at, updated_at) "
            "VALUES('t1', ?, 'list notes', 'note_list', '{}', 'pending',"
            " '2026-01-01', '2026-01-01')",
            (g["goal_id"],),
        )
        out = await eng.run_cycle()
        assert out["executed"] == []
        task = db.query_one("SELECT * FROM tasks WHERE id='t1'")
        # Level 1: explicit task queues for approval instead of burning attempts.
        assert task["status"] == "blocked"
        assert task["attempts"] == 0
        db.close()


class TestStaleGoals:
    def test_stale_goal_flagged(self, engine):
        eng, db, _ = engine
        g = eng.propose_goal("Old goal", "d")
        eng.approve_goal(g["goal_id"], True)
        old = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=10))\
            .isoformat(timespec="seconds")
        db.execute("UPDATE goals SET updated_at = ? WHERE id = ?", (old, g["goal_id"]))
        stale = eng.review_stale_goals()
        assert len(stale) == 1
        proposals = db.query("SELECT * FROM proposals WHERE type='goal'")
        assert proposals and "no progress" in proposals[-1]["content"]
