"""Grok review items 2/3/5/8: reactive goals, plan approval,
tool-result memory, autonomy traces."""
from __future__ import annotations

import json

import pytest

from nova.config import AgentConfig
from nova.core.autonomy import DeliberationEngine
from nova.core.tools import ToolRegistry, ToolSpec
from nova.db import Database


class ScriptedModel:
    """Replies in order; records prompts for assertions."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    async def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        reply = self.replies.pop(0) if self.replies else '{"action":"continue"}'
        return {"content": reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


@pytest.fixture()
def engine(tmp_ws):
    db = Database()
    config = AgentConfig(autonomy_level=3)
    reg = ToolRegistry(config, db)
    reg.register_builtins()
    calls = []

    async def echo(text: str = ""):
        calls.append({"text": text})
        return {"echoed": text}

    reg.register(ToolSpec("echo_tool", "echo", echo, risk_class="low"))
    reg.set_permission("echo_tool", True)
    eng = DeliberationEngine(db, config, reg, model=None)
    yield eng, db, reg, calls
    db.close()


def _goal(eng, title="Reactive goal"):
    g = eng.propose_goal(title, "do the thing")
    eng.approve_goal(g["goal_id"], True)
    return g["goal_id"]


@pytest.mark.asyncio
class TestPlanApproval:
    async def test_plan_review_blocks_execution_until_approved(self, engine):
        eng, db, _, calls = engine
        gid = _goal(eng)
        eng.model = ScriptedModel([json.dumps([
            {"description": "echo hi", "tool_name": "echo_tool",
             "args": {"text": "hi"}}])])
        tasks = await eng.plan_goal(gid, require_plan_approval=True)
        assert tasks[0]["status"] == "queued"
        assert eng.list_goals(status="plan_review")
        result = await eng.run_cycle()
        assert result["executed"] == [] and calls == []
        out = eng.approve_plan(gid, approved=True)
        assert out["status"] == "planned"
        assert out["tasks"][0]["status"] == "pending"
        result = await eng.run_cycle()
        assert len(result["executed"]) == 1 and calls == [{"text": "hi"}]

    async def test_reject_plan_cancels_and_returns_to_active(self, engine):
        eng, db, _, calls = engine
        gid = _goal(eng)
        eng.model = ScriptedModel([json.dumps([
            {"description": "echo hi", "tool_name": "echo_tool",
             "args": {"text": "hi"}}])])
        await eng.plan_goal(gid, require_plan_approval=True)
        out = eng.approve_plan(gid, approved=False)
        assert out["status"] == "active"
        assert out["tasks"][0]["status"] == "cancelled"
        result = await eng.run_cycle()
        # run_cycle auto-plans active goals, but only into plan_review
        assert calls == []
        assert eng.list_goals(status="plan_review")

    async def test_approve_plan_requires_plan_review(self, engine):
        eng, *_ = engine
        gid = _goal(eng)
        with pytest.raises(ValueError):
            eng.approve_plan(gid, approved=True)


@pytest.mark.asyncio
class TestReactiveGoals:
    async def test_model_replans_from_step_result(self, engine):
        eng, db, _, calls = engine
        gid = _goal(eng)
        eng.model = ScriptedModel([
            json.dumps([
                {"description": "first", "tool_name": "echo_tool",
                 "args": {"text": "one"}},
                {"description": "stale second", "tool_name": "echo_tool",
                 "args": {"text": "stale"}}]),
            json.dumps({"action": "replan", "steps": [
                {"description": "revised", "tool_name": "echo_tool",
                 "args": {"text": "two"}}]}),
            json.dumps({"action": "continue"}),
        ])
        await eng.plan_goal(gid, require_plan_approval=True)
        eng.approve_plan(gid, approved=True)
        result = await eng.run_cycle()
        texts = [c["text"] for c in calls]
        assert texts == ["one", "two"]  # stale step replaced, never ran
        assert len(result["executed"]) == 2
        # model saw the real step result when deciding
        react_prompt = json.dumps(eng.model.prompts[1])
        assert "one" in react_prompt and "done" in react_prompt
        kinds = [t["kind"] for t in eng.list_traces(gid)]
        assert "react" in kinds and "step_result" in kinds

    async def test_model_done_cancels_remaining(self, engine):
        eng, db, _, calls = engine
        gid = _goal(eng)
        eng.model = ScriptedModel([
            json.dumps([
                {"description": "first", "tool_name": "echo_tool",
                 "args": {"text": "one"}},
                {"description": "unneeded", "tool_name": "echo_tool",
                 "args": {"text": "skip"}}]),
            json.dumps({"action": "done"}),
        ])
        await eng.plan_goal(gid, require_plan_approval=True)
        eng.approve_plan(gid, approved=True)
        await eng.run_cycle()
        assert [c["text"] for c in calls] == ["one"]
        assert eng.list_goals(status="done")

    async def test_react_failure_falls_back_to_plan(self, engine):
        eng, db, _, calls = engine
        gid = _goal(eng)
        eng.model = ScriptedModel([
            json.dumps([
                {"description": "first", "tool_name": "echo_tool",
                 "args": {"text": "one"}},
                {"description": "second", "tool_name": "echo_tool",
                 "args": {"text": "two"}}]),
            "not json at all",
            '{"action":"continue"}',
        ])
        await eng.plan_goal(gid, require_plan_approval=True)
        eng.approve_plan(gid, approved=True)
        await eng.run_cycle()
        assert [c["text"] for c in calls] == ["one", "two"]

    async def test_replan_loop_is_bounded(self, engine):
        eng, db, _, calls = engine
        gid = _goal(eng)
        plan = json.dumps([{"description": "step", "tool_name": "echo_tool",
                            "args": {"text": "x"}}])
        replan = json.dumps({"action": "replan", "steps": [
            {"description": "again", "tool_name": "echo_tool",
             "args": {"text": "x"}}]})
        eng.model = ScriptedModel([plan] + [replan] * 50)
        await eng.plan_goal(gid, require_plan_approval=True)
        eng.approve_plan(gid, approved=True)
        await eng.run_cycle()
        assert len(calls) <= 5  # pass cap, not 50


@pytest.mark.asyncio
class TestTraces:
    async def test_trace_records_prompt_raw_plan_and_scrubs_secrets(
            self, engine):
        eng, db, _, _ = engine
        gid = _goal(eng)
        eng.model = ScriptedModel([json.dumps([
            {"description": "use key", "tool_name": "echo_tool",
             "args": {"text": "api_key=sk-secretvalue123"}}])])
        await eng.plan_goal(gid, require_plan_approval=True)
        traces = eng.list_traces(gid)
        kinds = [t["kind"] for t in traces]
        assert "planner_prompt" in kinds
        assert "raw_plan" in kinds
        assert "plan" in kinds
        blob = json.dumps(traces)
        assert "sk-secretvalue123" not in blob


class TestToolResultMemory:
    @pytest.mark.asyncio
    async def test_later_turn_sees_earlier_tool_results(
            self, tmp_ws, monkeypatch):
        from nova.core.agent_core import AgentCore
        core = AgentCore(AgentConfig(), base_dir=tmp_ws)
        await core.startup()
        seen = {}

        class FakeModel:
            async def aclose(self):
                pass

            async def chat(self, messages, **kwargs):
                seen["messages"] = messages
                return {"content": "ok", "tool_calls": [], "finish": "stop",
                        "usage": {}, "model": "fake"}

        core.conversation.model = FakeModel()
        core.model = FakeModel()
        # seed a prior assistant turn with tool events in meta
        cid = core.conversation._ensure_conversation(None)
        core.conversation._add_message(cid, "user", "make the file",
                                       "neutral")
        meta = {"tool_events": [{
            "tool": "write_file", "ok": True,
            "result": "wrote expense.py api_key=sk-leakme123456"}]}
        core.conversation._add_message(cid, "assistant", "done",
                                       "neutral", meta=meta)
        await core.conversation.handle_user_message(
            "did it work?", conversation_id=cid)
        await core.shutdown()
        system = seen["messages"][0]["content"]
        assert "earlier_tool_results" in system
        assert "write_file" in system
        assert "sk-leakme123456" not in system
