"""Regression tests: event-bus sync handlers, empty replies, conversation
continuity/persistence, planner structured routing."""
from __future__ import annotations

import functools

import pytest

from nova.config import AgentConfig
from nova.core.autonomy import DeliberationEngine
from nova.core.conversation import ConversationEngine
from nova.core.event_bus import EventBus
from nova.core.memory import MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.db import Database


# -- event bus ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_sync_handler_returning_none_dashboard_pattern():
    """Exact dashboard SSE pattern: sync on_event returning None."""
    bus = EventBus()
    seen = []

    def on_event(payload):
        seen.append(payload)  # returns None

    bus.subscribe("conversation.turn", on_event)
    await bus.publish("conversation.turn", {"conversation_id": "c1"})
    assert seen == [{"conversation_id": "c1"}]


@pytest.mark.asyncio
async def test_mixed_sync_async_and_callable_handlers():
    bus = EventBus()
    seen = []

    def sync_none(p):
        seen.append("sync")

    async def async_none(p):
        seen.append("async")

    class AsyncCallable:
        async def __call__(self, p):
            seen.append("async_callable")

    class SyncCallable:
        def __call__(self, p):
            seen.append("sync_callable")

    def sync_returns_coro(p):
        async def inner():
            seen.append("sync_returns_coro")
        return inner()

    for h in (sync_none, async_none, AsyncCallable(), SyncCallable(),
              sync_returns_coro, functools.partial(async_none),
              lambda p: None):
        bus.subscribe("t", h)
    await bus.publish("t", {"x": 1})
    assert sorted(seen) == sorted(
        ["sync", "async", "async", "async_callable", "sync_callable",
         "sync_returns_coro"])


@pytest.mark.asyncio
async def test_handler_exceptions_isolated_sync_and_async():
    bus = EventBus()
    seen = []

    def broken_sync(p):
        raise RuntimeError("sync boom")

    async def broken_async(p):
        raise RuntimeError("async boom")

    bus.subscribe("t", broken_sync)
    bus.subscribe("t", broken_async)
    bus.subscribe("t", lambda p: seen.append(p))
    await bus.publish("t", {"ok": True})  # must not raise
    assert seen == [{"ok": True}]


# -- conversation continuity / persistence ------------------------------------

class StubModel:
    def __init__(self, replies="stub reply"):
        self.replies = [replies] if isinstance(replies, str) else replies
        self.prompts = []
        self.kwargs = []
        self._i = 0

    async def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        self.kwargs.append(kwargs)
        reply = self.replies[min(self._i, len(self.replies) - 1)]
        self._i += 1
        return {"content": reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "stub"}


def _engine(db, model, config=None):
    config = config or AgentConfig()
    memory = MemoryStore(db)
    return ConversationEngine(db, config, Personality(db), memory,
                              Retriever(db, memory), model)


@pytest.mark.asyncio
async def test_multi_turn_continuity_and_restart_persistence(tmp_ws):
    db_path = str(tmp_ws / "data" / "nova.db")
    db = Database(db_path)
    model = StubModel(["challenge one noted", "all five noted"])
    conv = _engine(db, model)
    out = await conv.handle_user_message("Challenge 1: sandboxing")
    cid = out["conversation_id"]
    out2 = await conv.handle_user_message(
        "Challenges 2-5: egress, pricing, routing, transport",
        conversation_id=cid)
    assert out2["conversation_id"] == cid
    # Second prompt contains the first turn, chronologically ordered.
    contents = [m["content"] for m in model.prompts[1]]
    assert contents.index("Challenge 1: sandboxing") < contents.index(
        "Challenges 2-5: egress, pricing, routing, transport")
    db.close()

    # Restart: fresh Database + engine on same file sees full history.
    db2 = Database(db_path)
    model2 = StubModel("yes, five challenges")
    conv2 = _engine(db2, model2)
    msgs = conv2.get_messages(cid)
    assert [m["role"] for m in msgs] == [
        "user", "assistant", "user", "assistant"]
    out3 = await conv2.handle_user_message(
        "How many challenges did I list?", conversation_id=cid)
    assert out3["reply"] == "yes, five challenges"
    prompt_text = "\n".join(m["content"] for m in model2.prompts[0])
    assert "Challenge 1: sandboxing" in prompt_text
    assert "Challenges 2-5" in prompt_text
    db2.close()


@pytest.mark.asyncio
async def test_session_isolation(tmp_ws):
    db = Database(str(tmp_ws / "data" / "nova.db"))
    model = StubModel()
    conv = _engine(db, model)
    a = await conv.handle_user_message("secret A")
    await conv.handle_user_message("hello B")  # new conversation
    prompt_b = "\n".join(m["content"] for m in model.prompts[1])
    assert "secret A" not in prompt_b
    assert conv.get_messages(a["conversation_id"])
    db.close()


@pytest.mark.asyncio
async def test_empty_model_reply_never_persisted_as_empty(tmp_ws):
    db = Database(str(tmp_ws / "data" / "nova.db"))
    conv = _engine(db, StubModel(""))
    out = await conv.handle_user_message("hello?")
    assert out["reply"].strip()
    assert out.get("no_model") is True
    rows = db.query("SELECT content FROM messages WHERE role='assistant'")
    assert rows and all(r["content"].strip() for r in rows)
    db.close()


@pytest.mark.asyncio
async def test_truncated_context_includes_summary_or_notice(tmp_ws):
    db = Database(str(tmp_ws / "data" / "nova.db"))
    config = AgentConfig(context_messages=4)
    model = StubModel()
    conv = _engine(db, model, config)
    out = await conv.handle_user_message("first message about challenges")
    cid = out["conversation_id"]
    for i in range(4):
        await conv.handle_user_message(f"filler {i}", conversation_id=cid)
    system = model.prompts[-1][0]["content"]
    assert "outside your current context window" in system
    db.execute("UPDATE conversations SET summary = ? WHERE id = ?",
               ("User listed five challenges.", cid))
    await conv.handle_user_message("recall?", conversation_id=cid)
    system = model.prompts[-1][0]["content"]
    assert "five challenges" in system
    db.close()


# -- planner structured routing ------------------------------------------------

class _Tools:
    def list_tools(self):
        return [{"name": "note_write", "description": "write a note",
                 "allowed": True,
                 "input_schema": {"type": "object"}}]


@pytest.mark.asyncio
async def test_planner_routes_structured_and_parses_fenced_json(tmp_ws):
    db = Database(str(tmp_ws / "data" / "nova.db"))
    config = AgentConfig()
    model = StubModel(
        'Here is the plan:\n```json\n[{"description": "write note",'
        ' "tool_name": "note_write", "args": {"title": "t",'
        ' "content": "c"}}]\n```')
    engine = DeliberationEngine(db, config, _Tools(), model)
    goal = engine.propose_goal("do the thing")
    engine.approve_goal(goal["goal_id"], True)
    tasks = await engine.plan_goal(goal["goal_id"])
    assert tasks and tasks[0]["tool_name"] == "note_write"
    # Structured call routed to fallback model with a larger budget.
    assert model.kwargs[0].get("model") == config.structured_model
    assert model.kwargs[0].get("max_tokens", 0) >= 2000
    db.close()


def test_version_single_source_of_truth():
    """Health/dashboard version must match package version (was stale 1.1.1)."""
    import nova
    from nova.dashboard import APP_VERSION
    assert APP_VERSION == nova.__version__ == "1.3.0"
