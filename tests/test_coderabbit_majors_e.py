"""M13/M14 regressions: per-conversation serialization and
streamed-partial persistence (CodeRabbit-style review cluster E).
"""
from __future__ import annotations

import asyncio
import json

import pytest
import pytest_asyncio

from nova.config import AgentConfig
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelError
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.db import Database


def make_engine(db, model):
    memory = MemoryStore(db)
    return ConversationEngine(db, AgentConfig(), Personality(db), memory,
                              Retriever(db, memory), model)


@pytest_asyncio.fixture()
async def env(tmp_ws):
    db = Database()
    yield db
    db.close()


class BlockingModel:
    """First chat call blocks until released; records prompts."""

    def __init__(self, replies=("one", "two", "three", "four")):
        self.replies = list(replies)
        self.prompts = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block_first = True

    async def chat(self, messages, **kwargs):
        self.prompts.append([dict(m) for m in messages])
        if self.block_first:
            self.block_first = False
            self.entered.set()
            await self.release.wait()
        reply = self.replies[min(len(self.prompts) - 1,
                                 len(self.replies) - 1)]
        return {"content": reply, "tool_calls": [], "model": "stub"}

    async def stream_chat(self, messages, **kwargs):
        yield {"delta": "hi"}
        yield {"finish": "stop"}


async def _wait_until(predicate, timeout=2.0):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(poll(), timeout)


# -- M13: serialization ---------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_turns_same_conversation_serialize(env):
    model = BlockingModel()
    conv = make_engine(env, model)
    first = asyncio.create_task(conv.handle_user_message("first", "c1"))
    await asyncio.wait_for(model.entered.wait(), 2)
    second = asyncio.create_task(conv.handle_user_message("second", "c1"))
    await asyncio.sleep(0.05)
    # Second turn has not persisted its user message nor reached
    # the model while the first is in flight.
    assert [m["content"] for m in conv.get_messages("c1")] == ["first"]
    assert len(model.prompts) == 1
    assert "second" not in json.dumps(model.prompts[0])
    model.release.set()
    out1, out2 = await asyncio.gather(first, second)
    assert (out1["reply"], out2["reply"]) == ("one", "two")
    assert [(m["role"], m["content"]) for m in conv.get_messages("c1")] == [
        ("user", "first"), ("assistant", "one"),
        ("user", "second"), ("assistant", "two")]
    # Second prompt saw the completed first turn.
    assert "one" in json.dumps(model.prompts[1])


@pytest.mark.asyncio
async def test_different_conversations_run_concurrently(env):
    model = BlockingModel()
    conv = make_engine(env, model)
    first = asyncio.create_task(conv.handle_user_message("a", "c1"))
    await asyncio.wait_for(model.entered.wait(), 2)
    # A different conversation is not blocked by c1's lock.
    out = await asyncio.wait_for(
        conv.handle_user_message("b", "c2"), 2)
    assert out["reply"]
    model.release.set()
    await first


@pytest.mark.asyncio
async def test_delete_during_turn_refused_sync_waits_async(env):
    model = BlockingModel()
    conv = make_engine(env, model)
    turn = asyncio.create_task(conv.handle_user_message("hi", "c1"))
    await asyncio.wait_for(model.entered.wait(), 2)
    with pytest.raises(ValueError, match="busy"):
        conv.delete_conversation("c1")
    deleter = asyncio.create_task(conv.delete_conversation_async("c1"))
    await asyncio.sleep(0.05)
    assert not deleter.done()
    model.release.set()
    await turn
    assert (await deleter)["deleted"] is True
    assert conv.get_messages("c1") == []


@pytest.mark.asyncio
async def test_edit_and_regenerate_wait_for_inflight_turn(env):
    model = BlockingModel(replies=("one", "two", "edited", "regen"))
    model.block_first = False
    conv = make_engine(env, model)
    out = await conv.handle_user_message("original", "c1")
    user_id = conv.get_messages("c1")[0]["id"]
    # Block the next turn, then queue an edit behind it.
    model.block_first = True
    model.entered.clear()
    turn = asyncio.create_task(conv.handle_user_message("next", "c1"))
    await asyncio.wait_for(model.entered.wait(), 2)
    edit = asyncio.create_task(conv.edit_and_resend(user_id, "edited q"))
    await asyncio.sleep(0.05)
    # History untouched while the turn is in flight.
    assert [m["content"] for m in conv.get_messages("c1")] == [
        "original", "one", "next"]
    model.release.set()
    await turn
    await edit
    assert [(m["role"], m["content"]) for m in conv.get_messages("c1")] == [
        ("user", "edited q"), ("assistant", "edited")]
    # Regenerate likewise queues behind a turn instead of
    # truncating under it.
    model.block_first = True
    model.entered.clear()
    model.release.clear()
    turn2 = asyncio.create_task(conv.handle_user_message("more", "c1"))
    await asyncio.wait_for(model.entered.wait(), 2)
    regen = asyncio.create_task(conv.regenerate_last("c1"))
    await asyncio.sleep(0.05)
    assert not regen.done()
    model.release.set()
    await turn2
    await regen
    msgs = conv.get_messages("c1")
    assert msgs[-2]["content"] == "more"
    assert msgs[-1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_reentrant_same_conversation_turn_fails_fast(env):
    conv_holder = {}

    class ReentrantModel:
        async def chat(self, messages, **kwargs):
            # Tool/event-callback style re-entry: must raise, not hang.
            await conv_holder["conv"].handle_user_message("nested", "c1")
            return {"content": "unreachable", "tool_calls": []}

        async def stream_chat(self, messages, **kwargs):
            yield {"delta": "x"}

    conv = make_engine(env, ReentrantModel())
    conv_holder["conv"] = conv
    with pytest.raises(RuntimeError, match="re-entrant"):
        await asyncio.wait_for(conv.handle_user_message("hi", "c1"), 2)
    # Lock was released: a later turn proceeds (and fails the same
    # way rather than queueing forever).
    with pytest.raises(RuntimeError, match="re-entrant"):
        await asyncio.wait_for(conv.handle_user_message("hi2", "c1"), 2)


@pytest.mark.asyncio
async def test_stream_holds_lock_across_yields(env):
    class SlowStream:
        async def chat(self, messages, **kwargs):
            return {"content": "after", "tool_calls": [], "model": "s"}

        async def stream_chat(self, messages, **kwargs):
            yield {"delta": "Hel"}
            yield {"delta": "lo"}
            yield {"finish": "stop"}

    conv = make_engine(env, SlowStream())
    gen = conv.stream_user_message("hi", "c1")
    assert (await gen.__anext__())["type"] == "status"
    assert (await gen.__anext__())["delta"] == "Hel"
    # Paused mid-stream: another turn queues, delete refuses.
    turn = asyncio.create_task(conv.handle_user_message("second", "c1"))
    await asyncio.sleep(0.05)
    assert not turn.done()
    with pytest.raises(ValueError, match="busy"):
        conv.delete_conversation("c1")
    rest = [e async for e in gen]
    assert rest[-1]["type"] == "done"
    assert (await turn)["reply"] == "after"
    assert [m["content"] for m in conv.get_messages("c1")] == [
        "hi", "Hello", "second", "after"]


# -- M14: partial persistence ----------------------------------------------

class PartialThenBlockStream:
    def __init__(self):
        self.release = asyncio.Event()

    async def chat(self, messages, **kwargs):
        return {"content": "fallback", "tool_calls": [], "model": "s"}

    async def stream_chat(self, messages, **kwargs):
        yield {"delta": "partial text"}
        await self.release.wait()
        yield {"delta": " rest"}
        yield {"finish": "stop"}


@pytest.mark.asyncio
async def test_stream_disconnect_persists_partial(env):
    model = PartialThenBlockStream()
    conv = make_engine(env, model)
    gen = conv.stream_user_message("hi", "c1")
    assert (await gen.__anext__())["type"] == "status"
    assert (await gen.__anext__())["delta"] == "partial text"
    await gen.aclose()  # consumer disconnect
    msgs = conv.get_messages("c1")
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "hi"), ("assistant", "partial text")]
    assert msgs[1]["meta"]["partial"] is True
    assert msgs[1]["meta"]["partial_reason"] == "interrupted"
    # Lock released and partial visible to the next turn.
    out = await asyncio.wait_for(conv.handle_user_message("next", "c1"), 2)
    assert out["reply"] == "fallback"


@pytest.mark.asyncio
async def test_stream_task_cancel_persists_partial(env):
    model = PartialThenBlockStream()
    conv = make_engine(env, model)
    seen = []

    async def consume():
        async for event in conv.stream_user_message("hi", "c1"):
            seen.append(event)

    task = asyncio.create_task(consume())
    await _wait_until(lambda: any(e.get("delta") for e in seen))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    msgs = conv.get_messages("c1")
    assert msgs[-1]["content"] == "partial text"
    assert msgs[-1]["meta"]["partial"] is True


@pytest.mark.asyncio
async def test_stream_cancel_before_any_delta_persists_placeholder(env):
    class BlockStream:
        async def chat(self, messages, **kwargs):
            return {"content": "x", "tool_calls": []}

        async def stream_chat(self, messages, **kwargs):
            await asyncio.Event().wait()
            yield {"delta": "never"}

    conv = make_engine(env, BlockStream())
    task = asyncio.create_task(_collect(conv, "hi", "c1"))
    await _wait_until(lambda: bool(conv.get_messages("c1")))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    msgs = conv.get_messages("c1")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["meta"]["partial"] is True
    assert "interrupted" in msgs[1]["content"].lower()


async def _collect(conv, text, cid, **kw):
    return [e async for e in conv.stream_user_message(text, cid, **kw)]


@pytest.mark.asyncio
async def test_model_error_persists_partial_before_error_event(env):
    class FailStream:
        async def chat(self, messages, **kwargs):
            raise AssertionError("no fallback when partial exists")

        async def stream_chat(self, messages, **kwargs):
            yield {"delta": "Hel"}
            raise ModelError("provider down")

    conv = make_engine(env, FailStream())
    persisted_at_error = None
    async for event in conv.stream_user_message("hi", "c1"):
        if event["type"] == "error":
            # Already in history when the error is delivered.
            persisted_at_error = conv.get_messages("c1")
    assert persisted_at_error[-1]["content"] == "Hel"
    assert persisted_at_error[-1]["meta"]["partial"] is True
    assert persisted_at_error[-1]["meta"]["partial_reason"] == "model_error"


@pytest.mark.asyncio
async def test_incognito_stream_cancel_persists_nothing(env):
    model = PartialThenBlockStream()
    conv = make_engine(env, model)
    gen = conv.stream_user_message("secret", "c1", incognito=True)
    await gen.__anext__()
    await gen.__anext__()
    await gen.aclose()
    assert conv.get_messages("c1") == []


class StubRegistry:
    def __init__(self, block=False):
        self.block = block
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []

    def list_tools(self):
        return [{"name": "note_write", "description": "write note",
                 "allowed": True, "input_schema": {"type": "object"}}]

    async def execute(self, actor, name, args, **kwargs):
        self.calls.append((name, args))
        self.entered.set()
        if self.block:
            await self.release.wait()
        return {"result": {"saved": args.get("title")}}


class ToolThenFailModel:
    async def stream_chat(self, messages, **kwargs):
        yield {"delta": "Working"}
        yield {"finish": "tool_calls", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "note_write",
                         "arguments": json.dumps(
                             {"title": "t", "content": "x"})}}]}

    async def chat(self, messages, **kwargs):
        raise ModelError("provider down after tool")


@pytest.mark.asyncio
async def test_streamed_tool_error_records_tool_events(env):
    conv = make_engine(env, ToolThenFailModel())
    registry = StubRegistry()
    conv.tool_registry = registry
    events = await _collect(conv, "save a note", "c1")
    assert events[-1]["type"] == "error"
    assert registry.calls  # tool really ran
    msgs = conv.get_messages("c1")
    assert msgs[-1]["content"] == "Working"
    assert msgs[-1]["meta"]["partial"] is True
    tool_events = msgs[-1]["meta"]["tool_events"]
    assert tool_events[0]["tool"] == "note_write"
    assert tool_events[0]["ok"] is True


@pytest.mark.asyncio
async def test_cancel_during_streamed_tool_records_attempt(env):
    conv = make_engine(env, ToolThenFailModel())
    registry = StubRegistry(block=True)
    conv.tool_registry = registry
    task = asyncio.create_task(_collect(conv, "save a note", "c1"))
    await asyncio.wait_for(registry.entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    msgs = conv.get_messages("c1")
    assert msgs[-1]["meta"]["partial"] is True
    tool_events = msgs[-1]["meta"]["tool_events"]
    assert tool_events[0]["tool"] == "note_write"
    assert tool_events[0]["ok"] is False
    assert "outcome unknown" in tool_events[0]["error"]


@pytest.mark.asyncio
async def test_handle_cancel_records_partial_and_tool_events(env):
    class ToolThenBlockModel:
        def __init__(self):
            self.calls = 0

        async def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"content": "", "model": "s", "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "note_write",
                                 "arguments": json.dumps(
                                     {"title": "t", "content": "x"})}}]}
            await asyncio.Event().wait()

        async def stream_chat(self, messages, **kwargs):
            yield {"delta": "x"}

    conv = make_engine(env, ToolThenBlockModel())
    conv.tool_registry = StubRegistry()
    task = asyncio.create_task(conv.handle_user_message("save", "c1"))
    await _wait_until(lambda: conv.tool_registry.calls)
    await asyncio.sleep(0.05)  # reach blocking second model round
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    msgs = conv.get_messages("c1")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["meta"]["partial"] is True
    assert msgs[1]["meta"]["partial_reason"] == "cancelled"
    assert msgs[1]["meta"]["tool_events"][0]["ok"] is True
