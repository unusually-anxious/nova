"""Modern agent-chat features: streaming, sessions, context controls."""
from __future__ import annotations

import pytest
import pytest_asyncio

from nova.config import AgentConfig
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.db import Database


class StubModel:
    def __init__(self, replies=("one", "two", "three", "four", "five")):
        self.replies = list(replies)
        self.prompts = []
        self._i = 0

    async def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        reply = self.replies[min(self._i, len(self.replies) - 1)]
        self._i += 1
        return {"content": reply, "tool_calls": [], "model": "stub"}

    async def stream_chat(self, messages, **kwargs):
        self.prompts.append(messages)
        for delta in ("Hel", "lo ", "world"):
            yield {"delta": delta}
        yield {"finish": "stop"}


@pytest_asyncio.fixture()
async def engine(tmp_ws):
    db = Database()
    memory = MemoryStore(db)
    model = StubModel()
    conv = ConversationEngine(db, AgentConfig(), Personality(db), memory,
                              Retriever(db, memory), model)
    yield conv, db, model
    db.close()


@pytest.mark.asyncio
class TestSessions:
    async def test_auto_title_rename_search_group(self, engine):
        conv, db, _ = engine
        out = await conv.handle_user_message("Plan my Kyoto trip please")
        rows = conv.list_conversations()
        assert rows[0]["title"].startswith("Plan my Kyoto")
        assert rows[0]["group"] == "Today"
        assert conv.list_conversations(query="Kyoto")
        assert not conv.list_conversations(query="zzz-no-match")
        conv.rename_conversation(out["conversation_id"], "Kyoto 2027")
        assert conv.list_conversations()[0]["title"] == "Kyoto 2027"

    async def test_fork_copies_upto(self, engine):
        conv, db, _ = engine
        out = await conv.handle_user_message("first")
        await conv.handle_user_message("second", out["conversation_id"])
        fork = conv.fork_conversation(out["conversation_id"])
        assert fork["turns"] == 4
        assert len(conv.get_messages(fork["id"])) == 4
        assert fork["title"].startswith("Fork of")

    async def test_regenerate_replaces_last_assistant(self, engine):
        conv, db, _ = engine
        out = await conv.handle_user_message("question")
        regen = await conv.regenerate_last(out["conversation_id"])
        msgs = conv.get_messages(out["conversation_id"])
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[1]["content"] == regen["reply"] == "two"

    async def test_incognito_not_persisted(self, engine):
        conv, db, model = engine
        out = await conv.handle_user_message(
            "secret topic", incognito=True,
            ephemeral_history=[{"role": "user", "content": "earlier"}])
        assert out["incognito"] is True and out["message_id"] is None
        assert db.query("SELECT COUNT(*) AS n FROM messages")[0]["n"] == 0
        assert db.query("SELECT COUNT(*) AS n FROM conversations")[0]["n"] == 0
        assert any(m["content"] == "earlier" for m in model.prompts[0])

    async def test_pin_feedback_context_export(self, engine):
        conv, db, model = engine
        out = await conv.handle_user_message(
            "remember codeword Falcon, mail me at a@b.example")
        cid = out["conversation_id"]
        msgs = conv.get_messages(cid)
        conv.set_pinned(msgs[0]["id"], True)
        conv.set_feedback(msgs[1]["id"], 1, "good")
        assert conv.get_messages(cid)[1]["feedback_rating"] == 1
        ctx = conv.context_status(cid)
        assert ctx["pinned"] == 1 and ctx["truncated"] is False
        await conv.handle_user_message("next", cid)
        assert "pinned_messages" in model.prompts[-1][0]["content"]
        md = conv.export_conversation(cid, "md", redact_pii=True)
        assert "[email]" in md["content"] and "a@b.example" not in md["content"]
        js = conv.export_conversation(cid, "json")
        assert js["filename"].endswith(".json")

    async def test_custom_instructions_in_prompt(self, engine):
        conv, db, model = engine
        conv.set_custom_instructions("Always answer in haiku.")
        await conv.handle_user_message("hi")
        assert "haiku" in model.prompts[0][0]["content"]

    async def test_streaming_deltas_and_persist(self, engine):
        conv, db, _ = engine
        events = [e async for e in conv.stream_user_message("hello")]
        deltas = [e["delta"] for e in events if e["type"] == "delta"]
        assert "".join(deltas) == "Hello world"
        done = [e for e in events if e["type"] == "done"][0]
        assert done["reply"] == "Hello world"
        assert len(conv.get_messages(done["conversation_id"])) == 2

    async def test_stream_incognito_not_saved(self, engine):
        conv, db, _ = engine
        events = [e async for e in conv.stream_user_message(
            "hi", incognito=True)]
        assert events[-1]["incognito"] is True
        assert db.query("SELECT COUNT(*) AS n FROM messages")[0]["n"] == 0


class TestFrontendMarkers:
    def test_chat_feature_ui_present(self):
        from pathlib import Path
        html = Path("nova/static/index.html").read_text(encoding="utf-8")
        for marker in ("conv-search", "incognito-toggle", "context-pill",
                       "suggested-prompts", "regen-btn", "fork-btn",
                       "export-md-btn", "custom-instructions",
                       "/api/chat/stream", "AI-generated",
                       "observability"):
            assert marker in html, marker
        for forbidden in ("innerHTML", "localStorage", "prompt("):
            assert forbidden not in html
