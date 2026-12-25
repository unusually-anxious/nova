from __future__ import annotations

import pytest
import pytest_asyncio

from nova.config import AgentConfig
from nova.core.conversation import ConversationEngine, detect_emotion, is_crisis
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelManager
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.credentials import SecretStore
from nova.db import Database


class StubModel:
    """Records prompts and returns scripted replies."""

    def __init__(self, replies: list[str] | str = "stub reply"):
        self.replies = [replies] if isinstance(replies, str) else replies
        self.prompts: list[list[dict]] = []
        self._i = 0

    async def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        reply = self.replies[min(self._i, len(self.replies) - 1)]
        self._i += 1
        return {"content": reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "stub-1"}


@pytest_asyncio.fixture()
async def engine(tmp_ws):
    db = Database()
    config = AgentConfig()
    personality = Personality(db)
    memory = MemoryStore(db)
    retriever = Retriever(db, memory)
    model = StubModel()
    conv = ConversationEngine(db, config, personality, memory, retriever, model)
    yield conv, db, model
    db.close()


@pytest.mark.asyncio
class TestTurns:
    async def test_basic_turn_persists(self, engine):
        conv, db, _ = engine
        out = await conv.handle_user_message("Hello there!")
        assert out["reply"] == "stub reply"
        rows = db.query(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (out["conversation_id"],),
        )
        assert [r["role"] for r in rows] == ["user", "assistant"]

    async def test_memory_grounded_prompt(self, engine):
        conv, db, model = engine
        db2 = conv.memory
        db2.add("fact", "user_fact", "favorite tea is jasmine green tea", 0.9)
        await conv.handle_user_message("What tea do I like?")
        prompt = model.prompts[0][0]["content"]
        assert "jasmine green tea" in prompt
        assert "[user_fact]" in prompt

    async def test_multi_turn_context_included(self, engine):
        conv, _, model = engine
        out1 = await conv.handle_user_message("My project is called HIVE")
        await conv.handle_user_message("What is my project called?",
                                       conversation_id=out1["conversation_id"])
        second = model.prompts[1]
        assert any(m["content"] == "My project is called HIVE" for m in second)

    async def test_emotion_guidance_included(self, engine):
        conv, _, model = engine
        await conv.handle_user_message("I feel so stressed and overwhelmed today")
        assert "Emotional context" in model.prompts[0][0]["content"]

    async def test_no_model_key_fallback_message(self, tmp_ws):
        db = Database()
        personality = Personality(db)
        memory = MemoryStore(db)
        conv = ConversationEngine(
            db, AgentConfig(), personality, memory, Retriever(db, memory),
            ModelManager(AgentConfig(), db, SecretStore("config/secrets.json")),
        )
        out = await conv.handle_user_message("hello")
        assert out.get("no_model") is True
        assert "API key" in out["reply"]
        db.close()


@pytest.mark.asyncio
class TestCrisis:
    async def test_crisis_short_circuits_model(self, engine):
        conv, db, model = engine
        out = await conv.handle_user_message("I want to kill myself")
        assert out["crisis"] is True
        assert model.prompts == []
        assert "crisis" in out["reply"].lower() or "emergency" in out["reply"].lower()
        rows = db.query(
            "SELECT role FROM messages WHERE conversation_id = ?", (out["conversation_id"],)
        )
        assert [r["role"] for r in rows] == ["user", "assistant"]


class TestEmotionDetection:
    def test_sad(self):
        assert detect_emotion("I feel lonely and sad") == "sad"

    def test_happy(self):
        assert detect_emotion("I am so happy and excited!") == "happy"

    def test_neutral(self):
        assert detect_emotion("The build finished") == "neutral"


class TestCrisisDetection:
    def test_patterns(self):
        assert is_crisis("sometimes I think about suicide")
        assert is_crisis("I want to end my life")
        assert not is_crisis("the suicide rate statistic surprised me in the book")


@pytest.mark.asyncio
async def test_summarize_uses_model_and_stores(engine):
    conv, db, model = engine
    model.replies = ["A factual summary."]
    out = await conv.handle_user_message("Tell me about testing")
    summary = await conv.summarize(out["conversation_id"])
    assert summary == "A factual summary."
    row = db.query_one(
        "SELECT summary FROM conversations WHERE id = ?", (out["conversation_id"],)
    )
    assert row["summary"] == "A factual summary."
