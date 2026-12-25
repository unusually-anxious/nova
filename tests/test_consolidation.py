from __future__ import annotations

import json

import pytest
import pytest_asyncio

from nova.core.consolidation import Consolidator
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelManager
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.credentials import SecretStore
from nova.config import AgentConfig
from nova.db import Database


class FakeModel:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[list[dict]] = []

    async def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return {"content": self.reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


def _engine_with_conversation(db):
    conversation = ConversationEngine(
        db, AgentConfig(), Personality(db), MemoryStore(db),
        Retriever(db, MemoryStore(db)),
        ModelManager(AgentConfig(), db, SecretStore("config/secrets.json")),
    )
    return conversation


@pytest_asyncio.fixture()
async def seeded(tmp_ws):
    db = Database()
    conversation = _engine_with_conversation(db)
    out = await conversation.handle_user_message(
        "My sister is named Mara and she lives in Oslo. Please remember that."
    )
    yield db, conversation, out["conversation_id"]
    db.close()


class TestConsolidation:
    @pytest.mark.asyncio
    async def test_extracts_evidenced_memories(self, seeded):
        db, conversation, cid = seeded
        reply = json.dumps([
            {"kind": "fact", "origin": "user_fact",
             "content": "User's sister is named Mara and she lives in Oslo",
             "importance": 1.0, "evidence": "msg:0"},
        ])
        model = FakeModel(reply)
        conv = Consolidator(MemoryStore(db), model, conversation)
        stored = await conv.consolidate(cid)
        assert len(stored) == 1
        # v1.1.1 (B1): consolidation cannot mint user_fact (citation is
        # not entailment); the claim is downgraded and quarantined.
        assert stored[0]["origin"] == "agent_interpretation"
        assert stored[0]["confidence"] <= 0.5
        assert stored[0]["status"] != "active"
        assert stored[0]["importance"] == 1.0
        assert stored[0]["evidence"].startswith("msg:")  # real message id (v1.1)

    @pytest.mark.asyncio
    async def test_unevidenced_inference_rejected(self, seeded):
        db, conversation, cid = seeded
        reply = json.dumps([
            {"kind": "semantic", "origin": "agent_interpretation",
             "content": "user probably works in IT", "importance": 0.5,
             "evidence": ""},
        ])
        model = FakeModel(reply)
        conv = Consolidator(MemoryStore(db), model, conversation)
        stored = await conv.consolidate(cid)
        assert stored == []
        assert db.query("SELECT * FROM memories WHERE content LIKE '%works in IT%'") == []

    @pytest.mark.asyncio
    async def test_unparseable_output_stores_nothing(self, seeded):
        db, conversation, cid = seeded
        model = FakeModel("I would rather not answer that in JSON.")
        conv = Consolidator(MemoryStore(db), model, conversation)
        assert await conv.consolidate(cid) == []

    @pytest.mark.asyncio
    async def test_markdown_fenced_json_parsed(self, seeded):
        db, conversation, cid = seeded
        body = json.dumps([
            {"kind": "preference", "origin": "user_fact",
             "content": "prefers short answers", "importance": 0.8,
             "evidence": "msg:0"},
        ])
        model = FakeModel(f"```json\n{body}\n```")
        conv = Consolidator(MemoryStore(db), model, conversation)
        stored = await conv.consolidate(cid)
        assert len(stored) == 1
        assert stored[0]["kind"] == "preference"

    @pytest.mark.asyncio
    async def test_bad_importance_rejected(self, seeded):
        db, conversation, cid = seeded
        reply = json.dumps([
            {"kind": "fact", "origin": "user_fact", "content": "x",
             "importance": 9.9, "evidence": "msg:0"},
        ])
        conv = Consolidator(MemoryStore(db), FakeModel(reply), conversation)
        assert await conv.consolidate(cid) == []

    @pytest.mark.asyncio
    async def test_empty_conversation(self, tmp_ws):
        db = Database()
        conversation = _engine_with_conversation(db)
        conv = Consolidator(MemoryStore(db), FakeModel("[]"), conversation)
        assert await conv.consolidate("missing-cid") == []
        db.close()

    @pytest.mark.asyncio
    async def test_single_api_call_per_conversation(self, seeded):
        db, conversation, cid = seeded
        model = FakeModel("[]")
        conv = Consolidator(MemoryStore(db), model, conversation)
        await conv.consolidate(cid)
        assert len(model.calls) == 1
