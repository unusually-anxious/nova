from __future__ import annotations

import json

import pytest

from nova.config import AgentConfig
from nova.core.curiosity import CuriosityEngine
from nova.core.memory import MemoryStore
from nova.db import Database


class FakeModel:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        return {"content": self.reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


def _question_reply(question: str = "What regional oolong pairs well with salty snacks?",
                    why: str = "user loves tea") -> str:
    return json.dumps({"question": question, "why": why})


@pytest.fixture()
def engine(tmp_ws):
    db = Database()
    cfg = AgentConfig(autonomy_level=3)
    eng = CuriosityEngine(db, cfg, MemoryStore(db), None)
    yield eng, db
    db.close()


class TestInterestModel:
    def test_reinforce_creates_and_grows(self, engine):
        eng, db = engine
        eng.reinforce("tea")
        eng.reinforce("tea")
        row = db.query_one("SELECT * FROM interests WHERE topic = 'tea'")
        assert row["score"] == pytest.approx(0.7)

    def test_mute_hides_topic(self, engine):
        eng, db = engine
        eng.reinforce("politics")
        eng.mute("politics")
        assert eng.topics() == []
        assert len(eng.topics(include_muted=True)) == 1

    def test_empty_topic_rejected(self, engine):
        eng, _ = engine
        with pytest.raises(ValueError):
            eng.reinforce("  ")


class TestGeneration:
    @pytest.mark.asyncio
    async def test_generates_for_top_interest(self, engine):
        eng, db = engine
        eng.reinforce("tea", 0.5)
        eng.model = FakeModel(_question_reply())
        out = await eng.generate_question()
        assert out and "oolong" in out["question"]
        assert out["topic"] == "tea"
        pending = eng.pending_questions()
        assert len(pending) == 1 and pending[0]["question"].startswith("What")

    @pytest.mark.asyncio
    async def test_budget_zero_at_level0(self, tmp_ws):
        db = Database()
        eng = CuriosityEngine(db, AgentConfig(autonomy_level=0), MemoryStore(db),
                              FakeModel(_question_reply()))
        eng.reinforce("tea")
        assert await eng.generate_question() is None
        db.close()

    @pytest.mark.asyncio
    async def test_daily_budget_enforced(self, engine):
        eng, db = engine
        eng.config.autonomy_level = 1  # budget 1/day
        eng.reinforce("tea", 0.5)
        eng.model = FakeModel(_question_reply())
        assert await eng.generate_question() is not None
        assert await eng.generate_question() is None

    @pytest.mark.asyncio
    async def test_dedupe_blocks_near_identical(self, engine):
        eng, db = engine
        eng.reinforce("tea", 0.5)
        eng.model = FakeModel(_question_reply("Same question again"))
        first = await eng.generate_question()
        second = await eng.generate_question()
        assert first is not None
        assert second is None

    @pytest.mark.asyncio
    async def test_decline_cooldown_24h(self, engine):
        eng, db = engine
        eng.reinforce("tea", 0.5)
        eng.model = FakeModel(_question_reply())
        out = await eng.generate_question()
        react = eng.react(out["id"], interested=False)
        assert react["status"] == "declined"
        row = db.query_one("SELECT * FROM interests WHERE topic = 'tea'")
        assert row["declined_until"] is not None
        assert row["decline_count"] == 1
        # In cooldown: no new question for this topic.
        eng.model = FakeModel(_question_reply("Different angle on tea?"))
        assert await eng.generate_question() is None

    @pytest.mark.asyncio
    async def test_accept_reinforces_topic(self, engine):
        eng, db = engine
        eng.reinforce("tea", 0.5)
        eng.model = FakeModel(_question_reply())
        out = await eng.generate_question()
        eng.react(out["id"], interested=True)
        row = db.query_one("SELECT score FROM interests WHERE topic = 'tea'")
        assert row["score"] > 0.5

    @pytest.mark.asyncio
    async def test_no_interests_no_question(self, engine):
        eng, _ = engine
        eng.model = FakeModel(_question_reply())
        assert await eng.generate_question() is None

    @pytest.mark.asyncio
    async def test_bad_model_output_skips_cycle(self, engine):
        eng, db = engine
        eng.reinforce("tea", 0.5)
        eng.model = FakeModel("I will not answer in JSON.")
        assert await eng.generate_question() is None
        assert db.query("SELECT * FROM proposals WHERE type='curiosity'") == []
