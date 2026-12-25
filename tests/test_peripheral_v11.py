"""NOVA v1.1 regression tests for the peripheral modules.

Covers review findings H6-H9/H11-H13 (partial), M13/M15/M17-M20 (partial),
L8 and the weak-test gaps in scheduler/curiosity/learning/personality/
event-bus/retrieval/scoring.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import threading
import time

import pytest

from nova.config import AgentConfig, ScoringWeights
from nova.core import embeddings
from nova.core.curiosity import CuriosityEngine
from nova.core.event_bus import EventBus
from nova.core.learning import LearningEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import BudgetExceeded, ModelError
from nova.core.personality import CoreIdentity, Personality, TraitError
from nova.core.retrieval import Retriever
from nova.core.scheduler import Scheduler
from nova.db import Database
from nova.scoring import clamp01, score_task

UTC = _dt.timezone.utc


def _iso(moment: _dt.datetime) -> str:
    return moment.isoformat(timespec="seconds")


# ---------------------------------------------------------------- scheduler

class TestSchedulerV11:
    def test_naive_due_at_rejected(self):
        sched = Scheduler(Database())
        with pytest.raises(ValueError, match="offset-aware"):
            sched.add_reminder("tea", "2030-01-01T09:00:00")

    def test_offset_normalized_to_utc(self):
        sched = Scheduler(Database())
        out = sched.add_reminder("tea", "2030-01-01T11:00:00+02:00")
        assert out["due_at"] == "2030-01-01T09:00:00+00:00"
        assert sched.list_reminders()[0]["due_at"] == out["due_at"]

    @pytest.mark.parametrize(
        "repeat", [-5, 0, 1, 59, float("nan"), float("inf"), True, "60"]
    )
    def test_invalid_repeat_rejected(self, repeat):
        sched = Scheduler(Database())
        with pytest.raises(ValueError):
            sched.add_reminder(
                "tea", _iso(_dt.datetime.now(UTC) + _dt.timedelta(hours=1)),
                repeat_seconds=repeat,
            )

    def test_message_length_cap(self):
        sched = Scheduler(Database())
        with pytest.raises(ValueError):
            sched.add_reminder(
                "x" * 1001, _iso(_dt.datetime.now(UTC) + _dt.timedelta(hours=1))
            )

    def _insert_legacy(self, db, rid, due_at, repeat=None, message="legacy"):
        db.execute(
            "INSERT INTO reminders(id, message, due_at, repeat_seconds, status,"
            " created_at) VALUES(?,?,?,?,'scheduled','2020-01-01T00:00:00+00:00')",
            (rid, message, due_at, repeat),
        )

    def test_legacy_naive_row_fires_as_utc(self):
        db = Database()
        sched = Scheduler(db)
        self._insert_legacy(db, "naive", "2020-01-01T09:00:00")
        fired = sched.due_reminders(_dt.datetime(2020, 1, 2, tzinfo=UTC))
        assert [f["id"] for f in fired] == ["naive"]

    def test_poison_row_quarantined_and_queue_continues(self):
        db = Database()
        sched = Scheduler(db)
        self._insert_legacy(db, "poison", "not-a-timestamp")
        self._insert_legacy(db, "good", "2020-01-01T09:00:00+00:00")
        fired = sched.due_reminders(_dt.datetime(2020, 1, 2, tzinfo=UTC))
        assert [f["id"] for f in fired] == ["good"]
        row = db.query_one("SELECT status FROM reminders WHERE id = 'poison'")
        assert row["status"] == "cancelled"
        # Idempotent: a second call neither raises nor re-fires.
        assert sched.due_reminders(_dt.datetime(2020, 1, 2, tzinfo=UTC)) == []

    @pytest.mark.parametrize("repeat", [-5, 0.5, float("inf")])
    def test_legacy_invalid_repeat_fires_once_and_stops(self, repeat):
        db = Database()
        sched = Scheduler(db)
        self._insert_legacy(db, "bad-repeat", "2020-01-01T09:00:00+00:00", repeat)
        fired = sched.due_reminders(_dt.datetime(2020, 1, 2, tzinfo=UTC))
        assert len(fired) == 1 and fired[0]["status"] == "fired"
        assert sched.list_reminders() == []

    def test_cancel_only_scheduled_returns_bool(self):
        sched = Scheduler(Database())
        out = sched.add_reminder(
            "past", _iso(_dt.datetime.now(UTC) - _dt.timedelta(minutes=5))
        )
        sched.due_reminders()
        assert sched.cancel(out["reminder_id"]) is False  # already fired
        row = sched.db.query_one(
            "SELECT status FROM reminders WHERE id = ?", (out["reminder_id"],)
        )
        assert row["status"] == "fired"
        later = sched.add_reminder(
            "later", _iso(_dt.datetime.now(UTC) + _dt.timedelta(hours=1))
        )
        assert sched.cancel(later["reminder_id"]) is True
        assert sched.cancel(later["reminder_id"]) is False
        assert sched.cancel("missing") is False

    def test_concurrent_due_reminders_fire_once(self):
        sched = Scheduler(Database())
        sched.add_reminder(
            "once", _iso(_dt.datetime.now(UTC) - _dt.timedelta(minutes=5))
        )
        results: list[list[dict]] = []
        threads = [
            threading.Thread(target=lambda: results.append(sched.due_reminders()))
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sum(len(r) for r in results) == 1

    def test_concurrent_repeat_claim_advances_once(self):
        sched = Scheduler(Database())
        start = _dt.datetime.now(UTC).replace(microsecond=0) - _dt.timedelta(
            seconds=90
        )
        sched.add_reminder("loop", _iso(start), repeat_seconds=60)
        results: list[list[dict]] = []
        threads = [
            threading.Thread(target=lambda: results.append(sched.due_reminders()))
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sum(len(r) for r in results) == 1
        row = sched.db.query_one("SELECT due_at FROM reminders")
        assert _dt.datetime.fromisoformat(row["due_at"]) == start + _dt.timedelta(
            seconds=120
        )


# ---------------------------------------------------------------- retrieval

def _insert_memory(db, content, importance=0.5, origin="user_fact",
                   created_at="2020-01-01T00:00:00+00:00"):
    cursor = db.execute(
        "INSERT INTO memories(kind, origin, content, importance, confidence,"
        " status, created_at, updated_at) VALUES('fact',?,?,?,1.0,'active',?,?)",
        (origin, content, importance, created_at, created_at),
    )
    return cursor.lastrowid


class TestRetrievalV11:
    def test_newest_exact_match_found_beyond_400_memories(self):
        db = Database()
        for i in range(450):
            _insert_memory(db, f"ordinary filler note number {i} about daily errands")
        _insert_memory(db, "the zebra quokka xylophone collection", importance=0.5)
        hits = Retriever(db, MemoryStore(db)).relevant("zebra quokka xylophone")
        assert hits and "zebra" in hits[0]["content"]
        # Irrelevant filler is not injected alongside the match.
        assert all("filler" not in h["content"] for h in hits)

    def test_important_old_match_found_beyond_400_memories(self):
        db = Database()
        _insert_memory(db, "severe peanut allergy medication in kitchen drawer",
                       importance=1.0)
        for i in range(450):
            _insert_memory(db, f"ordinary filler note number {i} about daily errands")
        hits = Retriever(db, MemoryStore(db)).relevant("peanut allergy medication")
        assert hits and "peanut" in hits[0]["content"]

    def test_irrelevant_query_returns_no_filler(self):
        db = Database()
        for i in range(50):
            _insert_memory(
                db, f"ordinary filler note number {i} about daily errands",
                importance=1.0,
                created_at=_iso(_dt.datetime.now(UTC)),
            )
        hits = Retriever(db, MemoryStore(db)).relevant("zebra quokka xylophone")
        assert hits == []

    def test_or_semantics_natural_language_question(self):
        db = Database()
        _insert_memory(db, "sister wedding venue booked for June", importance=0.8)
        _insert_memory(db, "user likes tea in the morning", importance=0.8)
        hits = Retriever(db, MemoryStore(db)).relevant(
            "what did I say about my sister's wedding"
        )
        assert hits and "wedding" in hits[0]["content"]

    def test_cosine_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="dimension"):
            embeddings.cosine([1.0, 0.0], [1.0, 0.0, 0.0])

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), "x", True])
    def test_cosine_rejects_non_finite_and_non_numeric(self, bad):
        with pytest.raises(ValueError):
            embeddings.cosine([bad, 0.0], [1.0, 0.0])


# ---------------------------------------------------------------- curiosity

class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        await asyncio.sleep(0.01)
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        if isinstance(reply, BaseException):
            raise reply
        return {"content": reply, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


def _reply(question="What regional oolong pairs well with salty snacks?"):
    return json.dumps({"question": question, "why": "grounded"})


@pytest.fixture()
def curiosity(tmp_ws):
    db = Database()
    eng = CuriosityEngine(db, AgentConfig(autonomy_level=3), MemoryStore(db), None)
    yield eng, db
    db.close()


class TestCuriosityV11:
    @pytest.mark.asyncio
    async def test_fresh_install_bootstraps_from_memories(self, curiosity):
        eng, db = curiosity
        memory = MemoryStore(db)
        memory.add("semantic", "user_fact", "user enjoys hiking mountain trails", 0.9)
        memory.add("semantic", "user_fact", "hiking boots and trail maps", 0.8)
        eng.model = FakeModel([_reply("Which mountain trails suit winter hiking?")])
        out = await eng.generate_question()
        assert out is not None
        assert eng.topics(), "bootstrap must seed interests"

    @pytest.mark.asyncio
    async def test_fresh_install_bootstraps_from_goals(self, curiosity):
        eng, db = curiosity
        db.execute(
            "INSERT INTO goals(id, title, description, status, priority,"
            " created_at, updated_at) VALUES('g1','Learn photography','',"
            "'active',0.9,'2026','2026')"
        )
        eng.model = FakeModel([_reply("What photography subject first?")])
        out = await eng.generate_question()
        assert out is not None and out["topic"] == "learn photography"

    @pytest.mark.asyncio
    async def test_bootstrap_does_not_resurrect_muted(self, curiosity):
        eng, db = curiosity
        eng.mute("hiking")
        MemoryStore(db).add(
            "semantic", "user_fact", "hiking mountain trails hiking", 0.9
        )
        assert eng.bootstrap_topics() == []
        assert eng.topics() == []

    def test_add_topic_public_and_unmutes(self, curiosity):
        eng, _ = curiosity
        eng.mute("astronomy")
        row = eng.add_topic(" Astronomy ")
        assert row["topic"] == "astronomy" and row["muted"] == 0
        assert [t["topic"] for t in eng.topics()] == ["astronomy"]
        with pytest.raises(ValueError):
            eng.add_topic("  ")

    @pytest.mark.asyncio
    async def test_cooldown_is_24h_not_48h(self, curiosity):
        eng, _ = curiosity
        eng.add_topic("tea", score=0.9)
        eng.model = FakeModel([_reply(), _reply("How is oolong oxidized?")])
        t0 = _dt.datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
        out = await eng.generate_question(t0)
        assert out is not None
        eng.react(out["id"], interested=False, moment=t0)
        assert await eng.generate_question(t0 + _dt.timedelta(hours=23)) is None
        later = await eng.generate_question(t0 + _dt.timedelta(hours=25))
        assert later is not None

    def test_decay_applied_once_per_day(self, curiosity):
        eng, db = curiosity
        # Fixed midday: now+2h must stay same-day at any wall-clock time.
        now = _dt.datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
        db.execute(
            "INSERT INTO interests(topic, score, muted, last_reinforced)"
            " VALUES('tea', 0.5, 0, ?)",
            (_iso(now - _dt.timedelta(days=30)),),
        )
        eng.maintain(now)
        eng.maintain(now)  # same day: no extra drain
        eng.maintain(now + _dt.timedelta(hours=2))
        score = db.query_one("SELECT score FROM interests")["score"]
        assert score == pytest.approx(0.49)
        eng.maintain(now + _dt.timedelta(days=1))
        score = db.query_one("SELECT score FROM interests")["score"]
        assert score == pytest.approx(0.48)

    @pytest.mark.asyncio
    async def test_model_errors_skip_cycle(self, curiosity):
        eng, db = curiosity
        eng.add_topic("tea", score=0.9)
        for error in (BudgetExceeded("budget"), ModelError("provider down")):
            eng.model = FakeModel([error])
            assert await eng.generate_question() is None
        assert db.query("SELECT * FROM proposals WHERE type='curiosity'") == []

    @pytest.mark.asyncio
    async def test_concurrent_generation_respects_budget(self, curiosity):
        eng, db = curiosity
        eng.config.autonomy_level = 1  # budget 1/day
        eng.add_topic("tea", score=0.9)
        eng.model = FakeModel([
            _reply("First distinct question about oolong oxidation?"),
            _reply("Second unrelated question about teapot clay?"),
        ])
        results = await asyncio.gather(
            eng.generate_question(), eng.generate_question()
        )
        assert sum(r is not None for r in results) == 1
        assert len(eng.pending_questions()) == 1

    @pytest.mark.asyncio
    async def test_react_double_decide_applies_once(self, curiosity):
        eng, db = curiosity
        eng.add_topic("tea", score=0.5)
        eng.model = FakeModel([_reply()])
        out = await eng.generate_question()
        eng.react(out["id"], interested=True)
        with pytest.raises(ValueError):
            eng.react(out["id"], interested=True)
        score = db.query_one(
            "SELECT score FROM interests WHERE topic='tea'"
        )["score"]
        assert score == pytest.approx(0.65)

    def test_reinforce_clamps_and_validates(self, curiosity):
        eng, db = curiosity
        eng.reinforce("tea", 0.1)
        row = eng.reinforce("tea", -5.0)  # must not violate score >= 0
        assert row["score"] == 0.0
        row = eng.reinforce("tea", 5.0)
        assert row["score"] == 1.0
        for bad in (float("nan"), float("inf"), True, "lots"):
            with pytest.raises(ValueError):
                eng.reinforce("tea", bad)


# ---------------------------------------------------------------- learning

@pytest.fixture()
def learning(tmp_ws):
    db = Database()
    return LearningEngine(db, Personality(db)), db


class TestLearningV11:
    def test_explicit_feedback_restamps_source_and_survives_decay(self, learning):
        le, _ = learning
        le.record_feedback("tone", "casual", kind="implicit")
        row = le.record_feedback("tone", "formal", kind="explicit")
        assert row["source"] == "explicit" and row["value"] == "formal"
        for _ in range(10):
            le.apply_decay()
        assert le.active_preferences() == {"tone": "formal"}

    def test_implicit_same_value_keeps_explicit_source(self, learning):
        le, _ = learning
        le.record_feedback("tone", "formal", kind="explicit")
        row = le.record_feedback("tone", "formal", kind="implicit")
        assert row["source"] == "explicit"

    def test_implicit_different_value_cannot_overwrite_explicit(self, learning):
        le, _ = learning
        le.record_feedback("tone", "formal", kind="explicit")
        row = le.record_feedback("tone", "casual", kind="implicit")
        assert row["value"] == "formal" and row["ignored"] is True
        assert le.active_preferences() == {"tone": "formal"}

    def test_implicit_different_value_cannot_overwrite_gated(self, learning):
        le, _ = learning
        le.record_feedback("tone", "formal", kind="implicit")
        for _ in range(4):
            le.record_feedback("tone", "formal", kind="implicit")
        assert le.active_preferences() == {"tone": "formal"}
        row = le.record_feedback("tone", "casual", kind="implicit")
        assert row["value"] == "formal" and row["ignored"] is True

    def test_implicit_flip_below_gate_restarts_confidence(self, learning):
        le, _ = learning
        le.record_feedback("tone", "formal", kind="implicit")
        le.record_feedback("tone", "formal", kind="implicit")  # 0.3
        row = le.record_feedback("tone", "casual", kind="implicit")
        assert row["value"] == "casual"
        assert row["confidence"] == pytest.approx(0.2)
        assert le.active_preferences() == {}

    def test_key_value_length_validation(self, learning):
        le, _ = learning
        with pytest.raises(ValueError):
            le.record_feedback("k" * 201, "v")
        with pytest.raises(ValueError):
            le.record_feedback("k", "v" * 1001)
        with pytest.raises(ValueError):
            le.record_feedback("k", "   ")

    def test_decay_deletes_only_implicit(self, learning):
        le, db = learning
        db.execute(
            "INSERT INTO preferences(key, value, confidence, source, updated_at)"
            " VALUES('legacy-explicit','x',0.0,'explicit','2026')"
        )
        le.record_feedback("implicit-one", "y", kind="implicit")
        # Decay is opt-in (A6): the default maintenance call deletes and
        # drains nothing, however often it runs.
        for _ in range(10):
            summary = le.apply_decay()
            assert summary["enabled"] is False and summary["deleted"] == []
        keys = {r["key"] for r in le.preference_rows()}
        assert keys == {"legacy-explicit", "implicit-one"}
        # Explicitly enabled decay deletes only the implicit preference;
        # the explicit one survives even at zero confidence.
        for _ in range(10):
            le.apply_decay(enabled=True, force=True)
        keys = {r["key"] for r in le.preference_rows()}
        assert keys == {"legacy-explicit"}

    def test_decide_proposal_double_decide_applies_trait_once(self, learning):
        le, db = learning
        before = le.personality.traits()["humor"]
        proposal = le.propose_trait_change("humor", 0.1, "reason")
        # Actor-less / agent decisions are refused and apply nothing (B1).
        with pytest.raises(ValueError):
            le.decide_proposal(proposal["id"], accept=True)
        with pytest.raises(ValueError):
            le.decide_proposal(proposal["id"], accept=True, actor="agent")
        assert le.personality.traits()["humor"] == pytest.approx(before)
        le.decide_proposal(proposal["id"], accept=True, actor="user")
        with pytest.raises(ValueError):
            le.decide_proposal(proposal["id"], accept=True, actor="user")
        assert le.personality.traits()["humor"] == pytest.approx(before + 0.1)
        logs = db.query("SELECT * FROM decision_log")
        assert len(logs) == 1

    def test_propose_trait_change_rejects_nan_and_unique_ids(self, learning):
        le, _ = learning
        for bad in (float("nan"), float("inf"), True, "up"):
            with pytest.raises(ValueError):
                le.propose_trait_change("humor", bad, "reason")
        ids = {
            le.propose_trait_change("humor", 0.05, "r")["id"] for _ in range(20)
        }
        assert len(ids) == 20


# ---------------------------------------------------------------- personality

class TestPersonalityV11:
    def test_corrupt_traits_fall_back_to_defaults(self, tmp_ws):
        db = Database()
        db.set_setting("personality_traits", "{not json")
        personality = Personality(db)
        assert personality.traits()["warmth"] == pytest.approx(0.7)

    def test_invalid_trait_values_fall_back_per_key(self, tmp_ws):
        db = Database()
        db.set_setting(
            "personality_traits",
            json.dumps({"warmth": "hot", "humor": float("nan"), "formality": 0.9}),
        )
        personality = Personality(db)
        assert personality.traits()["warmth"] == pytest.approx(0.7)
        assert personality.traits()["humor"] == pytest.approx(0.4)
        assert personality.traits()["formality"] == pytest.approx(0.9)

    def test_corrupt_identity_preserved_not_overwritten(self, tmp_ws):
        path = tmp_ws / "config" / "identity.json"
        path.write_text("{corrupt hand-edited identity", "utf-8")
        personality = Personality(Database())
        assert personality.identity.name == "NOVA"  # defaults in memory
        assert path.read_text("utf-8") == "{corrupt hand-edited identity"

    def test_invalid_identity_fields_preserved(self, tmp_ws):
        path = tmp_ws / "config" / "identity.json"
        original = json.dumps({"name": 42, "boundaries": "not-a-list"})
        path.write_text(original, "utf-8")
        personality = Personality(Database())
        assert personality.identity.name == "NOVA"
        assert path.read_text("utf-8") == original

    def test_save_identity_atomic_no_temp_left(self, tmp_ws):
        personality = Personality(Database())
        personality.save_identity(CoreIdentity(name="Aurora"))
        files = sorted(p.name for p in (tmp_ws / "config").iterdir())
        assert files == ["identity.json"]
        assert Personality(personality.db).identity.name == "Aurora"

    def test_identity_validation(self):
        with pytest.raises(ValueError):
            CoreIdentity(name="")
        with pytest.raises(ValueError):
            CoreIdentity(boundaries="one string")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CoreIdentity(boundaries=["ok", 3])  # type: ignore[list-item]
        with pytest.raises(ValueError):
            CoreIdentity(boundaries=[])

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "high"])
    def test_trait_nan_inf_rejected(self, tmp_ws, bad):
        personality = Personality(Database())
        with pytest.raises(TraitError):
            personality.set_trait("warmth", bad)
        with pytest.raises(TraitError):
            personality.evolve_trait("warmth", bad)

    def test_prompt_renders_preference_values(self, tmp_ws):
        personality = Personality(Database())
        prompt = personality.synthesize_system_prompt(
            {"tone": "formal", "answers": "short"}
        )
        assert "tone: formal" in prompt
        assert "answers: short" in prompt

    def test_prompt_legacy_confidence_dict_renders_key_only(self, tmp_ws):
        personality = Personality(Database())
        prompt = personality.synthesize_system_prompt(
            {"likes concise replies": 0.9, "weak signal": 0.4}
        )
        assert "likes concise replies" in prompt
        assert "0.9" not in prompt
        assert "weak signal" not in prompt


# ---------------------------------------------------------------- event bus

class TestEventBusV11:
    @pytest.mark.asyncio
    async def test_sync_handler_no_failure_logged(self, caplog):
        bus = EventBus()
        seen = []
        bus.subscribe("t", lambda p: seen.append(p))
        with caplog.at_level(logging.WARNING, logger="nova.core.event_bus"):
            await bus.publish("t", {"x": 1})
        assert seen == [{"x": 1}]
        assert caplog.records == []

    @pytest.mark.asyncio
    async def test_slow_async_handler_times_out_others_still_run(self, caplog):
        bus = EventBus(handler_timeout=0.05)
        seen = []

        async def slow(payload):
            await asyncio.sleep(10)

        bus.subscribe("t", slow)
        bus.subscribe("t", lambda p: seen.append(p))
        started = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="nova.core.event_bus"):
            await bus.publish("t", {"x": 1})
        assert time.monotonic() - started < 2
        assert seen == [{"x": 1}]
        assert any("timed out" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_unsubscribe_unknown_is_safe(self):
        bus = EventBus()
        handler = lambda p: None  # noqa: E731
        bus.unsubscribe("never", handler)
        bus.subscribe("t", handler)
        bus.unsubscribe("t", handler)
        bus.unsubscribe("t", handler)  # second time: no error

    @pytest.mark.asyncio
    async def test_handler_payload_mutation_isolated(self):
        bus = EventBus()
        seen = []

        def mutator(payload):
            payload["x"] = 99

        bus.subscribe("t", mutator)
        bus.subscribe("t", lambda p: seen.append(dict(p)))
        await bus.publish("t", {"x": 1})
        assert seen == [{"x": 1}]


# ---------------------------------------------------------------- scoring

class TestScoringV11:
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"),
                                     True, "0.5", None])
    def test_clamp01_rejects(self, bad):
        with pytest.raises(ValueError):
            clamp01(bad)

    def test_score_task_rejects_nan_weights(self):
        # Duck-typed weights: scoring must validate even if config was bypassed.
        from types import SimpleNamespace

        weights = SimpleNamespace(wp=float("nan"), wu=0.2, wv=0.25, ws=0.15, wc=0.1)
        with pytest.raises(ValueError):
            score_task(weights, 0.5, 0.5, 0.5, 0.5, 0.5)

    def test_score_task_rejects_bool_component_and_bad_wc(self):
        with pytest.raises(ValueError):
            score_task(ScoringWeights(), True, 0.5, 0.5, 0.5, 0.5)
        from types import SimpleNamespace

        weights = SimpleNamespace(wp=0.3, wu=0.2, wv=0.25, ws=0.15, wc=1.0)
        with pytest.raises(ValueError):
            score_task(weights, 0.5, 0.5, 0.5, 0.5, 0.5)
