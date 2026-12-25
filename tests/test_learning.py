from __future__ import annotations

import pytest

from nova.core.learning import (
    CONFIDENCE_GATE, EXPLICIT_CONFIDENCE, IMPLICIT_CONFIDENCE,
    IMPLICIT_DECAY, IMPLICIT_REINFORCE, LearningEngine, TRAIT_PROPOSAL_LIMIT,
)
from nova.core.personality import Personality
from nova.db import Database


@pytest.fixture()
def engine(tmp_ws):
    db = Database()
    le = LearningEngine(db, Personality(db))
    return le, db


class TestPreferences:
    def test_explicit_feedback_high_confidence(self, engine):
        le, _ = engine
        row = le.record_feedback("prefers short answers", "yes", kind="explicit")
        assert row["confidence"] == EXPLICIT_CONFIDENCE
        assert row["source"] == "explicit"
        assert row["key"] in le.active_preferences()

    def test_implicit_feedback_low_confidence_below_gate(self, engine):
        le, _ = engine
        row = le.record_feedback("likes evening chats", "yes", kind="implicit")
        assert row["confidence"] == IMPLICIT_CONFIDENCE
        assert row["key"] not in le.active_preferences()

    def test_implicit_reinforcement_crosses_gate(self, engine):
        le, _ = engine
        le.record_feedback("likes morning briefings", "yes", kind="implicit")
        for _ in range(4):
            le.record_feedback("likes morning briefings", "yes", kind="implicit")
        confidence = le.preference_rows()[0]["confidence"]
        assert confidence == pytest.approx(IMPLICIT_CONFIDENCE + 4 * IMPLICIT_REINFORCE)
        assert confidence >= CONFIDENCE_GATE
        assert "likes morning briefings" in le.active_preferences()

    def test_negative_feedback_deletes(self, engine):
        le, db = engine
        le.record_feedback("prefers short answers", "yes", kind="explicit")
        row = le.record_feedback("prefers short answers", "", kind="explicit", positive=False)
        assert row["deleted"] is True
        assert db.query("SELECT * FROM preferences WHERE key='prefers short answers'") == []

    def test_decay_drains_implicit(self, engine):
        # v1.1.1 (A6): decay is opt-in; the default call is a no-op.
        # Explicitly enabled+forced steps still drain implicit prefs.
        le, _ = engine
        le.record_feedback("likes tea", "yes", kind="implicit")
        for _ in range(10):
            le.apply_decay()
        assert le.preference_rows() != []
        for _ in range(10):
            le.apply_decay(enabled=True, force=True)
        assert le.preference_rows() == []

    def test_decay_spares_explicit(self, engine):
        le, _ = engine
        le.record_feedback("allergic to peanuts", "yes", kind="explicit")
        for _ in range(10):
            le.apply_decay(enabled=True, force=True)
        assert le.active_preferences()["allergic to peanuts"] == "yes"

    def test_invalid_kind(self, engine):
        le, _ = engine
        with pytest.raises(ValueError):
            le.record_feedback("x", "y", kind="telepathy")

    def test_empty_key(self, engine):
        le, _ = engine
        with pytest.raises(ValueError):
            le.record_feedback("  ", "y")


class TestTraitProposals:
    def test_proposal_is_bounded_and_pending(self, engine):
        le, db = engine
        proposal = le.propose_trait_change("humor", 0.5, "user laughs at jokes")
        assert abs(proposal["content"]["delta"]) <= TRAIT_PROPOSAL_LIMIT
        row = db.query_one("SELECT * FROM proposals WHERE id = ?", (proposal["id"],))
        assert row["status"] == "pending"
        assert row["type"] == "trait_change"

    def test_proposal_not_applied_until_accepted(self, engine):
        le, _ = engine
        before = le.personality.traits()["humor"]
        le.propose_trait_change("humor", 0.1, "reason")
        assert le.personality.traits()["humor"] == before

    def test_accept_applies_bounded_delta(self, engine):
        le, db = engine
        proposal = le.propose_trait_change("humor", 0.4, "reason")
        result = le.decide_proposal(proposal["id"], accept=True, actor="user")
        assert result["status"] == "accepted"
        assert result["applied_trait_value"] == pytest.approx(
            le.personality.traits()["humor"]
        )
        assert abs(result["applied_trait_value"] - 0.4) == pytest.approx(
            min(0.1, 0.4)
        )

    def test_decline_logs_decision(self, engine):
        le, db = engine
        proposal = le.propose_trait_change("warmth", -0.05, "flat tone")
        result = le.decide_proposal(proposal["id"], accept=False, actor="user")
        assert result["status"] == "declined"
        assert result["applied_trait_value"] is None
        assert db.query_one(
            "SELECT * FROM decision_log WHERE detail LIKE '%declined'"
        )

    def test_zero_delta_no_proposal(self, engine):
        le, _ = engine
        assert le.propose_trait_change("warmth", 0, "nothing") is None

    def test_unknown_trait_rejected(self, engine):
        le, _ = engine
        with pytest.raises(ValueError):
            le.propose_trait_change("charisma", 0.1, "reason")


class TestStructuralGuard:
    def test_learning_engine_has_no_privileged_apis(self, engine):
        le, _ = engine
        public = {name for name in dir(type(le)) if not name.startswith("_")}
        forbidden = {
            "set_autonomy", "get_autonomy", "grant_permission", "revoke_permission",
            "set_trait", "save_identity", "execute_tool", "emergency_stop",
            "register_tool", "check_authorization",
        }
        assert not (public & forbidden), f"learning engine must not expose {public & forbidden}"
