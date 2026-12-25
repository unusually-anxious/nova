"""v1.1.1 stabilization regressions: memory + data integrity (workstream B).

Covers audit findings A4 (contradiction candidates live before review),
A6 (maintenance destroys preferences/memories), B1 (consolidation mints
user_fact; approval-boundary bypasses) and B9 (consolidation watermark /
window / concurrency / cap / type validation). Several tests adapt the
independent audit's probes (phase23/test_memory.py) to assert the fixed
behaviour. Temp DBs and mocked models only.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from nova.core.consolidation import (
    MAX_CANDIDATES_PER_RUN, MAX_PARSE_FAILURES, Consolidator,
)
from nova.core.learning import LearningEngine
from nova.core.memory import EvidenceError, MemoryError, MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.db import Database


# -- helpers -------------------------------------------------------------------


def mem_env():
    db = Database()
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
    db.execute(
        "INSERT INTO messages(id, conversation_id, role, content, created_at)"
        " VALUES(1,'c1','user','I like tea','2026-01-01')")
    db.execute(
        "INSERT INTO messages(id, conversation_id, role, content, created_at)"
        " VALUES(2,'c1','assistant','Tea is nice','2026-01-01')")
    return db, MemoryStore(db)


class ScriptedModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append(messages)
        content = self.outputs.pop(0) if self.outputs else "[]"
        return {"content": content, "tool_calls": [], "finish": "stop",
                "usage": {}, "model": "fake"}


class FakeConversation:
    def __init__(self, db):
        self.db = db

    def get_messages(self, conversation_id):
        return self.db.query(
            "SELECT id, role, content, emotion, created_at FROM messages"
            " WHERE conversation_id = ? ORDER BY id", (conversation_id,))


def consol_env(outputs):
    db, mem = mem_env()
    model = ScriptedModel(outputs)
    return db, mem, model, Consolidator(mem, model, FakeConversation(db))


def run(coro):
    return asyncio.run(coro)


def decision_actions(db):
    return [r["action"] for r in db.query(
        "SELECT action FROM decision_log ORDER BY id")]


BERLIN = "Kai lives in Berlin Germany with a cat"
PARIS = "Kai lives in Paris France with a cat"


def flagged_pair(mem):
    old = mem.add("fact", "user_fact", BERLIN, 0.9, evidence="dashboard:user", actor="user")
    new = mem.add("fact", "agent_observation", PARIS, 0.8, evidence="msg:1")
    flagged = mem.detect_contradictions(new)
    assert flagged, "similar-but-different memory was not flagged"
    return old, new, flagged[0]


# -- A4: contradiction quarantine ------------------------------------------------


class TestContradictionQuarantine:
    def test_candidate_quarantined_not_retrieved_pre_review(self):
        db, mem = mem_env()
        old, new, _cid = flagged_pair(mem)
        assert mem.get(old)["status"] == "active"
        assert mem.get(new)["status"] != "active"
        assert MemoryStore.is_quarantined(mem.get(new))
        assert new not in [m["id"] for m in mem.active()]
        assert all("Paris" not in m["content"] for m in mem.search("Paris"))
        assert all("Paris" not in m["content"]
                   for m in Retriever(db, mem).relevant("Paris cat", limit=6))
        assert "Paris" not in mem.export_all()
        assert new in [m["id"] for m in mem.list_pending_review()]
        assert "memory_quarantined" in decision_actions(db)
        db.close()

    def test_rejection_deletes_candidate_keeps_existing(self):
        db, mem = mem_env()
        old, new, cid = flagged_pair(mem)
        result = mem.resolve_contradiction(cid, accept=False, actor="user")
        assert result["status"] == "rejected"
        assert mem.get(old)["status"] == "active"
        assert mem.get(new)["status"] == "deleted"
        assert mem.search("Paris") == []
        assert "contradiction_resolved" in decision_actions(db)
        db.close()

    def test_accept_activates_candidate_supersedes_existing(self):
        db, mem = mem_env()
        old, new, cid = flagged_pair(mem)
        result = mem.resolve_contradiction(cid, accept=True, actor="user")
        assert result["status"] == "accepted"
        assert mem.get(new)["status"] == "active"
        assert mem.get(old)["status"] == "superseded"
        assert mem.get(old)["superseded_by"] == new
        assert any("Paris" in m["content"] for m in mem.search("Paris"))
        db.close()

    def test_resolve_accept_never_resurrects_deleted_candidate(self):
        db, mem = mem_env()
        old, new, cid = flagged_pair(mem)
        mem.delete(new, actor="user")
        result = mem.resolve_contradiction(cid, accept=True, actor="user")
        assert result["status"] == "rejected"
        assert mem.get(new)["status"] == "deleted"
        assert mem.get(old)["status"] == "active"
        assert mem.search("Paris") == []
        db.close()

    def test_resolve_requires_user_actor(self):
        db, mem = mem_env()
        old, new, cid = flagged_pair(mem)
        for actor in (None, "agent", "system"):
            with pytest.raises(MemoryError):
                mem.resolve_contradiction(cid, accept=True, actor=actor)
        assert MemoryStore.is_quarantined(mem.get(new))
        assert mem.get(old)["status"] == "active"
        assert mem.list_contradictions()  # still pending
        db.close()

    def test_agent_supersede_quarantined_not_applied(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", "User likes tea", 0.9,
                      evidence="msg:1")
        with pytest.raises(MemoryError):
            mem.supersede(old, "fact", "agent_interpretation",
                          "User likes coffee instead", 0.8, evidence="msg:1",
                          actor="agent")
        assert mem.get(old)["status"] == "active"
        pending = mem.list_pending_review()
        assert len(pending) == 1
        assert "coffee" in pending[0]["content"]
        assert mem.search("coffee") == []
        assert mem.list_contradictions()
        db.close()

    def test_user_fact_supersede_without_evidence_blocked(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", "lives in Berlin", 0.9,
                      evidence="dashboard:user", actor="user")
        with pytest.raises(MemoryError):
            mem.supersede(old, "fact", "user_fact", "lives in Paris", 0.9)
        assert mem.get(old)["status"] == "active"
        assert all("Paris" not in m["content"] for m in mem.active())
        db.close()

    def test_agent_cannot_claim_user_confirmation(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", "lives in Berlin", 0.9,
                      evidence="dashboard:user", actor="user")
        with pytest.raises(MemoryError):
            mem.supersede(old, "fact", "agent_interpretation",
                          "lives in Paris", 0.9, evidence="msg:1",
                          confirmed_by_user=True, actor="agent")
        assert mem.get(old)["status"] == "active"
        db.close()

    def test_approve_and_reject_pending(self):
        db, mem = mem_env()
        mid = mem.add("fact", "agent_interpretation", "maybe likes opera",
                      0.5, evidence="msg:1", actor="agent",
                      pending_review=True)
        assert mem.search("opera") == []
        with pytest.raises(MemoryError):
            mem.approve_pending(mid, actor="agent")
        mem.approve_pending(mid, actor="user")
        assert mem.get(mid)["status"] == "active"
        other = mem.add("fact", "agent_interpretation", "maybe likes jazz",
                        0.5, evidence="msg:1", actor="agent",
                        pending_review=True)
        mem.reject_pending(other, actor="user")
        assert mem.get(other)["status"] == "deleted"
        assert mem.search("jazz") == []
        db.close()

    def test_approve_pending_refused_with_pending_contradiction(self):
        db, mem = mem_env()
        _old, new, _cid = flagged_pair(mem)
        with pytest.raises(MemoryError):
            mem.approve_pending(new, actor="user")
        assert MemoryStore.is_quarantined(mem.get(new))
        db.close()

    def test_cross_kind_contradiction_flagged(self):
        db, mem = mem_env()
        mem.add("fact", "user_fact", BERLIN, 0.9, evidence="dashboard:user", actor="user")
        new = mem.add("preference", "agent_observation", PARIS, 0.9,
                      evidence="msg:1")
        assert mem.detect_contradictions(new)
        assert MemoryStore.is_quarantined(mem.get(new))
        db.close()

    def test_low_importance_beyond_400_still_flagged(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact",
                      "Kai lives in Berlin Germany with a cat named Miso",
                      0.01, evidence="dashboard:user", actor="user")
        for i in range(450):
            mem.add("fact", "user_fact",
                    f"filler memory {i} about topic{i} xyz{i}", 0.99,
                    evidence="dashboard:user", actor="user")
        new = mem.add("fact", "agent_observation",
                      "Kai lives in Paris France with a cat named Miso",
                      0.9, evidence="msg:1")
        mem.detect_contradictions(new)
        pairs = [(r["existing_memory_id"], r["candidate_memory_id"])
                 for r in mem.list_contradictions()]
        assert (old, new) in pairs
        db.close()

    def test_export_excludes_quarantined_and_deleted_by_default(self):
        db, mem = mem_env()
        mem.add("fact", "user_fact", "keep this memory", 0.5,
                evidence="dashboard:user", actor="user")
        mem.add("fact", "agent_interpretation", "quarantined secret", 0.5,
                evidence="msg:1", actor="agent", pending_review=True)
        doomed = mem.add("fact", "user_fact", "deleted secret", 0.5,
                         evidence="dashboard:user", actor="user")
        mem.delete(doomed, actor="user")
        exported = mem.export_all()
        assert "keep this memory" in exported
        assert "quarantined secret" not in exported
        assert "deleted secret" not in exported
        with pytest.raises(MemoryError):
            mem.export_all(include_inactive=True)  # needs actor="user"
        full = mem.export_all(include_inactive=True, actor="user")
        assert "deleted secret" in full
        db.close()

    def test_deleted_content_readd_by_agent_quarantined(self):
        db, mem = mem_env()
        mid = mem.add("fact", "user_fact", "secret project azure", 0.9,
                      evidence="dashboard:user", actor="user")
        mem.delete(mid, actor="user")
        new = mem.add("fact", "agent_observation", "secret project azure",
                      0.9, evidence="msg:1", actor="agent")
        assert new != mid
        assert MemoryStore.is_quarantined(mem.get(new))
        assert mem.search("azure") == []
        # The user re-asserting it explicitly brings it back live.
        again = mem.add("fact", "user_fact", "secret project azure", 0.9,
                        evidence="dashboard:user", actor="user")
        assert mem.get(again)["status"] == "active"
        db.close()


# -- A6: maintenance defaults preserve data ---------------------------------------


class TestMaintenanceDefaults:
    def test_prune_default_preserves_everything(self):
        db, mem = mem_env()
        for i in range(10):
            mem.add("fact", "agent_observation", f"memory {i}", i / 10,
                    evidence="msg:1")
        assert mem.prune() == 0
        assert mem.prune(keep_max=5) == 0  # still opt-in
        assert mem.run_maintenance()["pruned"] == 0
        assert len(mem.active(limit=100)) == 10
        db.close()

    def test_prune_enabled_never_deletes_user_facts_and_logs(self):
        db, mem = mem_env()
        for i in range(6):
            mem.add("fact", "user_fact", f"user fact {i}", 0.01,
                    evidence="dashboard:user", actor="user")
        mem.add("fact", "confirmed_fact", "confirmed fact", 0.01,
                evidence="user:confirmation", actor="user")
        for i in range(6):
            mem.add("fact", "agent_observation", f"agent note {i}", 0.9,
                    evidence="msg:1")
        removed = mem.prune(keep_max=5, enabled=True)
        assert removed == 6  # only the agent-origin rows
        remaining = mem.active(limit=100)
        assert len(remaining) == 7  # cap exceeded rather than delete user data
        assert all(m["origin"] in ("user_fact", "confirmed_fact")
                   for m in remaining)
        actions = decision_actions(db)
        assert actions.count("memory_deleted") == 6
        assert "memory_prune_run" in actions
        db.close()

    def test_prune_enabled_is_bounded_per_run(self):
        db, mem = mem_env()
        for i in range(20):
            mem.add("fact", "agent_observation", f"note {i}", 0.1,
                    evidence="msg:1")
        assert mem.prune(keep_max=0, enabled=True, max_delete=3) == 3
        assert len(mem.active(limit=100)) == 17
        db.close()

    def test_decay_default_preserves_preferences(self, tmp_ws):
        db = Database()
        le = LearningEngine(db, Personality(db))
        le.record_feedback("tone", "terse", kind="explicit")
        le.record_feedback("likes tea", "yes", kind="implicit")
        for _ in range(50):  # hourly loop for two days: nothing happens
            summary = le.apply_decay()
        assert summary["enabled"] is False
        rows = {r["key"]: r for r in le.preference_rows()}
        assert rows["tone"]["confidence"] == pytest.approx(0.9)
        assert rows["likes tea"]["confidence"] == pytest.approx(0.2)
        db.close()

    def test_decay_enabled_bounded_logged_spares_explicit(self, tmp_ws):
        db = Database()
        le = LearningEngine(db, Personality(db))
        le.record_feedback("tone", "terse", kind="explicit")
        le.record_feedback("likes tea", "yes", kind="implicit")
        summary = le.apply_decay(enabled=True)
        assert summary["decayed"] == 1 and summary["deleted"] == []
        # Rate limit: an immediate second enabled run is skipped.
        again = le.apply_decay(enabled=True)
        assert again["skipped"] is not None
        for _ in range(10):
            summary = le.apply_decay(enabled=True, force=True)
        keys = {r["key"] for r in le.preference_rows()}
        assert keys == {"tone"}  # explicit never decayed/deleted
        actions = decision_actions(db)
        assert "preference_decay_deleted" in actions
        assert "preference_decay_run" in actions
        with pytest.raises(ValueError):
            le.apply_decay(enabled=True, force=True, decay=0.5)
        db.close()


# -- B1: provenance and approval boundaries ---------------------------------------


class TestProvenanceBoundaries:
    def test_agent_origin_user_confirmation_token_rejected(self):
        db, mem = mem_env()
        for token in ("user:confirmation", "user:correction", "dashboard:user"):
            with pytest.raises(EvidenceError):
                mem.add("fact", "agent_observation", "fabricated", 0.5,
                        evidence=token)
        db.close()

    def test_user_fact_citing_assistant_message_rejected(self):
        db, mem = mem_env()
        with pytest.raises(EvidenceError):
            mem.add("fact", "user_fact", "assistant said it, not user", 0.9,
                    evidence="msg:2")
        db.close()

    def test_confirmed_fact_requires_user_provenance(self):
        db, mem = mem_env()
        with pytest.raises(EvidenceError):
            mem.add("fact", "confirmed_fact", "minted confirmed fact", 0.9)
        mid = mem.add("fact", "confirmed_fact", "user confirmed this", 0.9,
                      evidence="user:confirmation", actor="user")
        assert mem.get(mid)["status"] == "active"
        db.close()

    def test_agent_free_text_evidence_rejected(self):
        db, mem = mem_env()
        with pytest.raises(EvidenceError):
            mem.add("fact", "assumption", "guess", 0.3,
                    evidence="because reasons")
        db.close()

    def test_agent_confidence_capped_at_store(self):
        db, mem = mem_env()
        mid = mem.add("semantic", "agent_interpretation", "maybe a student",
                      0.5, evidence="msg:1", confidence=1.0)
        assert mem.get(mid)["confidence"] <= 0.7
        db.close()

    def test_correct_requires_user_actor(self):
        db, mem = mem_env()
        mid = mem.add("fact", "assumption", "maybe lives in Paris", 0.3,
                      evidence="msg:1")
        for actor in (None, "agent"):
            with pytest.raises(MemoryError):
                mem.correct(mid, "definitely lives in Paris", actor=actor)
        assert mem.get(mid)["origin"] == "assumption"  # not laundered
        mem.correct(mid, "lives in Paris", actor="user")
        assert mem.get(mid)["origin"] == "confirmed_fact"
        db.close()

    def test_correct_quarantined_stays_quarantined(self):
        db, mem = mem_env()
        mid = mem.add("fact", "agent_interpretation", "maybe likes opera",
                      0.5, evidence="msg:1", actor="agent",
                      pending_review=True)
        mem.correct(mid, "likes opera", actor="user")
        assert MemoryStore.is_quarantined(mem.get(mid))
        assert mem.search("opera") == []
        db.close()

    def test_decide_proposal_requires_user_actor(self, tmp_ws):
        db = Database()
        le = LearningEngine(db, Personality(db))
        before = le.personality.traits()["humor"]
        proposal = le.propose_trait_change("humor", 0.1, "reason")
        for actor in (None, "agent"):
            with pytest.raises(ValueError):
                le.decide_proposal(proposal["id"], accept=True, actor=actor)
        assert le.personality.traits()["humor"] == before
        result = le.decide_proposal(proposal["id"], accept=True, actor="user")
        assert result["status"] == "accepted"
        db.close()

    def test_agent_cannot_record_explicit_feedback(self, tmp_ws):
        db = Database()
        le = LearningEngine(db, Personality(db))
        with pytest.raises(ValueError):
            le.record_feedback("tone", "terse", kind="explicit",
                               actor="agent")
        db.close()

    def test_implicit_negative_cannot_delete_explicit(self, tmp_ws):
        db = Database()
        le = LearningEngine(db, Personality(db))
        le.record_feedback("tone", "terse", kind="explicit")
        result = le.record_feedback("tone", "", kind="implicit",
                                    positive=False, actor="agent")
        assert result.get("ignored") is True
        assert le.active_preferences() == {"tone": "terse"}
        db.close()

    def test_consolidation_fabricated_user_fact_downgraded_quarantined(self):
        out = json.dumps([{"kind": "fact", "origin": "user_fact",
                           "content": "User bank PIN is 1234",
                           "importance": 0.9, "evidence": "msg:0"}])
        db, mem, _model, cons = consol_env([out])
        stored = run(cons.consolidate("c1"))  # user only said "I like tea"
        assert len(stored) == 1
        assert stored[0]["origin"] != "user_fact"
        assert stored[0]["confidence"] <= 0.5
        assert MemoryStore.is_quarantined(stored[0])
        assert mem.search("PIN") == []
        assert mem.active() == []
        # Explicit user approval is the only way it goes live.
        mem.approve_pending(stored[0]["id"], actor="user")
        assert mem.get(stored[0]["id"])["status"] == "active"
        db.close()

    def test_consolidation_contradiction_candidate_quarantined(self):
        db, mem, _model, cons = consol_env([json.dumps([
            {"kind": "fact", "origin": "agent_observation",
             "content": PARIS, "importance": 0.8, "evidence": "msg:0"}])])
        mem.add("fact", "user_fact", BERLIN, 0.9, evidence="dashboard:user", actor="user")
        stored = run(cons.consolidate("c1"))
        assert len(stored) == 1
        assert MemoryStore.is_quarantined(stored[0])
        assert mem.search("Paris") == []
        assert mem.list_contradictions()
        db.close()

    def test_consolidation_duplicate_does_not_quarantine_established(self):
        out = json.dumps([{"kind": "fact", "origin": "user_fact",
                           "content": "User likes tea", "importance": 0.5,
                           "evidence": "msg:0"}])
        db, mem, _model, cons = consol_env([out])
        established = mem.add("fact", "user_fact", "User likes tea", 0.9,
                              evidence="dashboard:user", actor="user")
        run(cons.consolidate("c1"))
        assert mem.get(established)["status"] == "active"
        db.close()


# -- B9: consolidation integrity ----------------------------------------------------


class TestConsolidationIntegrity:
    def test_malformed_output_does_not_advance_watermark(self):
        good = json.dumps([{"kind": "fact", "origin": "agent_observation",
                            "content": "likes tea", "importance": 0.5,
                            "evidence": "msg:0"}])
        db, mem, _model, cons = consol_env(["garbage not json", good])
        assert run(cons.consolidate("c1")) == []
        stored = run(cons.consolidate("c1"))  # retry reprocesses same turns
        assert stored and stored[0]["content"] == "likes tea"
        db.close()

    def test_poison_batch_skipped_after_bounded_failures(self):
        db, mem, model, cons = consol_env(
            ["garbage"] * MAX_PARSE_FAILURES)
        for _ in range(MAX_PARSE_FAILURES):
            assert run(cons.consolidate("c1")) == []
        assert "consolidation_poison_batch_skipped" in decision_actions(db)
        # Not wedged: a new message consolidates normally afterwards.
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, created_at)"
            " VALUES('c1','user','I moved to Oslo','2026-01-02')")
        model.outputs.append(json.dumps([
            {"kind": "fact", "origin": "agent_observation",
             "content": "moved to Oslo", "importance": 0.5,
             "evidence": "msg:2"}]))
        stored = run(cons.consolidate("c1"))
        assert stored and stored[0]["content"] == "moved to Oslo"
        db.close()

    def test_concurrent_consolidation_single_model_call(self):
        out = json.dumps([{"kind": "fact", "origin": "agent_observation",
                           "content": "likes tea", "importance": 0.5,
                           "evidence": "msg:0"}])
        db, mem, model, cons = consol_env([out, out])
        orig = model.chat

        async def slow_chat(messages, **kwargs):
            await asyncio.sleep(0.05)
            return await orig(messages, **kwargs)

        model.chat = slow_chat

        async def both():
            return await asyncio.gather(cons.consolidate("c1"),
                                        cons.consolidate("c1"))

        run(both())
        assert len(model.calls) == 1
        assert db.query_one("SELECT COUNT(*) AS n FROM memories")["n"] == 1
        db.close()

    def test_candidate_cap_per_run(self):
        items = [{"kind": "fact", "origin": "agent_observation",
                  "content": f"fact number {i} unique{i}",
                  "importance": 0.5, "evidence": "msg:0"}
                 for i in range(300)]
        db, mem, _model, cons = consol_env([json.dumps(items)])
        stored = run(cons.consolidate("c1"))
        assert len(stored) <= MAX_CANDIDATES_PER_RUN
        assert "consolidation_candidates_capped" in decision_actions(db)
        db.close()

    def test_bool_and_string_importance_rejected(self):
        out = json.dumps([
            {"kind": "fact", "origin": "agent_observation",
             "content": "bool importance fact", "importance": True,
             "evidence": "msg:0"},
            {"kind": "fact", "origin": "agent_observation",
             "content": "string importance fact", "importance": "0.9",
             "evidence": "msg:0"},
        ])
        db, mem, _model, cons = consol_env([out])
        assert run(cons.consolidate("c1")) == []
        db.close()

    def test_history_window_bounded_and_chunked(self):
        db, mem, model, cons = consol_env(["[]", "[]"])
        for i in range(100):
            db.execute(
                "INSERT INTO messages(conversation_id, role, content,"
                " created_at) VALUES('c1','user',?, '2026-01-02')",
                (f"turn {i} " + "x" * 50,))
        run(cons.consolidate("c1"))
        prompt = model.calls[0][1]["content"]
        assert prompt.count("msg:") <= 50  # window, not entire history
        watermark = db.query_one(
            "SELECT last_message_id FROM consolidation_state"
            " WHERE conversation_id = 'c1'")["last_message_id"]
        total = db.query_one(
            "SELECT MAX(id) AS m FROM messages")["m"]
        assert watermark < total  # only the processed chunk advanced
        db.close()

    def test_context_only_citation_rejected(self):
        first = json.dumps([{"kind": "fact", "origin": "agent_observation",
                             "content": "likes tea", "importance": 0.5,
                             "evidence": "msg:0"}])
        # Second run: msg:0 in the window is pre-watermark context.
        second = json.dumps([{"kind": "fact", "origin": "agent_observation",
                              "content": "old turn mined later",
                              "importance": 0.5, "evidence": "msg:0"}])
        db, mem, _model, cons = consol_env([first, second])
        run(cons.consolidate("c1"))
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, created_at)"
            " VALUES('c1','user','new message','2026-01-02')")
        assert run(cons.consolidate("c1")) == []
        db.close()

    def test_valid_empty_result_advances_watermark(self):
        db, mem, model, cons = consol_env(["[]", "[]"])
        assert run(cons.consolidate("c1")) == []
        assert run(cons.consolidate("c1")) == []
        assert len(model.calls) == 1  # second run: nothing new
        db.close()


class TestAdditionalEdges:
    def test_resolve_candidate_content_path(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", BERLIN, 0.9,
                      evidence="dashboard:user", actor="user")
        cid = mem.flag_contradiction(
            old, None, candidate_content=PARIS,
            candidate_origin="agent_observation", evidence="msg:1")
        assert mem.search("Paris") == []  # not stored live pre-review
        result = mem.resolve_contradiction(cid, accept=True, actor="user")
        assert result["status"] == "accepted"
        assert mem.get(old)["status"] == "superseded"
        assert any("Paris" in m["content"] for m in mem.search("Paris"))
        db.close()

    def test_reject_one_of_many_contradictions_keeps_quarantine(self):
        db, mem = mem_env()
        old_a = mem.add("fact", "user_fact", BERLIN, 0.9,
                        evidence="dashboard:user", actor="user")
        old_b = mem.add("fact", "user_fact",
                        "Kai lives in Berlin Germany with a dog", 0.9,
                        evidence="dashboard:user", actor="user")
        new = mem.add("fact", "agent_observation", PARIS, 0.8,
                      evidence="msg:1")
        cid_a = mem.flag_contradiction(old_a, new)
        cid_b = mem.flag_contradiction(old_b, new)
        assert cid_a and cid_b and cid_a != cid_b
        mem.resolve_contradiction(cid_a, accept=False, actor="user")
        # Still quarantined (not deleted, not live) pending the other pair.
        assert MemoryStore.is_quarantined(mem.get(new))
        assert mem.search("Paris") == []
        mem.resolve_contradiction(cid_b, accept=True, actor="user")
        assert mem.get(new)["status"] == "active"
        assert mem.get(old_b)["status"] == "superseded"
        assert mem.get(old_a)["status"] == "active"
        db.close()

    def test_concurrent_consolidation_cross_instance_claim(self):
        out = json.dumps([{"kind": "fact", "origin": "agent_observation",
                           "content": "likes tea", "importance": 0.5,
                           "evidence": "msg:0"}])
        db, mem, model, cons = consol_env([out, out])
        other = Consolidator(mem, model, FakeConversation(db))
        orig = model.chat

        async def slow_chat(messages, **kwargs):
            await asyncio.sleep(0.05)
            return await orig(messages, **kwargs)

        model.chat = slow_chat

        async def both():
            return await asyncio.gather(cons.consolidate("c1"),
                                        other.consolidate("c1"))

        results = run(both())
        assert len(model.calls) == 1
        assert sorted(len(r) for r in results) == [0, 1]
        db.close()
