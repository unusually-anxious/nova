from __future__ import annotations

import pytest

from nova.core.memory import (
    EvidenceError, MemoryError, MemoryStore, sanitize_fts_query,
)
from nova.db import Database


@pytest.fixture()
def store():
    db = Database()
    # Seed real messages so evidence citations can verify (v1.1 guard).
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
    for mid in (1, 12, 14):
        db.execute(
            "INSERT INTO messages(id, conversation_id, role, content, created_at)"
            " VALUES(?, 'c1', 'user', 'seed', '2026-01-01')", (mid,))
    return MemoryStore(db)


class TestEvidenceGuard:
    def test_user_fact_needs_no_evidence(self, store):
        mid = store.add("fact", "user_fact", "favorite tea is jasmine green tea", 0.9)
        assert store.get(mid)["content"].startswith("favorite tea")

    def test_interpretation_requires_evidence(self, store):
        with pytest.raises(EvidenceError):
            store.add("semantic", "agent_interpretation", "user may be a student", 0.4)

    def test_assumption_requires_evidence(self, store):
        with pytest.raises(EvidenceError):
            store.add("semantic", "assumption", "guess without basis", 0.1)

    def test_evidenced_interpretation_ok(self, store):
        mid = store.add(
            "semantic", "agent_interpretation", "user works with Python weekly",
            0.5, evidence="msg:12,msg:14",
        )
        assert store.get(mid)["evidence"] == "msg:12,msg:14"


class TestValidation:
    def test_bad_kind(self, store):
        with pytest.raises(MemoryError):
            store.add("diary", "user_fact", "x", 0.5)

    def test_bad_origin(self, store):
        with pytest.raises(MemoryError):
            store.add("fact", "robot_said", "x", 0.5)

    def test_bad_importance(self, store):
        with pytest.raises(MemoryError):
            store.add("fact", "user_fact", "x", 1.5)

    def test_empty_content(self, store):
        with pytest.raises(MemoryError):
            store.add("fact", "user_fact", "   ", 0.5)


class TestLifecycle:
    def test_supersede(self, store):
        # v1.1.1 (A4/B1): replacement requires explicit user approval;
        # a bare user_fact claim no longer supersedes on its own.
        old = store.add("fact", "user_fact", "lives in Berlin", 0.8)
        new = store.supersede(old, "fact", "user_fact", "lives in Oslo", 0.9,
                              actor="user")
        assert store.get(old)["status"] == "superseded"
        assert store.get(old)["superseded_by"] == new
        assert store.get(new)["status"] == "active"
        assert store.get(new)["content"] == "lives in Oslo"

    def test_supersede_requires_active(self, store):
        old = store.add("fact", "user_fact", "x", 0.5)
        store.delete(old)
        with pytest.raises(MemoryError):
            store.supersede(old, "fact", "user_fact", "y", 0.5, actor="user")

    def test_soft_delete_keeps_audit_row(self, store):
        mid = store.add("fact", "user_fact", "x", 0.5)
        store.delete(mid)
        assert store.get(mid)["status"] == "deleted"
        assert store.active() == []

    def test_purge(self, store):
        mid = store.add("fact", "user_fact", "x", 0.5)
        store.purge(mid)
        assert store.get(mid) is None

    def test_correct(self, store):
        mid = store.add("fact", "user_fact", "likes team A", 0.7)
        # v1.1.1 (B1): correct() requires explicit actor="user".
        store.correct(mid, "likes team B", actor="user")
        assert store.get(mid)["content"] == "likes team B"


class TestSearch:
    def test_fts_keyword(self, store):
        store.add("fact", "user_fact", "favorite tea is jasmine green tea", 0.9)
        store.add("fact", "user_fact", "allergic to peanuts", 0.9)
        hits = store.search("jasmine")
        assert len(hits) == 1 and "jasmine" in hits[0]["content"]

    def test_assumptions_excluded_by_default(self, store):
        store.add("semantic", "assumption", "jasmine garden plans", 0.3,
                  evidence="msg:1")
        assert store.search("jasmine") == []
        assert len(store.search("jasmine", include_assumptions=True)) == 1

    def test_deleted_not_searchable(self, store):
        mid = store.add("fact", "user_fact", "secret project azure", 0.9)
        store.delete(mid)
        assert store.search("azure") == []

    def test_special_characters_safe(self, store):
        store.add("fact", "user_fact", "likes C++ and C#", 0.5)
        assert isinstance(store.search("c++ AND OR NOT (query)"), list)  # no FTS injection/crash
        assert store.search("likes") != []

    def test_empty_query(self, store):
        assert store.search("") == []
        assert store.search("   ") == []


class TestPruneAndExport:
    def test_prune_keeps_top_importance(self, store):
        # v1.1.1 (A6): prune is opt-in and never deletes user facts, so
        # this now uses agent-origin rows and enabled=True. The default
        # prune() call deletes nothing (see stabilization tests).
        for i in range(10):
            store.add("fact", "agent_observation", f"memory {i}", i / 10,
                      evidence="msg:1")
        removed = store.prune(keep_max=5, enabled=True)
        assert removed == 5
        remaining = store.active()
        assert len(remaining) == 5
        assert min(m["importance"] for m in remaining) >= 0.5

    def test_export(self, store):
        store.add("fact", "user_fact", "x", 0.5)
        data = store.export_all()
        assert '"user_fact"' in data


def test_sanitize_fts_query():
    assert sanitize_fts_query('hello "world"') == '"hello" OR "world"'
    assert sanitize_fts_query("") == '""'
