"""Regression tests for CodeRabbit-style review Majors M17-M19.

M17 purge_all() NameError / missing actor_token under actor auth.
M18 memory dedupe non-atomic check-then-insert, no unique constraint
    (same pattern in flag_contradiction).
M19 prune_retention(include_messages=True) FK failure when an old
    message has feedback, rolling back the whole prune.
"""
import sqlite3
import threading

import pytest

from nova.core.actor_auth import ActorAuthority
from nova.core.memory import MemoryError, MemoryStore, content_hash
from nova.db import Database

OLD = "2020-01-01T00:00:00+00:00"
NEW = "2999-01-01T00:00:00+00:00"


@pytest.fixture()
def authority():
    return ActorAuthority(b"x" * 48)


# -- M17 ----------------------------------------------------------------------

def test_m17_purge_all_with_actor_authority(authority):
    db = Database()
    store = MemoryStore(db)
    store.add("fact", "user_fact", "live memory", 0.5, actor="user")
    store.add("fact", "user_fact", "quarantined memory", 0.5,
              actor="user", pending_review=True)
    deleted = store.add("fact", "user_fact", "deleted memory", 0.5,
                        actor="user")
    store.delete(deleted, actor="user")
    store.actor_authority = authority
    # No token: clean MemoryError, not NameError, and nothing purged.
    with pytest.raises(MemoryError):
        store.purge_all(actor="user")
    assert db.query_one("SELECT COUNT(*) AS n FROM memories")["n"] == 3
    with pytest.raises(MemoryError):
        store.purge_all(actor="agent",
                        actor_token=authority.mint("user", "dashboard"))
    purged = store.purge_all(
        actor="user", actor_token=authority.mint("user", "dashboard"))
    assert purged == 3
    assert db.query_one("SELECT COUNT(*) AS n FROM memories")["n"] == 0
    db.close()


def test_m17_purge_all_without_authority_still_works():
    db = Database()
    store = MemoryStore(db)
    store.add("fact", "user_fact", "only memory", 0.5, actor="user")
    assert store.purge_all() == 1
    assert store.purge_all(actor="user") == 0
    db.close()


# -- M18 ----------------------------------------------------------------------

def test_m18_partial_unique_index_installed():
    db = Database()
    row = db.query_one(
        "SELECT sql FROM sqlite_master WHERE type = 'index'"
        " AND name = 'idx_memories_active_hash_kind'")
    assert row is not None
    assert "UNIQUE" in row["sql"].upper()
    assert "status = 'active'" in row["sql"]
    # Schema version unchanged: index installs idempotently at open.
    assert db.schema_version() == 6
    db.close()


def test_m18_index_blocks_duplicate_active_but_allows_inactive():
    db = Database()
    store = MemoryStore(db)
    store.add("fact", "user_fact", "same content", 0.5, actor="user")
    digest = content_hash("same content")
    insert = (
        "INSERT INTO memories(kind, origin, content, importance,"
        " content_hash, status, created_at, updated_at)"
        " VALUES('fact', 'user_fact', 'same content', 0.5, ?, ?, ?, ?)")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(insert, (digest, "active", OLD, OLD))
    # Deleted/superseded copies of the same content stay allowed, as
    # does the same content under a different kind.
    db.execute(insert, (digest, "deleted", OLD, OLD))
    db.execute(insert, (digest, "superseded", OLD, OLD))
    db.execute(
        "INSERT INTO memories(kind, origin, content, importance,"
        " content_hash, status, created_at, updated_at)"
        " VALUES('preference', 'user_fact', 'same content', 0.5, ?,"
        " 'active', ?, ?)", (digest, OLD, OLD))
    db.close()


def test_m18_concurrent_adds_across_connections_dedupe(tmp_path):
    path = str(tmp_path / "m.db")
    stores = [MemoryStore(Database(path)), MemoryStore(Database(path))]
    barrier = threading.Barrier(8)
    results, errors = [], []

    def add_one(i):
        try:
            barrier.wait(timeout=10)
            results.append(stores[i % 2].add(
                "fact", "user_fact", "concurrent duplicate", 0.5,
                actor="user"))
        except Exception as exc:  # noqa: BLE001 - collected for assert
            errors.append(exc)

    threads = [threading.Thread(target=add_one, args=(i,))
               for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert len(set(results)) == 1
    rows = stores[0].db.query(
        "SELECT id FROM memories WHERE status = 'active'")
    assert len(rows) == 1 and rows[0]["id"] == results[0]
    for store in stores:
        store.db.close()


def test_m18_add_rolls_back_insert_if_audit_log_fails(monkeypatch):
    db = Database()
    store = MemoryStore(db)

    def boom(*args, **kwargs):
        raise RuntimeError("audit log unavailable")

    monkeypatch.setattr(store, "_log", boom)
    with pytest.raises(RuntimeError):
        store.add("fact", "user_fact", "quarantine me", 0.5,
                  actor="user", pending_review=True)
    # Insert and audit entry are one transaction: no orphan row.
    assert db.query_one("SELECT COUNT(*) AS n FROM memories")["n"] == 0
    db.close()


def test_m18_legacy_duplicate_actives_do_not_brick_open(tmp_path):
    path = str(tmp_path / "legacy.db")
    db = Database(path)
    store = MemoryStore(db)
    store.add("fact", "user_fact", "legacy dup", 0.5, actor="user")
    # Simulate a pre-index database that already has duplicate actives.
    db.execute("DROP INDEX idx_memories_active_hash_kind")
    db.execute(
        "INSERT INTO memories(kind, origin, content, importance,"
        " content_hash, status, created_at, updated_at)"
        " VALUES('fact', 'user_fact', 'legacy dup', 0.5, ?, 'active',"
        " ?, ?)", (content_hash("legacy dup"), OLD, OLD))
    db.close()
    # Reopen: warns and continues, rows preserved, index absent.
    db = Database(path)
    assert db.query_one(
        "SELECT COUNT(*) AS n FROM memories WHERE status = 'active'"
    )["n"] == 2
    assert db.query_one(
        "SELECT 1 AS x FROM sqlite_master WHERE type = 'index'"
        " AND name = 'idx_memories_active_hash_kind'") is None
    # Once duplicates are resolved, the index installs on next open.
    db.execute(
        "DELETE FROM memories WHERE id ="
        " (SELECT MAX(id) FROM memories)")
    db.close()
    db = Database(path)
    assert db.query_one(
        "SELECT 1 AS x FROM sqlite_master WHERE type = 'index'"
        " AND name = 'idx_memories_active_hash_kind'") is not None
    db.close()


def test_m18_correct_and_approve_collisions_raise_memory_error():
    db = Database()
    store = MemoryStore(db)
    first = store.add("fact", "user_fact", "alpha content", 0.5,
                      actor="user")
    second = store.add("fact", "user_fact", "beta content", 0.5,
                       actor="user")
    # Correcting an active row onto another active row's content must
    # fail cleanly (MemoryError, original untouched), not raw sqlite.
    with pytest.raises(MemoryError):
        store.correct(second, "alpha content", actor="user")
    assert store.get(second)["content"] == "beta content"
    # A quarantined candidate corrected onto active content may exist
    # quarantined, but approving it must not create a second live copy.
    candidate = store.add("fact", "user_fact", "gamma content", 0.5,
                          actor="user", pending_review=True)
    store.correct(candidate, "alpha content", actor="user")
    with pytest.raises(MemoryError):
        store.approve_pending(candidate, actor="user")
    assert store.is_quarantined(store.get(candidate))
    assert store.get(first)["status"] == "active"
    db.close()


def test_m18_concurrent_flag_contradiction_dedupes():
    db = Database()
    store = MemoryStore(db)
    existing = store.add("fact", "user_fact", "existing claim", 0.5,
                         actor="user")
    candidate = store.add("fact", "user_fact", "candidate claim", 0.5,
                          actor="user")
    barrier = threading.Barrier(6)
    results, errors = [], []

    def flag_one():
        try:
            barrier.wait(timeout=10)
            results.append(store.flag_contradiction(existing, candidate))
        except Exception as exc:  # noqa: BLE001 - collected for assert
            errors.append(exc)

    threads = [threading.Thread(target=flag_one) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert len(set(results)) == 1
    assert db.query_one(
        "SELECT COUNT(*) AS n FROM memory_contradictions"
        " WHERE status = 'pending'")["n"] == 1
    db.close()


# -- M19 ----------------------------------------------------------------------

def _seed_messages(db):
    db.execute(
        "INSERT INTO conversations(id, title, created_at, updated_at)"
        " VALUES('c1', 't', ?, ?)", (OLD, OLD))
    old_msg = db.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at)"
        " VALUES('c1', 'user', 'old', ?)", (OLD,)).lastrowid
    new_msg = db.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at)"
        " VALUES('c1', 'user', 'new', ?)", (NEW,)).lastrowid
    for msg in (old_msg, new_msg):
        db.execute(
            "INSERT INTO message_feedback(message_id, rating, created_at)"
            " VALUES(?, 1, ?)", (msg, OLD))
    db.execute(
        "INSERT INTO decision_log(actor, action, created_at)"
        " VALUES('a', 'x', ?)", (OLD,))
    return old_msg, new_msg


def test_m19_prune_retention_with_feedback():
    db = Database()
    _old_msg, new_msg = _seed_messages(db)
    counts = db.prune_retention(90, include_messages=True)
    assert counts["messages"] == 1
    assert counts["message_feedback"] == 1
    # Unrelated pruning in the same transaction still applied.
    assert counts["decision_log"] == 1
    # New message and its feedback survive.
    assert [r["id"] for r in db.query("SELECT id FROM messages")] == [new_msg]
    assert [r["message_id"] for r in
            db.query("SELECT message_id FROM message_feedback")] == [new_msg]
    db.close()


def test_m19_prune_without_include_messages_keeps_feedback():
    db = Database()
    _seed_messages(db)
    counts = db.prune_retention(90)
    assert "messages" not in counts
    assert db.query_one("SELECT COUNT(*) AS n FROM messages")["n"] == 2
    assert db.query_one(
        "SELECT COUNT(*) AS n FROM message_feedback")["n"] == 2
    db.close()
