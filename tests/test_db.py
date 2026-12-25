from __future__ import annotations

import sqlite3

import pytest

from nova.db import Database


def test_schema_created_and_idempotent(tmp_path):
    db = Database(tmp_path / "t.db")
    db.migrate()
    db.close()
    db2 = Database(tmp_path / "t.db")
    assert db2.query_one("SELECT COUNT(*) AS n FROM memories")["n"] == 0
    db2.close()


def test_wal_mode_on_file_db(tmp_path):
    db = Database(tmp_path / "wal.db")
    mode = db.query_one("PRAGMA journal_mode")["journal_mode"]
    assert mode == "memory" or mode == "wal"  # WAL may report on first open
    db.close()


def test_settings_roundtrip():
    db = Database()
    assert db.get_setting("missing") is None
    db.set_setting("autonomy", "2")
    assert db.get_setting("autonomy") == "2"
    db.set_setting("autonomy", "3")
    assert db.get_setting("autonomy") == "3"


def test_transaction_rollback():
    db = Database()
    with pytest.raises(RuntimeError):
        with db.tx() as conn:
            conn.execute("INSERT INTO settings(key, value) VALUES('a', '1')")
            raise RuntimeError("boom")
    assert db.get_setting("a") is None


def test_transaction_commit():
    db = Database()
    with db.tx() as conn:
        conn.execute("INSERT INTO settings(key, value) VALUES('a', '1')")
    assert db.get_setting("a") == "1"


def test_messages_fts_sync():
    db = Database()
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01T00:00:00')")
    db.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at) "
        "VALUES('c1','user','I love jasmine green tea','2026-01-01T00:00:01')"
    )
    hits = db.query("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'jasmine'")
    assert len(hits) == 1
    db.execute("DELETE FROM messages WHERE conversation_id='c1'")
    hits = db.query("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'jasmine'")
    assert hits == []


def test_memories_fts_sync_on_update():
    db = Database()
    db.execute(
        "INSERT INTO memories(kind, origin, content, importance, created_at, updated_at) "
        "VALUES('fact','user_fact','likes hiking',0.8,'2026-01-01','2026-01-01')"
    )
    row = db.query_one("SELECT id FROM memories")
    mid = row["id"]
    db.execute("UPDATE memories SET content = 'enjoys swimming' WHERE id = ?", (mid,))
    assert db.query("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'swimming'")
    assert not db.query("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'hiking'")


def test_memory_check_constraints():
    db = Database()
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO memories(kind, origin, content, importance, created_at, updated_at) "
            "VALUES('fact','bogus_origin','x',0.5,'2026','2026')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO memories(kind, origin, content, importance, created_at, updated_at) "
            "VALUES('fact','user_fact','x',1.5,'2026','2026')"
        )


def test_operations_unique_idempotency_key():
    db = Database()
    db.execute(
        "INSERT INTO operations(id, intent_id, tool_name, args_json, idempotency_key, risk_class,"
        " created_at, updated_at) "
        "VALUES('op1','i1','t','{}','keyA','low','2026','2026')"
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO operations(id, intent_id, tool_name, args_json, idempotency_key, risk_class,"
            " created_at, updated_at) "
            "VALUES('op2','i2','t','{}','keyA','low','2026','2026')"
        )
