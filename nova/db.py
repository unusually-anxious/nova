"""SQLite persistence: WAL connections, versioned schema, FTS5 indexes.

All durable state (conversations, memories, goals, tasks, the operations
registry, decisions, usage) lives here so state survives process kills.
Schema evolves through interruption-safe, transactional migrations with
integrity checks, pre-migration backups and rollback (v1.1).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations(
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  summary TEXT,
  title TEXT,
  updated_at TEXT,
  pinned INTEGER NOT NULL DEFAULT 0,
  archived INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY,
  conversation_id TEXT NOT NULL REFERENCES conversations(id),
  role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
  content TEXT NOT NULL,
  emotion TEXT,
  created_at TEXT NOT NULL,
  pinned INTEGER NOT NULL DEFAULT 0,
  meta TEXT
);
CREATE TABLE IF NOT EXISTS proactive_cards(
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  body TEXT NOT NULL DEFAULT '',
  ref TEXT,
  status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','acked','dismissed')),
  created_at TEXT NOT NULL,
  acked_at TEXT
);
CREATE TABLE IF NOT EXISTS message_feedback(
  message_id INTEGER PRIMARY KEY REFERENCES messages(id),
  rating INTEGER NOT NULL CHECK(rating IN (-1, 1)),
  note TEXT,
  created_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  content, content='messages', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content)
  VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content)
  VALUES ('delete', old.id, old.content);
  INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK(kind IN ('fact','preference','episode','semantic')),
  origin TEXT NOT NULL CHECK(origin IN (
    'user_fact','confirmed_fact','agent_observation','agent_interpretation','assumption')),
  content TEXT NOT NULL,
  importance REAL NOT NULL CHECK(importance >= 0 AND importance <= 1),
  confidence REAL NOT NULL DEFAULT 1.0,
  evidence TEXT,
  conversation_id TEXT,
  status TEXT NOT NULL DEFAULT 'active'
    CHECK(status IN ('active','superseded','deleted')),
  superseded_by INTEGER,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  content, content='memories', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories
WHEN new.status = 'active' BEGIN
  INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF content, status ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content)
  SELECT 'delete', old.id, old.content WHERE old.status = 'active';
  INSERT INTO memories_fts(rowid, content)
  SELECT new.id, new.content WHERE new.status = 'active';
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content)
  SELECT 'delete', old.id, old.content WHERE old.status = 'active';
END;
CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);

CREATE TABLE IF NOT EXISTS preferences(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 0.2 CHECK(confidence >= 0 AND confidence <= 1),
  source TEXT NOT NULL CHECK(source IN ('explicit','implicit')),
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS goals(
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'proposed'
    CHECK(status IN ('proposed','active','plan_review','planned','done','abandoned')),
  priority REAL NOT NULL DEFAULT 0.5 CHECK(priority >= 0 AND priority <= 1),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks(
  id TEXT PRIMARY KEY,
  goal_id TEXT REFERENCES goals(id),
  description TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK(status IN ('pending','queued','running','done','failed','blocked','need_user_input')),
  attempts INTEGER NOT NULL DEFAULT 0,
  score REAL,
  result TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

CREATE TABLE IF NOT EXISTS operations(
  id TEXT PRIMARY KEY,
  intent_id TEXT NOT NULL,
  tool_name TEXT NOT NULL,
  args_json TEXT NOT NULL,
  idempotency_key TEXT NOT NULL UNIQUE,
  state TEXT NOT NULL DEFAULT 'running'
    CHECK(state IN ('running','awaiting_approval','done','failed','needs_review')),
  outcome TEXT,
  risk_class TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_operations_state ON operations(state);
CREATE INDEX IF NOT EXISTS idx_operations_intent ON operations(intent_id);

CREATE TABLE IF NOT EXISTS proposals(
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL CHECK(type IN ('goal','curiosity','trait_change','workflow')),
  content TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK(status IN ('pending','accepted','declined')),
  created_at TEXT NOT NULL,
  decided_at TEXT,
  decision TEXT
);

CREATE TABLE IF NOT EXISTS reminders(
  id TEXT PRIMARY KEY,
  message TEXT NOT NULL,
  due_at TEXT NOT NULL,
  repeat_seconds REAL,
  status TEXT NOT NULL DEFAULT 'scheduled'
    CHECK(status IN ('scheduled','fired','cancelled')),
  last_fired_at TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(due_at);

CREATE TABLE IF NOT EXISTS decision_log(
  id INTEGER PRIMARY KEY,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decision_log_time ON decision_log(created_at);

CREATE TABLE IF NOT EXISTS goal_traces(
  id INTEGER PRIMARY KEY,
  goal_id TEXT NOT NULL REFERENCES goals(id),
  kind TEXT NOT NULL,
  detail_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_goal_traces_goal ON goal_traces(goal_id, id);

CREATE TABLE IF NOT EXISTS usage_log(
  id INTEGER PRIMARY KEY,
  model TEXT NOT NULL,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  ok INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_permissions(
  tool_name TEXT PRIMARY KEY,
  allowed INTEGER NOT NULL DEFAULT 0,
  risk_class TEXT NOT NULL DEFAULT 'medium'
    CHECK(risk_class IN ('low','medium','sensitive')),
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interests(
  topic TEXT PRIMARY KEY,
  score REAL NOT NULL DEFAULT 0.5 CHECK(score >= 0 AND score <= 1),
  muted INTEGER NOT NULL DEFAULT 0,
  decline_count INTEGER NOT NULL DEFAULT 0,
  declined_until TEXT,
  last_reinforced TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0
);
"""


SCHEMA_VERSION = 6


class MigrationError(RuntimeError):
    pass


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_column(conn: sqlite3.Connection, table: str, ddl: str, name: str) -> None:
    if name not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Additive v2 migration; preserves every existing row.

    - tasks: structured tool call (tool_name/tool_args_json), 'cancelled' state
    - operations: actor/source/cancellation tracking, 'cancelled'/'interrupted'
    - memories: content_hash (dedupe), contradiction review queue table
    - consolidation watermark table, daily model-budget counters table
    - usage_log: total_tokens/estimated/request_id (separate budgets)
    - sessions: absolute expiry cap
    - memories FTS: only active memories are indexed
    """
    # -- tasks (rebuild for expanded status CHECK) -------------------------
    _add_column(conn, "tasks", "tool_name TEXT", "tool_name")
    _add_column(conn, "tasks", "tool_args_json TEXT NOT NULL DEFAULT '{}'",
                "tool_args_json")
    conn.execute(
        """
        CREATE TABLE tasks_new(
          id TEXT PRIMARY KEY,
          goal_id TEXT REFERENCES goals(id),
          description TEXT NOT NULL,
          tool_name TEXT,
          tool_args_json TEXT NOT NULL DEFAULT '{}',
          status TEXT NOT NULL DEFAULT 'pending'
            CHECK(status IN ('pending','queued','running','done','failed',
                             'blocked','need_user_input','cancelled')),
          attempts INTEGER NOT NULL DEFAULT 0,
          score REAL,
          result TEXT,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO tasks_new(id, goal_id, description, tool_name, tool_args_json,"
        " status, attempts, score, result, created_at, updated_at)"
        " SELECT id, goal_id, description, tool_name, tool_args_json, status,"
        " attempts, score, result, created_at, updated_at FROM tasks"
    )
    conn.execute("DROP TABLE tasks")
    conn.execute("ALTER TABLE tasks_new RENAME TO tasks")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status)")

    # -- operations (rebuild for expanded state CHECK) ----------------------
    for ddl, name in (
        ("actor TEXT NOT NULL DEFAULT 'agent'", "actor"),
        ("source TEXT", "source"),
        ("cancel_requested INTEGER NOT NULL DEFAULT 0", "cancel_requested"),
        ("effect_state TEXT NOT NULL DEFAULT 'unknown'", "effect_state"),
    ):
        _add_column(conn, "operations", ddl, name)
    conn.execute(
        """
        CREATE TABLE operations_new(
          id TEXT PRIMARY KEY,
          intent_id TEXT NOT NULL,
          tool_name TEXT NOT NULL,
          args_json TEXT NOT NULL,
          idempotency_key TEXT NOT NULL UNIQUE,
          state TEXT NOT NULL DEFAULT 'running'
            CHECK(state IN ('running','awaiting_approval','done','failed',
                            'needs_review','cancelled','interrupted')),
          outcome TEXT,
          risk_class TEXT NOT NULL,
          actor TEXT NOT NULL DEFAULT 'agent',
          source TEXT,
          cancel_requested INTEGER NOT NULL DEFAULT 0,
          effect_state TEXT NOT NULL DEFAULT 'unknown'
            CHECK(effect_state IN ('unknown','none','may_have_occurred','confirmed')),
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO operations_new(id, intent_id, tool_name, args_json,"
        " idempotency_key, state, outcome, risk_class, actor, source,"
        " cancel_requested, effect_state, created_at, updated_at)"
        " SELECT id, intent_id, tool_name, args_json, idempotency_key, state,"
        " outcome, risk_class, actor, source, cancel_requested, effect_state,"
        " created_at, updated_at FROM operations"
    )
    conn.execute("DROP TABLE operations")
    conn.execute("ALTER TABLE operations_new RENAME TO operations")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_operations_state ON operations(state)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_operations_intent ON operations(intent_id)")

    # -- memories: content hash + backfill ----------------------------------
    _add_column(conn, "memories", "content_hash TEXT", "content_hash")
    rows = conn.execute("SELECT id, content FROM memories").fetchall()
    for row in rows:
        digest = hashlib.sha256(
            " ".join(str(row[1]).lower().split()).encode("utf-8")).hexdigest()
        conn.execute("UPDATE memories SET content_hash = ? WHERE id = ?",
                     (digest, row[0]))
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories(content_hash, status)")

    # -- contradiction review queue (no cosine auto-supersede) ---------------
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_contradictions(
          id INTEGER PRIMARY KEY,
          existing_memory_id INTEGER NOT NULL REFERENCES memories(id),
          candidate_memory_id INTEGER REFERENCES memories(id),
          candidate_content TEXT,
          candidate_origin TEXT,
          evidence TEXT,
          similarity REAL,
          status TEXT NOT NULL DEFAULT 'pending'
            CHECK(status IN ('pending','accepted','rejected')),
          created_at TEXT NOT NULL,
          decided_at TEXT
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_contradictions_status"
        " ON memory_contradictions(status)")

    # -- consolidation watermark ---------------------------------------------
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS consolidation_state(
          conversation_id TEXT PRIMARY KEY,
          last_message_id INTEGER NOT NULL DEFAULT 0,
          updated_at TEXT NOT NULL
        )
        """
    )

    # -- usage / budgets -------------------------------------------------------
    _add_column(conn, "usage_log", "total_tokens INTEGER", "total_tokens")
    _add_column(conn, "usage_log", "estimated INTEGER NOT NULL DEFAULT 0", "estimated")
    _add_column(conn, "usage_log", "request_id TEXT", "request_id")
    conn.execute(
        "UPDATE usage_log SET total_tokens = COALESCE(prompt_tokens,0)"
        " + COALESCE(completion_tokens,0) WHERE total_tokens IS NULL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS model_budget_day(
          day TEXT PRIMARY KEY,
          total_requests INTEGER NOT NULL DEFAULT 0,
          successful_requests INTEGER NOT NULL DEFAULT 0,
          total_tokens INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    # Seed today's counters from any pre-existing usage rows for that day so
    # upgrading mid-day cannot reset the budget.
    conn.execute(
        "INSERT INTO model_budget_day(day, total_requests, successful_requests,"
        " total_tokens)"
        " SELECT substr(created_at,1,10), COUNT(*), COALESCE(SUM(ok),0),"
        " COALESCE(SUM(total_tokens),0) FROM usage_log"
        " GROUP BY substr(created_at,1,10)"
        " ON CONFLICT(day) DO NOTHING"
    )

    # -- sessions: absolute cap ------------------------------------------------
    _add_column(conn, "sessions", "absolute_expires_at TEXT", "absolute_expires_at")
    conn.execute(
        "UPDATE sessions SET absolute_expires_at = expires_at"
        " WHERE absolute_expires_at IS NULL")

    # -- memories FTS: index active rows only ----------------------------------
    _install_memory_fts_triggers(conn)
    conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('delete-all')")
    conn.execute(
        "INSERT INTO memories_fts(rowid, content)"
        " SELECT id, content FROM memories WHERE status = 'active'")


def _install_memory_fts_triggers(conn: sqlite3.Connection) -> None:
    """FTS index holds active memories only.

    The delete-from-index must only run for rows that were actually
    indexed (previously active); issuing an FTS5 'delete' for a
    non-indexed row corrupts the index (database disk image malformed).
    """
    conn.execute("DROP TRIGGER IF EXISTS memories_ai")
    conn.execute(
        "CREATE TRIGGER memories_ai AFTER INSERT ON memories "
        "WHEN new.status = 'active' BEGIN "
        "INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content); "
        "END")
    conn.execute("DROP TRIGGER IF EXISTS memories_au")
    conn.execute("DROP TRIGGER IF EXISTS memories_ad")
    conn.execute(
        """
        CREATE TRIGGER memories_au AFTER UPDATE OF content, status ON memories BEGIN
          INSERT INTO memories_fts(memories_fts, rowid, content)
          SELECT 'delete', old.id, old.content WHERE old.status = 'active';
          INSERT INTO memories_fts(rowid, content)
          SELECT new.id, new.content WHERE new.status = 'active';
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN
          INSERT INTO memories_fts(memories_fts, rowid, content)
          SELECT 'delete', old.id, old.content WHERE old.status = 'active';
        END
        """
    )


def _migrate_v2_to_v3(conn: sqlite3.Connection) -> None:
    """Chat features: titles, pinned messages, feedback. Additive."""
    _add_column(conn, "conversations", "title TEXT", "title")
    _add_column(conn, "conversations", "updated_at TEXT", "updated_at")
    _add_column(conn, "messages",
                "pinned INTEGER NOT NULL DEFAULT 0", "pinned")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS message_feedback("
        " message_id INTEGER PRIMARY KEY REFERENCES messages(id),"
        " rating INTEGER NOT NULL CHECK(rating IN (-1, 1)),"
        " note TEXT, created_at TEXT NOT NULL)")


def _migrate_v3_to_v4(conn: sqlite3.Connection) -> None:
    """Agent-chat round 2: conversation pin/archive, message meta
    (telemetry/tool traces/memory pills), proactive cards. Additive."""
    _add_column(conn, "conversations",
                "pinned INTEGER NOT NULL DEFAULT 0", "pinned")
    _add_column(conn, "conversations",
                "archived INTEGER NOT NULL DEFAULT 0", "archived")
    _add_column(conn, "messages", "meta TEXT", "meta")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS proactive_cards("
        " id INTEGER PRIMARY KEY, kind TEXT NOT NULL,"
        " title TEXT NOT NULL, body TEXT NOT NULL DEFAULT '', ref TEXT,"
        " status TEXT NOT NULL DEFAULT 'pending'"
        " CHECK(status IN ('pending','acked','dismissed')),"
        " created_at TEXT NOT NULL, acked_at TEXT)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_proactive_status"
        " ON proactive_cards(status, id)")


def _migrate_v4_to_v5(conn: sqlite3.Connection) -> None:
    """Keep messages FTS in sync when content is edited (edit-and-resend)."""
    conn.execute("DROP TRIGGER IF EXISTS messages_au")
    conn.execute(
        """
        CREATE TRIGGER messages_au AFTER UPDATE OF content ON messages BEGIN
          INSERT INTO messages_fts(messages_fts, rowid, content)
          VALUES ('delete', old.id, old.content);
          INSERT INTO messages_fts(rowid, content)
          VALUES (new.id, new.content);
        END
        """
    )
    conn.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")


def _migrate_v5_to_v6(conn: sqlite3.Connection) -> None:
    """Plan-approval state + replayable autonomy traces. Additive.

    goals gains 'plan_review' (planned steps await user approval before
    any execution); goal_traces persists planner prompt, raw plan, step
    results and replans per goal (secret-scrubbed at write time).
    """
    conn.execute(
        """
        CREATE TABLE goals_new(
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL,
          description TEXT NOT NULL DEFAULT '',
          status TEXT NOT NULL DEFAULT 'proposed'
            CHECK(status IN ('proposed','active','plan_review','planned',
                             'done','abandoned')),
          priority REAL NOT NULL DEFAULT 0.5 CHECK(priority >= 0 AND priority <= 1),
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        )
        """)
    conn.execute(
        "INSERT INTO goals_new(id, title, description, status, priority,"
        " created_at, updated_at)"
        " SELECT id, title, description, status, priority, created_at,"
        " updated_at FROM goals")
    conn.execute("DROP TABLE goals")
    conn.execute("ALTER TABLE goals_new RENAME TO goals")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS goal_traces("
        " id INTEGER PRIMARY KEY,"
        " goal_id TEXT NOT NULL REFERENCES goals(id),"
        " kind TEXT NOT NULL,"
        " detail_json TEXT NOT NULL DEFAULT '{}',"
        " created_at TEXT NOT NULL)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_goal_traces_goal"
        " ON goal_traces(goal_id, id)")


_MIGRATIONS = {2: _migrate_v1_to_v2, 3: _migrate_v2_to_v3,
               4: _migrate_v3_to_v4, 5: _migrate_v4_to_v5,
               6: _migrate_v5_to_v6}


class Database:
    """Single-connection SQLite wrapper for a single-user, on-device agent.

    Migrations are interruption-safe (v1.1): each version step runs in one
    transaction, integrity is checked before and after, a file backup is
    taken before migrating a file-backed database, an in-progress marker
    lets the next startup detect and recover from an interrupted migration,
    and a failed step rolls back leaving the previous version intact.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            if Path(self.path).is_symlink():
                raise MigrationError(
                    f"refusing to open database through symlink {self.path}")
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            if Path(self.path).parent.is_symlink():
                raise MigrationError(
                    "refusing database in symlinked directory "
                    f"{Path(self.path).parent}")
        self._lock = threading.RLock()
        self._tx_depth = 0
        try:
            self._conn = sqlite3.connect(self.path,
                                         check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = FULL")
            self._conn.isolation_level = None  # explicit tx control
            self.migrate()
        except MigrationError:
            self._close_quietly()
            raise
        except sqlite3.Error as exc:
            # Corrupt/truncated/non-database file: domain error with
            # the path, never a raw sqlite3 error to callers.
            self._close_quietly()
            raise MigrationError(
                "database %r is corrupt or unreadable: %s"
                % (self.path, exc)) from exc
        finally:
            self._secure_file_permissions()

    def _close_quietly(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def _secure_file_permissions(self) -> None:
        if self.path == ":memory:":
            return
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{self.path}{suffix}")
            try:
                if candidate.exists() and not candidate.is_symlink():
                    os.chmod(candidate, 0o600)
            except OSError:
                logger.warning("could not chmod %s to 0600", candidate)

    # -- integrity / backup --------------------------------------------------

    def integrity_check(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA integrity_check").fetchone()
            return str(row[0]) if row else "unknown"

    def foreign_key_check(self) -> list:
        with self._lock:
            return self._conn.execute("PRAGMA foreign_key_check").fetchall()

    def backup_to(self, dest: str | Path) -> Path:
        dest = Path(dest)
        if dest.is_symlink() or dest.parent.is_symlink():
            raise MigrationError(f"refusing backup through symlink {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            # Pre-create 0600 so there is no umask window.
            fd = os.open(str(dest), os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
            os.chmod(dest, 0o600)
            target = sqlite3.connect(str(dest))
            try:
                self._conn.backup(target)
            finally:
                target.close()
            os.chmod(dest, 0o600)
        return dest

    def schema_version(self) -> int:
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            if not exists:
                return 0
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if not row:
                return 1
            try:
                version = int(str(row[0]).strip())
            except (TypeError, ValueError) as exc:
                raise MigrationError(
                    f"corrupt schema_version {row[0]!r}; refusing to open "
                    "(restore from backup or repair meta manually)") from exc
            if version < 0:
                raise MigrationError(f"corrupt schema_version {version}")
            return version

    # -- migrations ------------------------------------------------------------

    def migrate(self) -> None:
        with self._lock:
            # Refuse newer/corrupt DBs BEFORE any mutating DDL (B12).
            has_meta = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            if has_meta:
                existing = self.schema_version()
                if existing > SCHEMA_VERSION:
                    raise MigrationError(
                        f"database schema v{existing} is newer than supported "
                        f"v{SCHEMA_VERSION}; refusing to open (no downgrade)")
            # Base schema (idempotent) gives fresh DBs the v1 shape, then the
            # same versioned steps upgrade them — one code path for all.
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version','1') "
                "ON CONFLICT(key) DO NOTHING"
            )
            current = self.schema_version()
            if current > SCHEMA_VERSION:
                raise MigrationError(
                    f"database schema v{current} is newer than supported "
                    f"v{SCHEMA_VERSION}; refusing to open (no downgrade)")
            # Recovery: a leftover in-progress marker means a previous
            # migration was interrupted. The step transaction either
            # committed (version advanced) or rolled back (version intact);
            # verify integrity, then clear/retry below.
            marker = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'migration_in_progress'"
            ).fetchone()
            if marker is not None:
                status = self.integrity_check()
                if status != "ok":
                    raise MigrationError(
                        f"interrupted migration left database failing integrity "
                        f"check: {status}; restore from backup")
                logger.warning(
                    "recovered from interrupted migration to v%s "
                    "(schema at v%s, integrity ok); resuming",
                    marker[0], current)
                self._conn.execute(
                    "DELETE FROM meta WHERE key = 'migration_in_progress'")
            while current < SCHEMA_VERSION:
                target = current + 1
                self._apply_migration(target)
                current = target
            self._install_memory_dedupe_index()
            _install_memory_fts_triggers(self._conn)
            self._repair_memory_fts()

    def _install_memory_dedupe_index(self) -> None:
        """Partial unique index: at most one ACTIVE memory per
        (content_hash, kind) — the invariant MemoryStore.add() dedupes
        on. Quarantined/deleted/superseded copies stay allowed.

        Idempotent and installed on every open after migrations, so no
        schema-version bump: content_hash only exists from v2, hence
        this cannot live in the base _SCHEMA (which runs pre-migration
        on fresh databases). If legacy duplicate active rows already
        exist, creation fails; warn and continue without the index
        rather than bricking open or silently deleting memories —
        add()'s transaction still serialises dedupe, and the index
        installs on a later open once duplicates are resolved.
        """
        try:
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS"
                " idx_memories_active_hash_kind"
                " ON memories(content_hash, kind)"
                " WHERE status = 'active'")
        except sqlite3.IntegrityError:
            logger.warning(
                "duplicate active memories exist; dedupe unique index "
                "not installed (resolve the duplicates and it will "
                "install on next open)")

    def _repair_memory_fts(self) -> None:
        """Purge stale FTS entries (non-active/missing rows) if present."""
        try:
            stale = self._conn.execute(
                "SELECT COUNT(*) FROM memories_fts f WHERE NOT EXISTS "
                "(SELECT 1 FROM memories m WHERE m.id = f.rowid "
                "AND m.status = 'active')").fetchone()[0]
            missing = self._conn.execute(
                "SELECT COUNT(*) FROM memories m WHERE m.status = 'active' "
                "AND NOT EXISTS (SELECT 1 FROM memories_fts f "
                "WHERE f.rowid = m.id)").fetchone()[0]
        except sqlite3.Error:
            return
        if stale or missing:
            logger.warning("repairing memories FTS: %d stale, %d missing",
                           stale, missing)
            self._conn.execute(
                "INSERT INTO memories_fts(memories_fts) VALUES ('delete-all')")
            self._conn.execute(
                "INSERT INTO memories_fts(rowid, content) "
                "SELECT id, content FROM memories WHERE status = 'active'")

    def _apply_migration(self, target: int) -> None:
        step = _MIGRATIONS.get(target)
        if step is None:
            raise MigrationError(f"no migration defined to schema v{target}")
        status = self.integrity_check()
        if status != "ok":
            raise MigrationError(
                f"refusing to migrate to v{target}: integrity check: {status}")
        if self.path != ":memory:":
            # Always refresh (single bounded backup file, 0600): a stale
            # .bak from an earlier attempt must never be the restore point.
            backup = Path(f"{self.path}.pre-v{target}.bak")
            tmp_backup = Path(f"{backup}.tmp-{os.getpid()}")
            self.backup_to(tmp_backup)
            os.replace(tmp_backup, backup)
            os.chmod(backup, 0o600)
            logger.info("pre-migration backup refreshed at %s", backup)
        # Marker committed separately so an interruption is detectable even
        # though the step itself is transactional.
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES('migration_in_progress', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(target),),
        )
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Table rebuilds need FK enforcement off inside the tx.
                self._conn.execute("PRAGMA defer_foreign_keys = ON")
                step(self._conn)
                self._conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'schema_version'",
                    (str(target),),
                )
                self._conn.execute(
                    "DELETE FROM meta WHERE key = 'migration_in_progress'")
                # Verify BEFORE commit so failure rolls back with the
                # version un-advanced (B12).
                status = self.integrity_check()
                fk = self.foreign_key_check()
                if status != "ok" or fk:
                    raise MigrationError(
                        f"migration to v{target} failed pre-commit check "
                        f"(integrity={status}, fk_violations={len(fk)}); "
                        "rolled back")
                self._conn.execute("COMMIT")
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
        except BaseException as exc:
            # Rollback left the previous version intact; clear the marker so
            # the next startup retries cleanly instead of looping on it.
            try:
                self._conn.execute(
                    "DELETE FROM meta WHERE key = 'migration_in_progress'")
            except sqlite3.Error:
                pass
            if isinstance(exc, MigrationError):
                raise
            raise MigrationError(
                f"migration to schema v{target} failed and was rolled back: {exc}"
            ) from exc
        status = self.integrity_check()
        fk = self.foreign_key_check()
        if status != "ok" or fk:
            raise MigrationError(
                f"post-migration check failed (integrity={status}, "
                f"foreign_key_violations={len(fk)}); restore from backup")

    def prune_retention(self, retention_days: int = 90, *,
                        include_messages: bool = False,
                        now: _dt.datetime | None = None) -> dict:
        """Bounded retention for logs/sessions/ops (B14). Opt-in caller.

        Deletes only: expired/revoked sessions, decision_log/usage_log
        older than retention_days, decided proposals, terminal operations
        (args/outcome first redacted at 30 days, rows deleted at
        retention_days). Memories are NEVER touched here. Messages only
        when include_messages is explicitly True.
        """
        if isinstance(retention_days, bool) or int(retention_days) < 1:
            raise ValueError("retention_days must be >= 1")
        now = now or _dt.datetime.now(_dt.timezone.utc)
        cutoff = (now - _dt.timedelta(days=int(retention_days))).isoformat(
            timespec="seconds")
        redact_cutoff = (now - _dt.timedelta(days=30)).isoformat(
            timespec="seconds")
        counts: dict[str, int] = {}
        with self.tx():
            counts["operations_redacted"] = self._conn.execute(
                "UPDATE operations SET args_json = '{}', outcome = NULL "
                "WHERE state IN ('done','failed','cancelled') "
                "AND updated_at < ? AND args_json != '{}'",
                (redact_cutoff,)).rowcount
            for name, sql, params in (
                ("sessions", "DELETE FROM sessions WHERE revoked = 1 "
                             "OR expires_at < ?", (cutoff,)),
                ("decision_log", "DELETE FROM decision_log WHERE created_at < ?",
                 (cutoff,)),
                ("usage_log", "DELETE FROM usage_log WHERE created_at < ?",
                 (cutoff,)),
                ("proposals", "DELETE FROM proposals WHERE status != 'pending' "
                              "AND COALESCE(decided_at, created_at) < ?",
                 (cutoff,)),
                ("operations", "DELETE FROM operations WHERE state IN "
                               "('done','failed','cancelled') "
                               "AND updated_at < ?", (cutoff,)),
            ):
                try:
                    counts[name] = self._conn.execute(sql, params).rowcount
                except sqlite3.Error as exc:
                    logger.warning("retention prune %s skipped: %s", name, exc)
                    counts[name] = 0
            if include_messages:
                # message_feedback references messages(id) with no
                # ON DELETE CASCADE and FKs are on: delete feedback
                # for the cutoff set first, in this same transaction,
                # or one feedback row aborts the whole prune.
                counts["message_feedback"] = self._conn.execute(
                    "DELETE FROM message_feedback WHERE message_id IN"
                    " (SELECT id FROM messages WHERE created_at < ?)",
                    (cutoff,)).rowcount
                counts["messages"] = self._conn.execute(
                    "DELETE FROM messages WHERE created_at < ?",
                    (cutoff,)).rowcount
        logger.info("retention prune (days=%s): %s", retention_days, counts)
        return counts

    # -- transactions ------------------------------------------------------------

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the database lock across a read-modify-write sequence.

        Re-entrant for the holding thread (RLock), so callers may use
        execute/query/tx inside. Other threads using this Database block
        until the sequence finishes, making e.g. reload-then-persist of
        a settings blob atomic against concurrent writers.
        """
        with self._lock:
            yield

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Durable, re-entrant transaction (savepoints for nesting).

        Outermost: BEGIN IMMEDIATE / COMMIT / ROLLBACK. Nested calls use
        SAVEPOINTs so multi-statement invariants compose. A failed COMMIT
        rolls back instead of poisoning the connection.
        """
        with self._lock:
            depth = self._tx_depth
            if depth == 0:
                self._conn.execute("BEGIN IMMEDIATE")
            else:
                self._conn.execute(f"SAVEPOINT nova_tx_{depth}")
            self._tx_depth = depth + 1
            try:
                yield self._conn
            except BaseException:
                self._tx_depth = depth
                try:
                    if depth == 0:
                        self._conn.execute("ROLLBACK")
                    else:
                        self._conn.execute(f"ROLLBACK TO nova_tx_{depth}")
                        self._conn.execute(f"RELEASE nova_tx_{depth}")
                except sqlite3.Error:
                    pass
                raise
            self._tx_depth = depth
            try:
                if depth == 0:
                    self._conn.execute("COMMIT")
                else:
                    self._conn.execute(f"RELEASE nova_tx_{depth}")
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_one(self, sql: str, params: tuple | list = ()) -> dict | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- settings ---------------------------------------------------------

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.query_one("SELECT value FROM settings WHERE key = ?", (key,))
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
