"""Durable coding-job store for the v1.2 single-agent coding loop (Phase 3).

Jobs live in their own SQLite database file (separate from NOVA's main
store) so a coding run survives process kills and can be resumed from its
last checkpoint.  Design points:

- WAL journaling, a generous ``busy_timeout``, and ``BEGIN IMMEDIATE``
  write transactions, so several processes/threads can share one store
  and :meth:`JobStore.claim_next` hands each queued job to exactly one
  claimant.  Claims carry a lease (owner fencing token + expiry +
  heartbeat, F-B5): a live lease blocks every other claimant, a stale
  lease (or a legacy unleased active job) is reclaimable exactly once
  and is flagged ``verify_first_recovery`` in its checkpoint so the
  resuming worker re-verifies workspace state before new effects.
  Checkpoint writes are compare-and-swap on ``checkpoint_version``
  and, when a lease owner is supplied, fenced to that owner.
- All SQL is parameterized; job state moves only along the explicit
  :data:`TRANSITIONS` graph (terminal states have no outgoing edges).
- Checkpoints are JSON dicts capped at :data:`CHECKPOINT_MAX_BYTES`.
- Progress is an append-only events table; creation, transitions, claims
  and cancel requests are recorded automatically alongside explicit
  :meth:`JobStore.record_event` calls.
- :meth:`JobStore.export_bundle` writes a redacted evidence bundle
  (``job.json`` + ``events.json``) with secret-looking keys stripped.
- The database file is created/chmodded ``0600`` on a best-effort basis.
"""

from __future__ import annotations

import copy
import json
import math
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

_LOG = logging.getLogger(__name__)

__all__ = [
    "STATES",
    "TERMINAL_STATES",
    "TRANSITIONS",
    "CHECKPOINT_MAX_BYTES",
    "MAX_CHECKPOINT_BYTES",
    "JobError",
    "InvalidTransition",
    "JobNotFound",
    "CheckpointConflict",
    "LeaseLost",
    "DEFAULT_LEASE_SECONDS",
    "Job",
    "JobStore",
    "redact_secrets",
]

#: Every state a coding job can be in, in lifecycle order.
STATES = (
    "queued",
    "understanding",
    "planning",
    "implementing",
    "testing",
    "verifying",
    "debugging",
    "awaiting_approval",
    "escalated",
    "reporting",
    "done",
    "failed",
    "cancelled",
)

#: States with no outgoing transitions.
TERMINAL_STATES = frozenset({"done", "failed", "cancelled"})

# Side exits available to most active (working) states: pause for a human,
# escalate, wrap up early, or die.  ``awaiting_approval`` and ``escalated``
# deliberately have narrower exits (see below).
_SIDE_EXITS = frozenset(
    {"awaiting_approval", "escalated", "reporting", "failed", "cancelled"}
)

#: Allowed state transitions.  Terminal states map to the empty set.
TRANSITIONS: Dict[str, frozenset] = {
    "queued": frozenset(
        {"understanding", "awaiting_approval", "escalated", "failed", "cancelled"}
    ),
    "understanding": frozenset({"planning"}) | _SIDE_EXITS,
    "planning": frozenset({"implementing", "understanding"}) | _SIDE_EXITS,
    "implementing": frozenset({"testing", "debugging", "planning"}) | _SIDE_EXITS,
    "testing": frozenset({"debugging", "implementing", "planning", "verifying"}) | _SIDE_EXITS,
    "verifying": frozenset({"debugging", "implementing", "testing", "planning"}) | _SIDE_EXITS,
    "debugging": frozenset({"implementing", "testing", "planning"}) | _SIDE_EXITS,
    # A human decision resumes work (or ends the job); no silent wrap-up.
    "awaiting_approval": frozenset(
        {"implementing", "testing", "verifying", "debugging", "planning", "cancelled", "failed"}
    ),
    # Escalation is resolved by re-queueing or abandoning the job.
    "escalated": frozenset({"queued", "cancelled", "failed"}),
    "reporting": frozenset({"done", "failed", "cancelled", "escalated"}),
    "done": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}

#: States :meth:`JobStore.recover_interrupted` reports: work was in flight
#: when the process died.  Queued jobs simply wait to be claimed, and
#: awaiting_approval/escalated jobs are parked on a human, so none of
#: those need recovery.
_RECOVERABLE_STATES = (
    "understanding",
    "planning",
    "implementing",
    "testing",
    "verifying",
    "debugging",
    "reporting",
)

#: Maximum serialized size of a checkpoint dict (256 KiB).
CHECKPOINT_MAX_BYTES = 256 * 1024
MAX_CHECKPOINT_BYTES = CHECKPOINT_MAX_BYTES

_BUSY_TIMEOUT_MS = 10_000
_SCHEMA_VERSION = "3"

#: Default job-claim lease length; workers heartbeat well inside it.
DEFAULT_LEASE_SECONDS = 120.0

# Key fragments (lowercase) whose values are stripped from exported bundles.
_SECRET_KEY_FRAGMENTS = (
    "api_key",
    "apikey",
    "api-key",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "authorization",
    "private_key",
)
_REDACTED = "[REDACTED]"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs(
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  project_id TEXT,
  workspace_root TEXT NOT NULL,
  task TEXT NOT NULL,
  state TEXT NOT NULL CHECK(state IN (
    'queued','understanding','planning','implementing','testing','verifying',
    'debugging','awaiting_approval','escalated','reporting',
    'done','failed','cancelled')),
  autonomy_level INTEGER NOT NULL CHECK(autonomy_level BETWEEN 0 AND 4),
  trusted INTEGER NOT NULL DEFAULT 0 CHECK(trusted IN (0, 1)),
  budget_json TEXT NOT NULL DEFAULT '{}',
  checkpoint_json TEXT NOT NULL DEFAULT '{}',
  result_json TEXT,
  error TEXT,
  cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK(cancel_requested IN (0, 1)),
  lease_owner TEXT,
  lease_expires_at REAL,
  heartbeat_at REAL,
  checkpoint_version INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_state_seq ON jobs(state, seq);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at, seq);
CREATE TABLE IF NOT EXISTS job_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL REFERENCES jobs(id),
  kind TEXT NOT NULL,
  detail_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, id);
"""


class JobError(RuntimeError, ValueError):
    """Base error for the job store (also a ValueError for bad inputs)."""


class InvalidTransition(JobError):
    """Raised when a state transition is not in :data:`TRANSITIONS`."""


class JobNotFound(JobError):
    """Raised when no job exists with the given id."""


class CheckpointConflict(JobError):
    """CAS checkpoint write lost: version moved under the writer."""


class LeaseLost(JobError):
    """Fenced write refused: the lease is held by another owner."""


@dataclass
class Job:
    """One coding job.  Timestamps are ISO-8601 UTC strings."""

    id: str
    project_id: Optional[str]
    workspace_root: str
    task: str
    state: str
    autonomy_level: int = 3
    trusted: bool = False
    budget: Dict[str, Any] = field(default_factory=dict)
    checkpoint: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    cancel_requested: bool = False
    lease_owner: Optional[str] = None
    lease_expires_at: Optional[float] = None
    heartbeat_at: Optional[float] = None
    checkpoint_version: int = 0
    created_at: str = ""
    updated_at: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serializable dict copy (nested dicts are deep-copied)."""
        return {
            "id": self.id,
            "project_id": self.project_id,
            "workspace_root": self.workspace_root,
            "task": self.task,
            "state": self.state,
            "autonomy_level": self.autonomy_level,
            "trusted": self.trusted,
            "budget": copy.deepcopy(self.budget),
            "checkpoint": copy.deepcopy(self.checkpoint),
            "result": copy.deepcopy(self.result),
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "lease_owner": self.lease_owner,
            "lease_expires_at": self.lease_expires_at,
            "heartbeat_at": self.heartbeat_at,
            "checkpoint_version": self.checkpoint_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def redact_secrets(value: Any) -> Any:
    """Deep-copy ``value``, replacing values of secret-looking keys.

    A key is secret-looking when its lowercase form contains one of
    ``api_key``/``apikey``/``api-key``/``secret``/``token``/``password``
    (plus a few close cousins).  Recursion covers nested dicts and lists.
    """
    if isinstance(value, dict):
        out: Dict[Any, Any] = {}
        for key, item in value.items():
            # "tokens" (plural) is a budget/count, not a credential:
            # max_tokens must survive while refresh_token is stripped.
            lowered = str(key).lower().replace("tokens", "")
            if any(fragment in lowered for fragment in _SECRET_KEY_FRAGMENTS):
                out[key] = _REDACTED
            else:
                out[key] = redact_secrets(item)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dumps(value: Any, what: str) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise JobError(f"{what} is not JSON-serializable: {exc}") from exc


def _checked_dict(value: Optional[Dict[str, Any]], what: str) -> Dict[str, Any]:
    """Validate a JSON dict argument; return a detached copy via round-trip."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise JobError(f"{what} must be a dict, got {type(value).__name__}")
    return json.loads(_dumps(value, what))


def _checked_checkpoint(value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    checkpoint = _checked_dict(value, "checkpoint")
    size = len(_dumps(checkpoint, "checkpoint").encode("utf-8"))
    if size > CHECKPOINT_MAX_BYTES:
        raise JobError(
            f"checkpoint is {size} bytes, exceeding the "
            f"{CHECKPOINT_MAX_BYTES}-byte cap"
        )
    return checkpoint


def _validate_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise JobError(f"limit must be a positive integer, got {limit!r}")
    return limit


def _validate_lease(owner: Optional[str],
                    lease_seconds: float) -> tuple:
    """Normalise (owner, lease_seconds); owner defaults to a fresh token."""
    if owner is None:
        owner = "worker-%d-%s" % (os.getpid(), uuid.uuid4().hex)
    if not isinstance(owner, str) or not owner.strip() or len(owner) > 200:
        raise JobError(f"lease owner must be a short string, got {owner!r}")
    if (isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds) or lease_seconds <= 0):
        raise JobError(
            f"lease_seconds must be a positive number, got {lease_seconds!r}")
    return owner, float(lease_seconds)


class JobStore:
    """SQLite-backed durable store for coding jobs.

    ``path`` is the database file (parent directories are created);
    ``":memory:"`` is accepted for tests.  One store instance is safe to
    share between threads, and several instances/processes may open the
    same file concurrently.
    """

    def __init__(self, path: Union[str, "os.PathLike[str]"]) -> None:
        self._lock = threading.RLock()
        self._closed = False
        if isinstance(path, (str, os.PathLike)):
            raw = os.fspath(path)
        else:
            raise JobError(f"path must be str or PathLike, got {type(path).__name__}")
        self.path = Path(raw) if raw != ":memory:" else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._restrict_perms(self.path, create=True)
        self._recovery_notes: list = []
        try:
            self._conn = sqlite3.connect(
                raw,
                timeout=_BUSY_TIMEOUT_MS / 1000.0,
                isolation_level=None,  # explicit BEGIN IMMEDIATE below
                check_same_thread=False,
            )
        except sqlite3.Error as exc:
            raise JobError(
                "cannot open job store database %r: %s" % (raw, exc)
            ) from exc
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            self._conn.execute("PRAGMA foreign_keys=ON")
            if self.path is not None:
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            # Migration pragmas must be set outside a transaction.
            self._conn.execute("PRAGMA legacy_alter_table=ON")
            self._conn.execute("PRAGMA foreign_keys=OFF")
            with self._write_tx():
                self._recover_pre_v2_leftover()
                # Not executescript(): it implicitly commits, which would
                # break the surrounding BEGIN IMMEDIATE transaction.
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        self._conn.execute(statement)
                self._migrate_verifying_state()
                self._migrate_lease_columns()
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    ("schema_version", _SCHEMA_VERSION),
                )
                for note in self._recovery_notes:
                    self._conn.execute(
                        "INSERT INTO meta(key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET "
                        "value=excluded.value",
                        ("migration_recovery", note),
                    )
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA legacy_alter_table=OFF")
            violations = self._conn.execute(
                "PRAGMA foreign_key_check").fetchall()
            if violations:
                raise JobError("job store foreign-key check failed")
        except JobError:
            self._conn.close()
            self._closed = True
            raise
        except sqlite3.Error as exc:
            # Corrupt/truncated/non-database files surface as a domain
            # error with the path, never a raw sqlite3 error.
            self._conn.close()
            self._closed = True
            raise JobError(
                "job store database %r is corrupt or unreadable: %s"
                % (raw, exc)) from exc
        except BaseException:
            self._conn.close()
            self._closed = True
            raise
        if self.path is not None:
            for suffix in ("", "-wal", "-shm"):
                self._restrict_perms(Path(str(self.path) + suffix))

    # -- plumbing ---------------------------------------------------------

    def _table_names(self) -> set:
        return {row[0] for row in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}

    def _columns_of(self, table: str) -> list:
        return [row[1] for row in self._conn.execute(
            "PRAGMA table_info(%s)" % table)]

    def _recover_pre_v2_leftover(self) -> None:
        """Recover from a jobs migration killed mid-rename.

        ``jobs_pre_v2`` leftover cases:
        - ``jobs`` missing: the rename happened, the rebuild did not;
          restore ``jobs_pre_v2`` as ``jobs`` (migration then reruns).
        - both present: merge any rows only in the leftover (by id),
          then rename the leftover to a timestamped archive table --
          preserved, never silently dropped -- so the migration can
          proceed instead of crash-looping on the name collision.
        Every recovery is logged and recorded in meta.
        """
        tables = self._table_names()
        if "jobs_pre_v2" not in tables:
            return
        if "jobs" not in tables:
            self._conn.execute(
                "ALTER TABLE jobs_pre_v2 RENAME TO jobs")
            note = ("restored jobs from jobs_pre_v2 leftover "
                    "(interrupted migration)")
            self._recovery_notes.append(note)
            _LOG.warning("job store recovery: %s", note)
            return
        # Both present: preserve leftover-only rows, archive leftover.
        jobs_cols = self._columns_of("jobs")
        leftover_cols = self._columns_of("jobs_pre_v2")
        # Exclude seq: leftover seq values may collide with live rows
        # under a different id; merged rows get fresh seq values.
        common = [c for c in jobs_cols
                  if c in leftover_cols and c != "seq"]
        merged = 0
        if "id" in common and common:
            defaults = {"budget_json": "'{}'", "checkpoint_json": "'{}'",
                        "trusted": "0", "cancel_requested": "0"}
            cols = ",".join(common)
            exprs = ",".join(
                "COALESCE(%s, %s)" % (c, defaults[c]) if c in defaults
                else c for c in common)
            before = self._conn.execute(
                "SELECT COUNT(*) FROM jobs").fetchone()[0]
            self._conn.execute(
                "INSERT OR IGNORE INTO jobs(%s) SELECT %s "
                "FROM jobs_pre_v2" % (cols, exprs))
            after = self._conn.execute(
                "SELECT COUNT(*) FROM jobs").fetchone()[0]
            merged = after - before
        archive = "jobs_pre_v2_recovered_%s" % uuid.uuid4().hex[:8]
        self._conn.execute(
            "ALTER TABLE jobs_pre_v2 RENAME TO %s" % archive)
        note = ("archived jobs_pre_v2 leftover as %s "
                "(%d leftover-only row(s) merged into jobs)"
                % (archive, merged))
        self._recovery_notes.append(note)
        _LOG.warning("job store recovery: %s", note)

    def _migrate_verifying_state(self) -> None:
        """Phase 4: add 'verifying' to the jobs.state CHECK constraint.

        Existing (schema v1) databases are rebuilt in-place inside the
        caller's BEGIN IMMEDIATE transaction; all rows are preserved.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='jobs'"
        ).fetchone()
        if row is None or "'verifying'" in (row[0] or ""):
            return
        try:
            self._conn.execute("ALTER TABLE jobs RENAME TO jobs_pre_v2")
            for statement in _SCHEMA.split(";"):
                stmt = statement.strip()
                if stmt.startswith("CREATE TABLE IF NOT EXISTS jobs("):
                    self._conn.execute(stmt)
            cols = ("seq,id,project_id,workspace_root,task,state,"
                    "autonomy_level,trusted,budget_json,checkpoint_json,"
                    "result_json,error,cancel_requested,created_at,"
                    "updated_at,started_at,finished_at")
            self._conn.execute(
                "INSERT INTO jobs(%s) SELECT %s FROM jobs_pre_v2"
                % (cols, cols))
            self._conn.execute("DROP TABLE jobs_pre_v2")
            for statement in _SCHEMA.split(";"):
                stmt = statement.strip()
                if stmt.startswith("CREATE INDEX"):
                    self._conn.execute(stmt)
        finally:
            pass

    def _migrate_lease_columns(self) -> None:
        """F-B5 (schema v3): lease + checkpoint-version columns.

        Idempotent ALTERs inside the caller's BEGIN IMMEDIATE tx; rows
        keep NULL lease (unclaimed) and checkpoint_version 0, so a
        pre-v3 active job is reclaimable verify-first, never lost.
        """
        columns = set(self._columns_of("jobs"))
        for name, ddl in (
                ("lease_owner", "TEXT"),
                ("lease_expires_at", "REAL"),
                ("heartbeat_at", "REAL"),
                ("checkpoint_version",
                 "INTEGER NOT NULL DEFAULT 0")):
            if name not in columns:
                self._conn.execute(
                    "ALTER TABLE jobs ADD COLUMN %s %s" % (name, ddl))
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_lease "
            "ON jobs(state, lease_expires_at, seq)")

    @staticmethod
    def _restrict_perms(path: Path, create: bool = False) -> None:
        try:
            if create and not path.exists():
                fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
                os.close(fd)
            if path.exists():
                os.chmod(path, 0o600)
        except OSError:
            pass  # best-effort only (e.g. exotic filesystems)

    def _ensure_open(self) -> None:
        if self._closed:
            raise JobError("job store is closed")

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        """BEGIN IMMEDIATE transaction; caller must hold ``self._lock``."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            project_id=row["project_id"],
            workspace_root=row["workspace_root"],
            task=row["task"],
            state=row["state"],
            autonomy_level=int(row["autonomy_level"]),
            trusted=bool(row["trusted"]),
            budget=json.loads(row["budget_json"]),
            checkpoint=json.loads(row["checkpoint_json"]),
            result=(
                json.loads(row["result_json"])
                if row["result_json"] is not None
                else None
            ),
            error=row["error"],
            cancel_requested=bool(row["cancel_requested"]),
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            heartbeat_at=row["heartbeat_at"],
            checkpoint_version=int(row["checkpoint_version"] or 0),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def _fetch(self, job_id: str) -> Job:
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if row is None:
            raise JobNotFound(f"no such job: {job_id!r}")
        return self._row_to_job(row)

    @staticmethod
    def _validate_job_id(job_id: Any) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise JobError(f"job_id must be a non-empty string, got {job_id!r}")
        return job_id

    def _insert_event(
        self, job_id: str, kind: str, detail: Union[Dict[str, Any], str]
    ) -> int:
        cursor = self._conn.execute(
            "INSERT INTO job_events(job_id, kind, detail_json, created_at) "
            "VALUES (?, ?, ?, ?)",
            (job_id, kind, _dumps(detail, "event detail"), _now()),
        )
        return int(cursor.lastrowid)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> "JobStore":
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- CRUD -------------------------------------------------------------

    def create_job(
        self,
        task: str,
        workspace_root: Union[str, "os.PathLike[str]"],
        *,
        project_id: Optional[str] = None,
        autonomy_level: int = 3,
        trusted: bool = False,
        budget: Optional[Dict[str, Any]] = None,
        checkpoint: Optional[Dict[str, Any]] = None,
    ) -> Job:
        if not isinstance(task, str) or not task.strip():
            raise JobError("task must be a non-empty string")
        if isinstance(workspace_root, os.PathLike):
            workspace_root = os.fspath(workspace_root)
        if not isinstance(workspace_root, str) or not workspace_root.strip():
            raise JobError("workspace_root must be a non-empty string or path")
        if project_id is not None and (
            not isinstance(project_id, str) or not project_id.strip()
        ):
            raise JobError("project_id must be None or a non-empty string")
        if (
            isinstance(autonomy_level, bool)
            or not isinstance(autonomy_level, int)
            or not 0 <= autonomy_level <= 4
        ):
            raise JobError(
                f"autonomy_level must be an integer 0-4, got {autonomy_level!r}"
            )
        budget_dict = _checked_dict(budget, "budget")
        checkpoint_dict = _checked_checkpoint(checkpoint)
        job_id = str(uuid.uuid4())
        now = _now()
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                self._conn.execute(
                    "INSERT INTO jobs(id, project_id, workspace_root, task, "
                    "state, autonomy_level, trusted, budget_json, "
                    "checkpoint_json, result_json, error, cancel_requested, "
                    "created_at, updated_at, started_at, finished_at) "
                    "VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, NULL, NULL, 0, "
                    "?, ?, NULL, NULL)",
                    (
                        job_id,
                        project_id,
                        workspace_root,
                        task,
                        autonomy_level,
                        1 if trusted else 0,
                        _dumps(budget_dict, "budget"),
                        _dumps(checkpoint_dict, "checkpoint"),
                        now,
                        now,
                    ),
                )
                self._insert_event(job_id, "created", {"state": "queued"})
                return self._fetch(job_id)

    def get(self, job_id: str) -> Job:
        job_id = self._validate_job_id(job_id)
        with self._lock:
            self._ensure_open()
            return self._fetch(job_id)

    def list_jobs(
        self, state: Optional[str] = None, limit: int = 50
    ) -> List[Job]:
        """Newest first, optionally filtered to one state."""
        if state is not None and state not in STATES:
            raise JobError(f"unknown state: {state!r}")
        limit = _validate_limit(limit)
        with self._lock:
            self._ensure_open()
            if state is None:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY seq DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE state = ? "
                    "ORDER BY seq DESC LIMIT ?",
                    (state, limit),
                ).fetchall()
            return [self._row_to_job(row) for row in rows]

    # -- state machine ----------------------------------------------------

    def _apply_transition(
        self,
        job: Job,
        new_state: str,
        *,
        checkpoint: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        event_kind: str = "transition",
        event_detail: Optional[Dict[str, Any]] = None,
        lease_owner: Optional[str] = None,
        expected_checkpoint_version: Optional[int] = None,
    ) -> Job:
        """Validate + persist a transition.  Caller holds lock and write tx.

        ``checkpoint``/``result``/``error`` replace the stored values when
        given (not None) and are left untouched otherwise.  When
        ``lease_owner`` is given the write is fenced to that owner
        (:class:`LeaseLost` otherwise); when
        ``expected_checkpoint_version`` is given it must match the
        stored version (:class:`CheckpointConflict` otherwise).  Moves
        to a terminal/parked/queued state release the lease.
        """
        if lease_owner is not None and job.lease_owner != lease_owner:
            raise LeaseLost(
                f"job {job.id}: lease held by {job.lease_owner!r}, "
                f"not {lease_owner!r}")
        if (expected_checkpoint_version is not None
                and job.checkpoint_version != expected_checkpoint_version):
            raise CheckpointConflict(
                f"job {job.id}: checkpoint version "
                f"{job.checkpoint_version} != expected "
                f"{expected_checkpoint_version}")
        if new_state not in STATES:
            raise JobError(f"unknown state: {new_state!r}")
        if new_state not in TRANSITIONS[job.state]:
            raise InvalidTransition(
                f"job {job.id}: cannot transition {job.state} -> {new_state}"
            )
        if error is not None and not isinstance(error, str):
            raise JobError(f"error must be a string or None, got {type(error).__name__}")
        checkpoint_dict = (
            _checked_checkpoint(checkpoint) if checkpoint is not None else None
        )
        result_dict = (
            _checked_dict(result, "result") if result is not None else None
        )
        now = _now()
        started_at = job.started_at
        if started_at is None and new_state != "queued":
            started_at = now
        finished_at = now if new_state in TERMINAL_STATES else None
        cancel_requested = job.cancel_requested
        if new_state == "cancelled":
            cancel_requested = True
        elif new_state == "queued":
            cancel_requested = False  # fresh start after escalation
        # Terminal/parked/queued jobs hold no lease: nobody is
        # executing them, and a later claim/approve starts clean.
        release = new_state in TERMINAL_STATES or new_state in (
            "awaiting_approval", "escalated", "queued")
        cursor = self._conn.execute(
            "UPDATE jobs SET state = ?, checkpoint_json = ?, result_json = ?, "
            "error = ?, cancel_requested = ?, updated_at = ?, started_at = ?, "
            "finished_at = ?, lease_owner = ?, lease_expires_at = ?, "
            "heartbeat_at = ?, checkpoint_version = ? "
            "WHERE id = ? AND checkpoint_version = ?",
            (
                new_state,
                _dumps(
                    checkpoint_dict if checkpoint_dict is not None else job.checkpoint,
                    "checkpoint",
                ),
                _dumps(result_dict, "result")
                if result_dict is not None
                else (
                    _dumps(job.result, "result") if job.result is not None else None
                ),
                error if error is not None else job.error,
                1 if cancel_requested else 0,
                now,
                started_at,
                finished_at,
                None if release else job.lease_owner,
                None if release else job.lease_expires_at,
                None if release else job.heartbeat_at,
                job.checkpoint_version + (1 if checkpoint_dict is not None
                                          else 0),
                job.id,
                job.checkpoint_version,
            ),
        )
        if cursor.rowcount != 1:
            raise CheckpointConflict(
                f"job {job.id}: checkpoint changed concurrently")
        detail: Dict[str, Any] = {"from": job.state, "to": new_state}
        if event_detail:
            detail.update(event_detail)
        if error is not None:
            detail["error"] = error
        self._insert_event(job.id, event_kind, detail)
        return self._fetch(job.id)

    def transition(
        self,
        job_id: str,
        new_state: str,
        *,
        checkpoint: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        lease_owner: Optional[str] = None,
        expected_checkpoint_version: Optional[int] = None,
    ) -> Job:
        """Move a job along :data:`TRANSITIONS`, stamping timestamps.

        ``started_at`` is set on the first move out of ``queued`` and
        ``finished_at`` when a terminal state is reached.  Given
        ``checkpoint``/``result``/``error`` values replace the stored ones.
        """
        job_id = self._validate_job_id(job_id)
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                job = self._fetch(job_id)
                return self._apply_transition(
                    job, new_state, checkpoint=checkpoint, result=result,
                    error=error, lease_owner=lease_owner,
                    expected_checkpoint_version=expected_checkpoint_version)

    def update_checkpoint(
        self, job_id: str, checkpoint: Dict[str, Any], *,
        merge: bool = True,
        expected_version: Optional[int] = None,
        lease_owner: Optional[str] = None,
    ) -> Job:
        """Replace the checkpoint, or shallow-merge into it (default).

        Compare-and-swap (F-B5): every write increments
        ``checkpoint_version`` and is conditional on the version read
        in the same write transaction.  ``expected_version`` pins the
        caller's view (:class:`CheckpointConflict` on mismatch) and
        ``lease_owner`` fences the write to the current lease holder
        (:class:`LeaseLost` when another worker reclaimed the job),
        so a stale worker can never overwrite its successor's state.
        Omitting both preserves the legacy unconditional behaviour for
        operator/test callers; the production loop always passes both.
        """
        job_id = self._validate_job_id(job_id)
        if not isinstance(checkpoint, dict):
            raise JobError(
                f"checkpoint must be a dict, got {type(checkpoint).__name__}"
            )
        incoming = _checked_dict(checkpoint, "checkpoint")
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                job = self._fetch(job_id)
                if job.state in TERMINAL_STATES:
                    raise InvalidTransition(
                        f"job {job.id} is {job.state}; checkpoint is final"
                    )
                if lease_owner is not None \
                        and job.lease_owner != lease_owner:
                    raise LeaseLost(
                        f"job {job.id}: lease held by "
                        f"{job.lease_owner!r}, not {lease_owner!r}")
                if (expected_version is not None
                        and job.checkpoint_version != expected_version):
                    raise CheckpointConflict(
                        f"job {job.id}: checkpoint version "
                        f"{job.checkpoint_version} != expected "
                        f"{expected_version}")
                merged = {**job.checkpoint, **incoming} if merge else incoming
                merged = _checked_checkpoint(merged)
                cursor = self._conn.execute(
                    "UPDATE jobs SET checkpoint_json = ?, updated_at = ?, "
                    "checkpoint_version = checkpoint_version + 1 "
                    "WHERE id = ? AND checkpoint_version = ?",
                    (_dumps(merged, "checkpoint"), _now(), job_id,
                     job.checkpoint_version),
                )
                if cursor.rowcount != 1:
                    raise CheckpointConflict(
                        f"job {job.id}: checkpoint changed concurrently")
                return self._fetch(job_id)

    # -- cancellation -----------------------------------------------------

    def request_cancel(self, job_id: str) -> Job:
        """Ask a job to cancel.

        A queued job is cancelled immediately; a running/parked job only
        gets ``cancel_requested`` set (the worker checks
        :meth:`is_cancel_requested` and winds down).  Terminal jobs are
        returned unchanged.  Idempotent.
        """
        job_id = self._validate_job_id(job_id)
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                job = self._fetch(job_id)
                if job.state in TERMINAL_STATES:
                    return job
                if job.state == "queued":
                    return self._apply_transition(
                        job, "cancelled", event_kind="cancel_requested"
                    )
                if not job.cancel_requested:
                    self._conn.execute(
                        "UPDATE jobs SET cancel_requested = 1, updated_at = ? "
                        "WHERE id = ?",
                        (_now(), job_id),
                    )
                    self._insert_event(
                        job_id, "cancel_requested", {"state": job.state}
                    )
                return self._fetch(job_id)

    def is_cancel_requested(self, job_id: str) -> bool:
        return self.get(job_id).cancel_requested

    # -- events -----------------------------------------------------------

    def record_event(
        self, job_id: str, kind: str, detail: Union[Dict[str, Any], str]
    ) -> int:
        """Append a progress event; returns its event id."""
        job_id = self._validate_job_id(job_id)
        if not isinstance(kind, str) or not kind.strip():
            raise JobError("event kind must be a non-empty string")
        if not isinstance(detail, (dict, str)):
            raise JobError(
                f"event detail must be a dict or string, got {type(detail).__name__}"
            )
        if isinstance(detail, dict):
            detail = _checked_dict(detail, "event detail")
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                self._fetch(job_id)  # raise JobNotFound before inserting
                return self._insert_event(job_id, kind, detail)

    def events(self, job_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        """Events for a job in chronological order (oldest first)."""
        job_id = self._validate_job_id(job_id)
        limit = _validate_limit(limit)
        with self._lock:
            self._ensure_open()
            self._fetch(job_id)
            rows = self._conn.execute(
                "SELECT * FROM job_events WHERE job_id = ? "
                "ORDER BY id ASC LIMIT ?",
                (job_id, limit),
            ).fetchall()
            return [self._row_to_event(row) for row in rows]

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "job_id": row["job_id"],
            "kind": row["kind"],
            "detail": json.loads(row["detail_json"]),
            "created_at": row["created_at"],
        }

    def _all_events(self, job_id: str) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM job_events WHERE job_id = ? ORDER BY id ASC",
            (job_id,),
        ).fetchall()
        return [self._row_to_event(row) for row in rows]

    # -- scheduling / recovery ---------------------------------------------

    @staticmethod
    def _lease_live(job: Job, now: Optional[float] = None) -> bool:
        """True when a lease owner holds an unexpired lease."""
        return bool(job.lease_owner) and job.lease_expires_at is not None \
            and job.lease_expires_at > (time.time() if now is None else now)

    def _claim_row(self, job: Job, owner: str, lease_seconds: float,
                   via: str) -> Job:
        """Claim/reclaim ``job`` for ``owner``.  Caller holds write tx
        and has verified the job is claimable (queued, or active with
        no live lease).  Queued jobs move to ``understanding``; active
        jobs keep their state, gain ``verify_first_recovery`` in the
        checkpoint (the resumer must re-verify before new effects),
        and bump the checkpoint version so the previous owner's CAS
        writes fail.  The lease fields land in the same transaction,
        so concurrent claimants serialise and exactly one wins."""
        now_epoch = time.time()
        expires = now_epoch + lease_seconds
        if job.state == "queued":
            claimed = self._apply_transition(
                job, "understanding", event_kind="claimed",
                event_detail={"via": via, "lease_owner": owner,
                              "lease_expires_at": expires})
            self._conn.execute(
                "UPDATE jobs SET lease_owner = ?, lease_expires_at = ?, "
                "heartbeat_at = ? WHERE id = ?",
                (owner, expires, now_epoch, job.id))
            return self._fetch(job.id)
        # Reclaim of an interrupted/stale active (or parked, when the
        # caller explicitly allowed it) job.
        checkpoint = dict(job.checkpoint or {})
        checkpoint["verify_first_recovery"] = True
        checkpoint["recovery_count"] = int(
            checkpoint.get("recovery_count") or 0) + 1
        checkpoint["reclaimed_from"] = job.lease_owner
        checkpoint = _checked_checkpoint(checkpoint)
        cursor = self._conn.execute(
            "UPDATE jobs SET checkpoint_json = ?, "
            "checkpoint_version = checkpoint_version + 1, "
            "lease_owner = ?, lease_expires_at = ?, heartbeat_at = ?, "
            "updated_at = ? WHERE id = ? AND checkpoint_version = ?",
            (_dumps(checkpoint, "checkpoint"), owner, expires,
             now_epoch, _now(), job.id, job.checkpoint_version))
        if cursor.rowcount != 1:
            raise CheckpointConflict(
                f"job {job.id}: checkpoint changed concurrently")
        self._insert_event(job.id, "lease_reclaimed", {
            "via": via, "state": job.state,
            "previous_owner": job.lease_owner, "lease_owner": owner,
            "lease_expires_at": expires, "verify_first": True})
        return self._fetch(job.id)

    def claim_next(self, owner: Optional[str] = None,
                   lease_seconds: float = DEFAULT_LEASE_SECONDS
                   ) -> Optional[Job]:
        """Atomically claim the oldest claimable job under a lease.

        Claimable = ``queued`` with no live lease, or an active
        working state whose lease is stale/absent (interrupted or
        legacy job; reclaimed verify-first).  Parked
        (awaiting_approval/escalated) and terminal jobs are never
        handed out.  The select-and-claim runs under
        ``BEGIN IMMEDIATE``, so when several claimants race (threads
        or processes) exactly one wins each job; losers see the next
        claimable job or ``None``.  The returned job's
        ``lease_owner`` is the fencing token for heartbeat/CAS writes.
        """
        owner, lease_seconds = _validate_lease(owner, lease_seconds)
        placeholders = ", ".join("?" for _ in _RECOVERABLE_STATES)
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE "
                    "(state = 'queued' OR state IN (%s)) AND "
                    "(lease_owner IS NULL OR lease_expires_at IS NULL "
                    " OR lease_expires_at <= ?) "
                    "ORDER BY seq ASC LIMIT 1" % placeholders,
                    (*_RECOVERABLE_STATES, time.time())).fetchone()
                if row is None:
                    return None
                return self._claim_row(
                    self._row_to_job(row), owner, lease_seconds,
                    via="claim_next")

    def claim_job(self, job_id: str, owner: Optional[str] = None,
                  lease_seconds: float = DEFAULT_LEASE_SECONDS,
                  *, allow_parked: bool = False) -> Optional[Job]:
        """Atomically claim one specific job; ``None`` when another
        worker holds a live lease (or the job is terminal, or parked
        without ``allow_parked``).  This is the gate that makes
        concurrent ``run(job_id)`` execute exactly once across
        workers with distinct owner tokens.  Same-owner re-claim
        renews in place (approve -> run handoff), so a caller that
        shares one owner token across concurrent executions must
        serialise them itself -- ``CodingLoop`` does so with its
        in-process per-job execution slot (M12).  Raises
        :class:`JobNotFound` for an unknown id."""
        job_id = self._validate_job_id(job_id)
        owner, lease_seconds = _validate_lease(owner, lease_seconds)
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                job = self._fetch(job_id)
                if job.state in TERMINAL_STATES:
                    return None
                if job.state in ("awaiting_approval", "escalated") \
                        and not allow_parked:
                    return None
                if job.lease_owner == owner and job.state != "queued":
                    # Same owner re-claiming (e.g. approve -> run):
                    # renew in place, no verify-first flag.
                    now_epoch = time.time()
                    self._conn.execute(
                        "UPDATE jobs SET lease_expires_at = ?, "
                        "heartbeat_at = ?, updated_at = ? WHERE id = ?",
                        (now_epoch + lease_seconds, now_epoch, _now(),
                         job_id))
                    return self._fetch(job_id)
                if self._lease_live(job):
                    return None
                return self._claim_row(job, owner, lease_seconds,
                                       via="claim_job")

    def heartbeat(self, job_id: str, owner: str,
                  lease_seconds: float = DEFAULT_LEASE_SECONDS) -> bool:
        """Extend the lease iff ``owner`` still holds it.

        Returns False when the lease was lost (reclaimed by another
        worker, released, or the job reached a terminal state) --
        the caller must stop effectful work immediately.  An expired
        but un-reclaimed lease held by ``owner`` is renewed: fencing
        is by owner token inside the write transaction, so renewal
        and a competing reclaim serialise and exactly one wins.
        """
        job_id = self._validate_job_id(job_id)
        owner, lease_seconds = _validate_lease(owner, lease_seconds)
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                job = self._fetch(job_id)
                if job.state in TERMINAL_STATES \
                        or job.lease_owner != owner:
                    return False
                now_epoch = time.time()
                self._conn.execute(
                    "UPDATE jobs SET lease_expires_at = ?, "
                    "heartbeat_at = ?, updated_at = ? WHERE id = ? "
                    "AND lease_owner = ?",
                    (now_epoch + lease_seconds, now_epoch, _now(),
                     job_id, owner))
                return True

    def release_lease(self, job_id: str, owner: str) -> bool:
        """Release the lease iff ``owner`` holds it (idempotent)."""
        job_id = self._validate_job_id(job_id)
        if not isinstance(owner, str) or not owner:
            raise JobError(f"lease owner must be a string, got {owner!r}")
        with self._lock:
            self._ensure_open()
            with self._write_tx():
                cursor = self._conn.execute(
                    "UPDATE jobs SET lease_owner = NULL, "
                    "lease_expires_at = NULL, heartbeat_at = NULL, "
                    "updated_at = ? WHERE id = ? AND lease_owner = ?",
                    (_now(), job_id, owner))
                return cursor.rowcount == 1

    def stale_leases(self) -> List[Job]:
        """Active jobs whose lease is stale/absent (reclaimable),
        oldest first.  Read-only health/recovery surface."""
        placeholders = ", ".join("?" for _ in _RECOVERABLE_STATES)
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE state IN (%s) AND "
                "(lease_owner IS NULL OR lease_expires_at IS NULL "
                " OR lease_expires_at <= ?) ORDER BY seq ASC"
                % placeholders,
                (*_RECOVERABLE_STATES, time.time())).fetchall()
            return [self._row_to_job(row) for row in rows]

    def recover_interrupted(self) -> List[Job]:
        """Jobs left mid-work by a dead process, oldest first.

        Covers the active working states; queued jobs need no recovery
        and awaiting_approval/escalated jobs are parked on a human.
        Read-only: nothing is mutated, so callers decide how to resume.
        """
        placeholders = ", ".join("?" for _ in _RECOVERABLE_STATES)
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({placeholders}) "
                "ORDER BY seq ASC",
                _RECOVERABLE_STATES,
            ).fetchall()
            return [self._row_to_job(row) for row in rows]

    # -- evidence bundle ----------------------------------------------------

    def export_bundle(
        self, job_id: str, dest_dir: Union[str, "os.PathLike[str]"]
    ) -> Path:
        """Write a redacted evidence bundle; returns the bundle directory.

        Creates ``dest_dir`` if needed and writes ``job.json`` (the job,
        secret-looking keys stripped recursively) and ``events.json``
        (the full chronological event log, likewise redacted).  Files are
        written via a temp file + rename and chmodded ``0600`` where
        possible.
        """
        job_id = self._validate_job_id(job_id)
        if not isinstance(dest_dir, (str, os.PathLike)):
            raise JobError(
                f"dest_dir must be str or PathLike, got {type(dest_dir).__name__}"
            )
        dest = Path(os.fspath(dest_dir))
        with self._lock:
            self._ensure_open()
            job = self._fetch(job_id)
            events = self._all_events(job_id)
        dest.mkdir(parents=True, exist_ok=True)
        bundle_job = redact_secrets(job.to_dict())
        if bundle_job.get("lease_owner"):
            # Fencing token: evidence bundles must not carry it.
            bundle_job["lease_owner"] = _REDACTED
        self._write_json(dest / "job.json", bundle_job)
        self._write_json(dest / "events.json", redact_secrets(events))
        return dest

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.write("\n")
            os.replace(tmp, path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        JobStore._restrict_perms(path)
