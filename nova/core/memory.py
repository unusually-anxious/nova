"""Persistent memory with origin classes, evidence guard and FTS retrieval.

Origin classes (plan v1.4):
- user_fact / confirmed_fact: stated or verified by the user; no evidence required.
- agent_observation: what the agent directly saw in a conversation; references it.
- agent_interpretation / assumption: inferred — requires an evidence reference,
  otherwise the write is rejected (never fabricate memories).
"""

from __future__ import annotations

import datetime as _dt
import json

from nova.db import Database

ORIGIN_USER_FACT = "user_fact"
ORIGIN_CONFIRMED_FACT = "confirmed_fact"
ORIGIN_AGENT_OBSERVATION = "agent_observation"
ORIGIN_AGENT_INTERPRETATION = "agent_interpretation"
ORIGIN_ASSUMPTION = "assumption"

ALL_ORIGINS = (
    ORIGIN_USER_FACT, ORIGIN_CONFIRMED_FACT, ORIGIN_AGENT_OBSERVATION,
    ORIGIN_AGENT_INTERPRETATION, ORIGIN_ASSUMPTION,
)
EVIDENCE_REQUIRED = {ORIGIN_AGENT_INTERPRETATION, ORIGIN_ASSUMPTION}
ALL_KINDS = ("fact", "preference", "episode", "semantic")


class MemoryError(ValueError):
    pass


class EvidenceError(MemoryError):
    pass


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sanitize_fts_query(query: str) -> str:
    tokens = [t for t in query.split() if t]
    quoted = ['"' + t.replace('"', " ").strip() + '"' for t in tokens]
    return " ".join(quoted) if quoted else '""'


class MemoryStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(
        self,
        kind: str,
        origin: str,
        content: str,
        importance: float,
        *,
        evidence: str | None = None,
        conversation_id: str | None = None,
        confidence: float = 1.0,
    ) -> int:
        if kind not in ALL_KINDS:
            raise MemoryError(f"unknown memory kind {kind!r}")
        if origin not in ALL_ORIGINS:
            raise MemoryError(f"unknown memory origin {origin!r}")
        if not 0.0 <= importance <= 1.0:
            raise MemoryError("importance must be in [0, 1]")
        if not 0.0 <= confidence <= 1.0:
            raise MemoryError("confidence must be in [0, 1]")
        content = content.strip()
        if not content:
            raise MemoryError("memory content must not be empty")
        if origin in EVIDENCE_REQUIRED and not (evidence and evidence.strip()):
            raise EvidenceError(
                f"origin {origin!r} requires an evidence reference; refusing to store"
            )
        now = _now()
        cur = self.db.execute(
            "INSERT INTO memories(kind, origin, content, importance, confidence, evidence,"
            " conversation_id, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (kind, origin, content, importance, confidence, evidence,
             conversation_id, now, now),
        )
        return int(cur.lastrowid)

    def get(self, memory_id: int) -> dict | None:
        return self.db.query_one("SELECT * FROM memories WHERE id = ?", (memory_id,))

    def active(self, kind: str | None = None, limit: int = 500) -> list[dict]:
        if kind:
            return self.db.query(
                "SELECT * FROM memories WHERE status = 'active' AND kind = ? "
                "ORDER BY importance DESC, id DESC LIMIT ?",
                (kind, limit),
            )
        return self.db.query(
            "SELECT * FROM memories WHERE status = 'active' "
            "ORDER BY importance DESC, id DESC LIMIT ?",
            (limit,),
        )

    def supersede(
        self, old_id: int, kind: str, origin: str, content: str,
        importance: float, *, evidence: str | None = None,
        confidence: float = 1.0,
    ) -> int:
        old = self.get(old_id)
        if not old or old["status"] != "active":
            raise MemoryError(f"memory {old_id} is not active")
        new_id = self.add(kind, origin, content, importance,
                          evidence=evidence, confidence=confidence,
                          conversation_id=old["conversation_id"])
        now = _now()
        self.db.execute(
            "UPDATE memories SET status = 'superseded', superseded_by = ?, updated_at = ? "
            "WHERE id = ?",
            (new_id, now, old_id),
        )
        return new_id

    def delete(self, memory_id: int) -> None:
        """User-controlled soft delete; the row is kept for the audit trail."""
        self.db.execute(
            "UPDATE memories SET status = 'deleted', updated_at = ? WHERE id = ?",
            (_now(), memory_id),
        )

    def purge(self, memory_id: int) -> None:
        """User-controlled hard delete (privacy path)."""
        self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    def correct(self, memory_id: int, new_content: str) -> None:
        if not new_content.strip():
            raise MemoryError("corrected content must not be empty")
        self.db.execute(
            "UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
            (new_content.strip(), _now(), memory_id),
        )

    def search(
        self, query: str, *, limit: int = 8, include_assumptions: bool = False,
    ) -> list[dict]:
        if not query.strip():
            return []
        if include_assumptions:
            rows = self.db.query(
                "SELECT m.* FROM memories_fts f JOIN memories m ON m.id = f.rowid "
                "WHERE memories_fts MATCH ? AND m.status = 'active' "
                "ORDER BY m.importance DESC LIMIT ?",
                (sanitize_fts_query(query), limit),
            )
        else:
            rows = self.db.query(
                "SELECT m.* FROM memories_fts f JOIN memories m ON m.id = f.rowid "
                "WHERE memories_fts MATCH ? AND m.status = 'active' "
                "AND m.origin != 'assumption' "
                "ORDER BY m.importance DESC LIMIT ?",
                (sanitize_fts_query(query), limit),
            )
        return rows

    def prune(self, keep_max: int = 500) -> int:
        """Drop lowest-importance active memories beyond the cap. Returns removed count."""
        rows = self.db.query(
            "SELECT id FROM memories WHERE status = 'active' "
            "ORDER BY importance DESC, id DESC LIMIT -1 OFFSET ?",
            (keep_max,),
        )
        for row in rows:
            self.delete(row["id"])
        return len(rows)

    def export_all(self) -> str:
        rows = self.db.query("SELECT * FROM memories ORDER BY id")
        return json.dumps(rows, indent=2)
