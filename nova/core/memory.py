"""Persistent memory with origin classes, evidence guard and FTS retrieval.

Origin classes (plan v1.4, hardened v1.1):
- user_fact / confirmed_fact: stated or verified by the user.
- agent_observation / agent_interpretation / assumption: produced by the
  agent — require evidence referencing real stored messages/conversations,
  validated at write time (a fabricated citation is rejected).
- Model-produced candidates are origin-downgraded by consolidation unless
  their citations verify against user messages; this store is the second
  line of defence.
- Cosine similarity NEVER auto-supersedes a memory (v1.1): similar-but-
  different memories are flagged in a contradiction review queue and only
  explicit user confirmation (or verified user_fact evidence) replaces one.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re

from nova.core import embeddings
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
EVIDENCE_REQUIRED = {
    ORIGIN_AGENT_OBSERVATION, ORIGIN_AGENT_INTERPRETATION, ORIGIN_ASSUMPTION}
ALL_KINDS = ("fact", "preference", "episode", "semantic")
CONTRADICTION_SIMILARITY = 0.7
_MAX_CONTENT = 10_000


class MemoryError(ValueError):
    pass


class EvidenceError(MemoryError):
    pass


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def content_hash(content: str) -> str:
    return hashlib.sha256(
        " ".join(content.lower().split()).encode("utf-8")).hexdigest()


def sanitize_fts_query(query: str, mode: str = "or") -> str:
    """Quote every token; OR (default) so natural questions can match."""
    tokens = [t for t in re.split(r"\s+", query.strip()) if t]
    quoted = []
    for t in tokens:
        cleaned = t.replace('"', " ").strip()
        if cleaned:
            quoted.append(f'"{cleaned}"')
    if not quoted:
        return '""'
    joiner = " OR " if mode == "or" else " "
    return joiner.join(quoted)


class MemoryStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    # -- evidence validation ---------------------------------------------------

    def _validate_evidence(self, origin: str, evidence: str | None) -> None:
        if origin in EVIDENCE_REQUIRED and not (evidence and evidence.strip()):
            raise EvidenceError(
                f"origin {origin!r} requires an evidence reference; refusing to store")
        if not evidence:
            return
        # Every msg:<id> / conversation:<id> citation must resolve to a
        # real stored row. Free-text evidence is only accepted for
        # user/confirmed origins (trusted direct caller, e.g. dashboard).
        for token in re.split(r"[,\s]+", evidence.strip()):
            if not token:
                continue
            if token.startswith("msg:"):
                ref = token[4:]
                if not ref.isdigit() or not self.db.query_one(
                        "SELECT id FROM messages WHERE id = ?", (int(ref),)):
                    raise EvidenceError(
                        f"evidence citation {token!r} does not reference a "
                        "stored message")
            elif token.startswith("conversation:"):
                ref = token[len("conversation:"):]
                if not self.db.query_one(
                        "SELECT id FROM conversations WHERE id = ?", (ref,)):
                    raise EvidenceError(
                        f"evidence citation {token!r} does not reference a "
                        "stored conversation")
            elif token in ("user:confirmation", "user:correction", "dashboard:user"):
                continue
            elif origin in EVIDENCE_REQUIRED:
                raise EvidenceError(
                    f"unverifiable evidence {token!r} for origin {origin!r}; "
                    "cite msg:<id> or conversation:<id>")

    # -- CRUD --------------------------------------------------------------------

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
        for name, value in (("importance", importance), ("confidence", confidence)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
                raise MemoryError(f"{name} must be a finite number in [0, 1]")
        content = content.strip()
        if not content:
            raise MemoryError("memory content must not be empty")
        if len(content) > _MAX_CONTENT:
            raise MemoryError("memory content too long")
        self._validate_evidence(origin, evidence)
        digest = content_hash(content)
        # Exact-duplicate active memories are idempotent (consolidation
        # double-runs cannot pollute memory).
        existing = self.db.query_one(
            "SELECT id FROM memories WHERE content_hash = ? AND kind = ?"
            " AND status = 'active' ORDER BY id LIMIT 1", (digest, kind))
        if existing:
            return int(existing["id"])
        now = _now()
        cur = self.db.execute(
            "INSERT INTO memories(kind, origin, content, importance, confidence,"
            " evidence, conversation_id, content_hash, created_at, updated_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (kind, origin, content, importance, confidence, evidence,
             conversation_id, digest, now, now),
        )
        return int(cur.lastrowid)

    def get(self, memory_id: int) -> dict | None:
        return self.db.query_one("SELECT * FROM memories WHERE id = ?", (memory_id,))

    def active(self, kind: str | None = None, limit: int = 500) -> list[dict]:
        limit = max(1, min(int(limit), 10_000))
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
        confidence: float = 1.0, confirmed_by_user: bool = False,
    ) -> int:
        """Replace a memory — only with stronger evidence (v1.1).

        Allowed when the user explicitly confirms, or the replacement is a
        user_fact/confirmed_fact. Agent-origin replacements are flagged for
        contradiction review instead of silently superseding.
        """
        if not confirmed_by_user and origin not in (
                ORIGIN_USER_FACT, ORIGIN_CONFIRMED_FACT):
            candidate_id = self.add(kind, origin, content, importance,
                                    evidence=evidence, confidence=confidence)
            self.flag_contradiction(old_id, candidate_id,
                                    similarity=None, evidence=evidence)
            raise MemoryError(
                "agent-origin memory cannot supersede without user "
                "confirmation; flagged for contradiction review")
        with self.db.tx():
            old = self.get(old_id)
            if not old or old["status"] != "active":
                raise MemoryError(f"memory {old_id} is not active")
            new_id = self.add(kind, origin, content, importance,
                              evidence=evidence, confidence=confidence,
                              conversation_id=old["conversation_id"])
            if new_id == old_id:
                return new_id
            cur = self.db.execute(
                "UPDATE memories SET status = 'superseded', superseded_by = ?,"
                " updated_at = ? WHERE id = ? AND status = 'active'",
                (new_id, _now(), old_id))
            if cur.rowcount != 1:
                raise MemoryError(f"memory {old_id} is not active")
            return new_id

    def delete(self, memory_id: int) -> None:
        """User-controlled soft delete; FTS index drops it immediately."""
        self.db.execute(
            "UPDATE memories SET status = 'deleted', updated_at = ? WHERE id = ?",
            (_now(), memory_id),
        )

    def purge(self, memory_id: int) -> None:
        """User-controlled hard delete (privacy path)."""
        with self.db.tx():
            self.db.execute(
                "DELETE FROM memory_contradictions WHERE existing_memory_id = ?"
                " OR candidate_memory_id = ?", (memory_id, memory_id))
            self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    def purge_all(self) -> int:
        """Hard-delete every memory incl. superseded/deleted (privacy)."""
        with self.db.tx():
            count = self.db.query_one("SELECT COUNT(*) AS n FROM memories")["n"]
            self.db.execute("DELETE FROM memory_contradictions")
            self.db.execute("DELETE FROM memories")
            return int(count)

    def correct(self, memory_id: int, new_content: str) -> None:
        """User correction: re-stamps origin/evidence, audited (review C2)."""
        new_content = new_content.strip()
        if not new_content:
            raise MemoryError("corrected content must not be empty")
        if len(new_content) > _MAX_CONTENT:
            raise MemoryError("memory content too long")
        with self.db.tx():
            row = self.get(memory_id)
            if not row or row["status"] != "active":
                raise MemoryError(f"memory {memory_id} is not active")
            self.db.execute(
                "UPDATE memories SET content = ?, origin = 'confirmed_fact',"
                " evidence = 'user:correction', confidence = 1.0,"
                " content_hash = ?, updated_at = ? WHERE id = ?",
                (new_content, content_hash(new_content), _now(), memory_id))
            self.db.execute(
                "INSERT INTO decision_log(actor, action, detail, created_at)"
                " VALUES('user','memory_corrected',?,?)",
                (f"memory {memory_id} corrected (origin re-stamped)", _now()))

    # -- contradiction review (no cosine auto-supersede) -------------------------

    def flag_contradiction(self, existing_id: int, candidate_id: int | None,
                           *, similarity: float | None = None,
                           evidence: str | None = None,
                           candidate_content: str | None = None,
                           candidate_origin: str | None = None) -> int | None:
        """Queue a potential contradiction for user review (deduped)."""
        if candidate_id is not None and candidate_id == existing_id:
            return None
        dupe = self.db.query_one(
            "SELECT id FROM memory_contradictions WHERE existing_memory_id = ?"
            " AND candidate_memory_id IS ? AND status = 'pending'",
            (existing_id, candidate_id))
        if dupe:
            return int(dupe["id"])
        cur = self.db.execute(
            "INSERT INTO memory_contradictions(existing_memory_id,"
            " candidate_memory_id, candidate_content, candidate_origin,"
            " evidence, similarity, created_at) VALUES(?,?,?,?,?,?,?)",
            (existing_id, candidate_id, candidate_content, candidate_origin,
             evidence, similarity, _now()))
        return int(cur.lastrowid)

    def detect_contradictions(self, memory_id: int) -> list[int]:
        """Flag similar-but-different active memories; never auto-supersede."""
        candidate = self.get(memory_id)
        if not candidate or candidate["status"] != "active":
            return []
        vec = embeddings.embed(candidate["content"])
        flagged = []
        rows = self.db.query(
            "SELECT * FROM memories WHERE status = 'active' AND kind = ?"
            " AND id != ? ORDER BY importance DESC, id DESC LIMIT 400",
            (candidate["kind"], memory_id))
        for row in rows:
            if row["content_hash"] == candidate["content_hash"]:
                continue
            sim = embeddings.cosine(vec, embeddings.embed(row["content"]))
            if sim >= CONTRADICTION_SIMILARITY:
                cid = self.flag_contradiction(
                    row["id"], memory_id, similarity=round(sim, 4),
                    evidence=candidate.get("evidence"))
                if cid:
                    flagged.append(cid)
        return flagged

    def list_contradictions(self, status: str = "pending") -> list[dict]:
        return self.db.query(
            "SELECT c.*, e.content AS existing_content, e.origin AS existing_origin,"
            " cand.content AS candidate_stored_content,"
            " cand.origin AS candidate_stored_origin"
            " FROM memory_contradictions c"
            " JOIN memories e ON e.id = c.existing_memory_id"
            " LEFT JOIN memories cand ON cand.id = c.candidate_memory_id"
            " WHERE c.status = ? ORDER BY c.created_at", (status,))

    def resolve_contradiction(self, contradiction_id: int, accept: bool) -> dict:
        """User decision: accept = candidate replaces existing; reject = keep both."""
        with self.db.tx():
            row = self.db.query_one(
                "SELECT * FROM memory_contradictions WHERE id = ?"
                " AND status = 'pending'", (contradiction_id,))
            if not row:
                raise MemoryError(
                    f"no pending contradiction {contradiction_id}")
            cur = self.db.execute(
                "UPDATE memory_contradictions SET status = ?, decided_at = ?"
                " WHERE id = ? AND status = 'pending'",
                ("accepted" if accept else "rejected", _now(), contradiction_id))
            if cur.rowcount != 1:
                raise MemoryError("contradiction already decided")
            if accept:
                candidate_id = row["candidate_memory_id"]
                if candidate_id is None:
                    existing = self.get(row["existing_memory_id"])
                    candidate_id = self.add(
                        existing["kind"], ORIGIN_CONFIRMED_FACT,
                        row["candidate_content"] or "", existing["importance"],
                        evidence="user:confirmation")
                self.db.execute(
                    "UPDATE memories SET status = 'active', updated_at = ?"
                    " WHERE id = ?", (_now(), candidate_id))
                self.db.execute(
                    "UPDATE memories SET status = 'superseded',"
                    " superseded_by = ?, updated_at = ?"
                    " WHERE id = ? AND status = 'active'",
                    (candidate_id, _now(), row["existing_memory_id"]))
            self.db.execute(
                "INSERT INTO decision_log(actor, action, detail, created_at)"
                " VALUES('user','contradiction_resolved',?,?)",
                (f"contradiction {contradiction_id} -> "
                 f"{'accepted' if accept else 'rejected'}", _now()))
            return {"id": contradiction_id,
                    "status": "accepted" if accept else "rejected"}

    # -- search / maintenance -------------------------------------------------------

    def search(
        self, query: str, *, limit: int = 8, include_assumptions: bool = False,
    ) -> list[dict]:
        if not query.strip():
            return []
        limit = max(1, min(int(limit), 200))
        assumption_clause = "" if include_assumptions else \
            "AND m.origin != 'assumption' "
        return self.db.query(
            "SELECT m.* FROM memories_fts f JOIN memories m ON m.id = f.rowid "
            "WHERE memories_fts MATCH ? AND m.status = 'active' "
            + assumption_clause +
            "ORDER BY rank, m.importance DESC LIMIT ?",
            (sanitize_fts_query(query), limit),
        )

    def prune(self, keep_max: int = 500) -> int:
        """Soft-delete lowest-importance active memories beyond the cap."""
        if keep_max < 0:
            raise MemoryError("keep_max must be >= 0")
        with self.db.tx():
            rows = self.db.query(
                "SELECT id FROM memories WHERE status = 'active' "
                "ORDER BY importance DESC, id DESC LIMIT -1 OFFSET ?",
                (keep_max,),
            )
            for row in rows:
                self.delete(row["id"])
            return len(rows)

    def export_all(self, include_inactive: bool = False) -> str:
        """Export active memories by default; deleted content stays private."""
        if include_inactive:
            rows = self.db.query("SELECT * FROM memories ORDER BY id")
        else:
            rows = self.db.query(
                "SELECT * FROM memories WHERE status = 'active' ORDER BY id")
        return json.dumps(rows, indent=2)
