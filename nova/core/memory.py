"""Persistent memory with origin classes, evidence guard and FTS retrieval.

Origin classes (plan v1.4, hardened v1.1, stabilised v1.1.1):
- user_fact / confirmed_fact: stated or verified by the user.
- agent_observation / agent_interpretation / assumption: produced by the
  agent — require evidence referencing real stored messages/conversations,
  validated at write time (a fabricated citation is rejected). Agent
  origins may NOT cite user-authorisation tokens (``user:confirmation``,
  ``user:correction``, ``dashboard:user``): those tokens assert a user
  action and accepting them from an agent origin launders provenance.
- confirmed_fact additionally requires a user-authorisation token, a
  citation of an actual *user* message, or an explicit ``actor="user"``
  call. A user_fact/confirmed_fact citing an assistant/system message is
  rejected: citation existence is not entailment, and it is certainly not
  user provenance.
- Model-produced candidates are origin-downgraded by consolidation; this
  store is the second line of defence.

Contradiction review is a real gate (audit A4, v1.1.1):
- A contradiction candidate is QUARANTINED (``pending_review``) the moment
  it is flagged. Quarantined rows are excluded from ``active()``,
  ``search()``, retrieval (which filters ``status='active'``) and the
  default export until a user explicitly approves them
  (``resolve_contradiction(accept=True, actor="user")`` or
  ``approve_pending(..., actor="user")``).
- Rejection deletes the candidate (or keeps it quarantined while other
  pending contradictions still reference it); it never leaves the
  candidate live.
- Resolve/approve NEVER resurrect a deleted (or genuinely superseded)
  row. Accepting a contradiction whose candidate was deleted marks the
  contradiction rejected and leaves the existing memory untouched.
- Every state transition is written to ``decision_log``.

Schema note (db.py is owned by another stream): the current schema CHECK
only allows ``status IN ('active','superseded','deleted')``. Until the
schema migration adds ``'pending_review'`` (requested; see
``STATUS_PENDING_REVIEW``), quarantine is stored as
``status='superseded' AND superseded_by IS NULL`` — a state no other code
path produces (real supersession always sets ``superseded_by``). This
module detects at runtime whether the CHECK admits ``'pending_review'``
and uses it automatically once the migration lands; all reads treat both
representations as quarantined, so pre-migration quarantined rows keep
working after it.

Maintenance (audit A6): ``prune()`` is opt-in. The default call — which is
what the hourly maintenance loop makes — deletes nothing. Even when
enabled it never deletes user_fact/confirmed_fact rows, is bounded per
run, and logs every deletion.

Approval boundaries (audit B1): ``correct()``, ``resolve_contradiction()``,
``approve_pending()``/``reject_pending()`` require an explicit
``actor="user"``; ``supersede()`` requires user confirmation, a user
evidence token / user-message citation, or ``actor="user"`` — otherwise
the replacement is quarantined and flagged for review instead of being
applied. Callers acting for the agent must pass ``actor="agent"`` and
will be refused at these boundaries. (This is a core-API contract, not
authentication: the dashboard must only pass ``actor="user"`` after its
own auth/step-up checks.)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import sqlite3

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
USER_ORIGINS = {ORIGIN_USER_FACT, ORIGIN_CONFIRMED_FACT}
ALL_KINDS = ("fact", "preference", "episode", "semantic")
# Cosine threshold for flagging a *potential* contradiction. Similarity is
# hashed-trigram cosine (embeddings.py), not semantic entailment: 0.7 is a
# deliberately conservative flagging threshold because flagging now
# quarantines the candidate, so false positives cost the candidate its
# liveness until review. Cross-kind pairs ARE flagged (kind is
# model-assigned and unreliable, so a fact/preference pair can still
# contradict) and low-importance existing memories are NOT exempt
# (importance is likewise model-assigned). The scan covers all active
# memories up to _DETECT_SCAN_LIMIT rather than a top-400-by-importance
# window, which silently missed contradictions against low-importance rows.
CONTRADICTION_SIMILARITY = 0.7
_DETECT_SCAN_LIMIT = 10_000
_MAX_CONTENT = 10_000

STATUS_ACTIVE = "active"
STATUS_SUPERSEDED = "superseded"
STATUS_DELETED = "deleted"
STATUS_PENDING_REVIEW = "pending_review"

_USER_TOKENS = ("user:confirmation", "user:correction", "dashboard:user")
_ACTORS = (None, "user", "agent", "system", "maintenance", "dashboard")
# Evidence sentinel tokens assert a user action; they are honoured only
# when the *caller* is the user or the authenticated dashboard acting for
# the user. The token string alone proves nothing (any agent-origin
# caller could otherwise mint user-grade provenance by passing it).
_USER_TOKEN_ACTORS = ("user", "dashboard")
# Confidence ceilings by origin: an agent-class claim can never be stored
# at user-grade confidence, whatever the caller asks for. Values above the
# ceiling are clamped (documented, not silent in effect: the stored row
# shows the clamped value).
_CONFIDENCE_CAPS = {
    ORIGIN_CONFIRMED_FACT: 1.0,
    ORIGIN_USER_FACT: 0.95,
    ORIGIN_AGENT_OBSERVATION: 0.85,
    ORIGIN_AGENT_INTERPRETATION: 0.7,
    ORIGIN_ASSUMPTION: 0.5,
}
_ORIGIN_RANK = {
    ORIGIN_ASSUMPTION: 0,
    ORIGIN_AGENT_INTERPRETATION: 1,
    ORIGIN_AGENT_OBSERVATION: 2,
    ORIGIN_USER_FACT: 3,
    ORIGIN_CONFIRMED_FACT: 4,
}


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
        # F-B7: when set, user-approval boundaries require a valid
        # server-minted actor token, not a bare actor="user" string.
        self.actor_authority = None

    # -- internal helpers ------------------------------------------------------

    def _log(self, actor: str, action: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at)"
            " VALUES(?,?,?,?)", (actor, action, detail, _now()))

    def _quarantine_status(self) -> str:
        """'pending_review' once the schema CHECK admits it, else the
        'superseded'/superseded_by-NULL sentinel (see module docstring)."""
        row = self.db.query_one(
            "SELECT sql FROM sqlite_master WHERE type='table'"
            " AND name='memories'")
        if row and row.get("sql") and STATUS_PENDING_REVIEW in row["sql"]:
            return STATUS_PENDING_REVIEW
        return STATUS_SUPERSEDED

    @staticmethod
    def is_quarantined(row: dict | None) -> bool:
        if not row:
            return False
        if row.get("status") == STATUS_PENDING_REVIEW:
            return True
        return (row.get("status") == STATUS_SUPERSEDED
                and row.get("superseded_by") is None)

    def _fts_insert_trigger_is_conditional(self) -> bool:
        row = self.db.query_one(
            "SELECT sql FROM sqlite_master WHERE type='trigger'"
            " AND name='memories_ai'")
        sql = (row or {}).get("sql") or ""
        return "new.status" in sql

    def _activate_quarantined(self, memory_id: int, actor: str,
                              reason: str) -> bool:
        """pending_review -> active. Never activates deleted/superseded."""
        try:
            cur = self.db.execute(
                "UPDATE memories SET status = 'active', superseded_by = NULL,"
                " updated_at = ? WHERE id = ? AND (status = 'pending_review'"
                " OR (status = 'superseded' AND superseded_by IS NULL))",
                (_now(), memory_id))
        except sqlite3.IntegrityError as exc:
            # Partial unique index (content_hash, kind) WHERE active:
            # an active duplicate already exists, so activating this
            # candidate would create two live copies.
            raise MemoryError(
                f"activating memory {memory_id} would duplicate an "
                "existing active memory with the same content") from exc
        if cur.rowcount == 1:
            self._log(actor, "memory_activated",
                      f"memory {memory_id} pending_review -> active ({reason})")
            return True
        return False

    def _quarantine(self, memory_id: int, actor: str, reason: str) -> bool:
        """active -> pending_review (candidate held out of retrieval)."""
        cur = self.db.execute(
            "UPDATE memories SET status = ?, superseded_by = NULL,"
            " updated_at = ? WHERE id = ? AND status = 'active'",
            (self._quarantine_status(), _now(), memory_id))
        if cur.rowcount == 1:
            self._log(actor, "memory_quarantined",
                      f"memory {memory_id} active -> pending_review ({reason})")
            return True
        return False

    def _delete_row(self, memory_id: int, actor: str, reason: str) -> bool:
        row = self.get(memory_id)
        if not row or row["status"] == STATUS_DELETED:
            return False
        cur = self.db.execute(
            "UPDATE memories SET status = 'deleted', updated_at = ?"
            " WHERE id = ? AND status != 'deleted'", (_now(), memory_id))
        if cur.rowcount == 1:
            self._log(actor, "memory_deleted",
                      f"memory {memory_id} {row['status']} -> deleted ({reason})")
            return True
        return False

    @staticmethod
    def _check_actor(actor: str | None) -> None:
        if actor not in _ACTORS:
            raise MemoryError(f"unknown actor {actor!r}")

    def _require_user(self, actor: str | None, action: str,
                      actor_token: str | None = None) -> None:
        if actor != "user":
            raise MemoryError(
                f"{action} requires explicit user approval "
                f"(actor='user'); refusing actor={actor!r}")
        if self.actor_authority is not None:
            from nova.core.actor_auth import ActorAuthError
            try:
                self.actor_authority.require("user", actor_token)
            except ActorAuthError as exc:
                raise MemoryError(
                    f"{action} requires authenticated user actor: {exc}"
                ) from exc

    # -- evidence validation ---------------------------------------------------

    def _validate_evidence(self, origin: str, evidence: str | None,
                           actor: str | None = None) -> dict:
        """Validate evidence for an origin; return what it establishes.

        Returns {"user_token": bool, "user_msg": bool, "citation": bool}.
        Unsafe paths closed (B1): agent origins citing user-authorisation
        tokens, user/confirmed facts citing assistant/system messages,
        confirmed_fact with no user provenance, and unverifiable free-text
        evidence from non-user callers.
        """
        info = {"user_token": False, "user_msg": False, "citation": False}
        if origin in EVIDENCE_REQUIRED and not (evidence and evidence.strip()):
            raise EvidenceError(
                f"origin {origin!r} requires an evidence reference; refusing to store")
        if evidence:
            if not isinstance(evidence, str):
                raise EvidenceError("evidence must be a string")
            for token in re.split(r"[,\s]+", evidence.strip()):
                if not token:
                    continue
                if token.startswith("msg:"):
                    ref = token[4:]
                    row = None
                    if ref.isdigit():
                        row = self.db.query_one(
                            "SELECT id, role FROM messages WHERE id = ?",
                            (int(ref),))
                    if not row:
                        raise EvidenceError(
                            f"evidence citation {token!r} does not reference a "
                            "stored message")
                    info["citation"] = True
                    if row["role"] == "user":
                        info["user_msg"] = True
                    elif origin in USER_ORIGINS:
                        raise EvidenceError(
                            f"origin {origin!r} cannot cite a "
                            f"{row['role']} message ({token!r}); user "
                            "provenance requires a user message")
                elif token.startswith("conversation:"):
                    ref = token[len("conversation:"):]
                    if not ref or not self.db.query_one(
                            "SELECT id FROM conversations WHERE id = ?", (ref,)):
                        raise EvidenceError(
                            f"evidence citation {token!r} does not reference a "
                            "stored conversation")
                    info["citation"] = True
                elif token in _USER_TOKENS:
                    if origin in EVIDENCE_REQUIRED:
                        raise EvidenceError(
                            f"evidence token {token!r} asserts a user action "
                            f"and is not accepted for agent origin {origin!r}")
                    if actor not in _USER_TOKEN_ACTORS:
                        raise EvidenceError(
                            f"evidence token {token!r} asserts a user action "
                            f"and is only honoured for actor='user' or "
                            f"'dashboard'; refusing actor={actor!r}")
                    info["user_token"] = True
                elif actor == "user":
                    continue  # free-text note from the user themselves
                else:
                    raise EvidenceError(
                        f"unverifiable evidence {token!r} for origin "
                        f"{origin!r}; cite msg:<id> or conversation:<id>")
        if origin in EVIDENCE_REQUIRED and not info["citation"]:
            raise EvidenceError(
                f"origin {origin!r} requires a msg:<id> or "
                "conversation:<id> citation")
        if origin == ORIGIN_CONFIRMED_FACT and not (
                info["user_token"] or info["user_msg"] or actor == "user"):
            raise EvidenceError(
                "confirmed_fact requires a user-authorisation token, a "
                "citation of a user message, or actor='user'")
        return info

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
        actor: str | None = None,
        pending_review: bool = False,
    ) -> int:
        """Store a memory atomically (see ``_add_inner`` for semantics).

        The duplicate check, insert/upgrade and audit log run in one
        ``db.tx()``: the outermost transaction is BEGIN IMMEDIATE, so
        concurrent writers (threads sharing this Database, or other
        connections) serialise instead of both passing the duplicate
        check and inserting two active copies, and a crash cannot
        leave an inserted row without its audit entry. Nested callers
        (supersede/resolve already in a tx) compose via savepoints.
        The partial unique index on active (content_hash, kind) is
        the backstop for writers that bypass this method; if it ever
        fires here, return the existing active duplicate instead of
        leaking a raw IntegrityError.
        """
        with self.db.tx():
            try:
                with self.db.tx():
                    return self._add_inner(
                        kind, origin, content, importance,
                        evidence=evidence, conversation_id=conversation_id,
                        confidence=confidence, actor=actor,
                        pending_review=pending_review)
            except sqlite3.IntegrityError:
                if isinstance(content, str):
                    row = self.db.query_one(
                        "SELECT id FROM memories WHERE content_hash = ?"
                        " AND kind = ? AND status = 'active' ORDER BY id",
                        (content_hash(content.strip()), kind))
                    if row:
                        return int(row["id"])
                raise

    def _add_inner(
        self,
        kind: str,
        origin: str,
        content: str,
        importance: float,
        *,
        evidence: str | None = None,
        conversation_id: str | None = None,
        confidence: float = 1.0,
        actor: str | None = None,
        pending_review: bool = False,
    ) -> int:
        """Store a memory. ``pending_review=True`` quarantines it.

        Exact-duplicate handling never resurrects or quarantines an
        already-live row: an active duplicate is returned as-is (with an
        origin upgrade if the new claim is user-grade), a quarantined
        duplicate stays quarantined unless the caller is the user
        asserting it, and re-adding content the user deleted creates a
        quarantined candidate (agent/unverified callers) rather than
        silently reactivating deleted content.
        """
        self._check_actor(actor)
        if kind not in ALL_KINDS:
            raise MemoryError(f"unknown memory kind {kind!r}")
        if origin not in ALL_ORIGINS:
            raise MemoryError(f"unknown memory origin {origin!r}")
        for name, value in (("importance", importance), ("confidence", confidence)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
                raise MemoryError(f"{name} must be a finite number in [0, 1]")
        if not isinstance(content, str):
            raise MemoryError("memory content must be a string")
        content = content.strip()
        if not content:
            raise MemoryError("memory content must not be empty")
        if len(content) > _MAX_CONTENT:
            raise MemoryError("memory content too long")
        info = self._validate_evidence(origin, evidence, actor)
        confidence = min(float(confidence), _CONFIDENCE_CAPS[origin])
        # Citing a user message is provenance for a user-grade claim; it
        # does NOT authorise an agent-origin caller (resurrection of
        # deleted content, approval, ...).
        user_authorised = bool(
            actor == "user" or info["user_token"]
            or (origin in USER_ORIGINS and info["user_msg"]))
        digest = content_hash(content)
        duplicates = self.db.query(
            "SELECT * FROM memories WHERE content_hash = ? AND kind = ?"
            " ORDER BY id", (digest, kind))
        for row in duplicates:
            if row["status"] == STATUS_ACTIVE:
                if _ORIGIN_RANK[origin] > _ORIGIN_RANK[row["origin"]] \
                        and origin in USER_ORIGINS:
                    self.db.execute(
                        "UPDATE memories SET origin = ?, evidence = ?,"
                        " confidence = ?, updated_at = ? WHERE id = ?"
                        " AND status = 'active'",
                        (origin, evidence,
                         max(float(row["confidence"]), confidence),
                         _now(), row["id"]))
                    self._log(actor or "system", "memory_origin_upgraded",
                              f"memory {row['id']} {row['origin']} -> {origin}"
                              " (duplicate user assertion)")
                return int(row["id"])
        for row in duplicates:
            if self.is_quarantined(row):
                if user_authorised and origin in USER_ORIGINS \
                        and not pending_review:
                    self.db.execute(
                        "UPDATE memories SET origin = ?, evidence = ?,"
                        " confidence = ? WHERE id = ?",
                        (origin, evidence,
                         max(float(row["confidence"]), confidence), row["id"]))
                    self._activate_quarantined(
                        row["id"], "user", "user asserted quarantined duplicate")
                return int(row["id"])
        # No live/quarantined duplicate. If this content was deleted or
        # superseded before, only an authorised user assertion may bring
        # it back live; anyone else gets a quarantined candidate.
        quarantine = bool(pending_review)
        if duplicates and not user_authorised:
            quarantine = True
        status = self._quarantine_status() if quarantine else STATUS_ACTIVE
        now = _now()
        cur = self.db.execute(
            "INSERT INTO memories(kind, origin, content, importance, confidence,"
            " evidence, conversation_id, content_hash, status, created_at,"
            " updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (kind, origin, content, importance, confidence, evidence,
             conversation_id, digest, status, now, now),
        )
        memory_id = int(cur.lastrowid)
        if quarantine:
            # The legacy FTS insert trigger indexes every inserted row;
            # drop quarantined rows from the index so they cannot match
            # even if a future query forgets the status filter. (Once
            # db.py makes the trigger conditional on status='active',
            # this manual delete must not run — deleting a non-indexed
            # FTS row corrupts the index — hence the trigger check.)
            if not self._fts_insert_trigger_is_conditional():
                self.db.execute(
                    "INSERT INTO memories_fts(memories_fts, rowid, content)"
                    " VALUES('delete', ?, ?)", (memory_id, content))
            self._log(actor or "system", "memory_quarantined",
                      f"memory {memory_id} created in pending_review"
                      + (" (previously deleted/superseded content)"
                         if duplicates and not pending_review else ""))
        return memory_id

    def get(self, memory_id: int) -> dict | None:
        return self.db.query_one("SELECT * FROM memories WHERE id = ?", (memory_id,))

    def active(self, kind: str | None = None, limit: int = 500) -> list[dict]:
        """Live memories only; quarantined/deleted/superseded excluded."""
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

    def list_pending_review(self, limit: int = 200) -> list[dict]:
        """Quarantined candidates awaiting explicit user approval."""
        limit = max(1, min(int(limit), 10_000))
        return self.db.query(
            "SELECT * FROM memories WHERE status = 'pending_review'"
            " OR (status = 'superseded' AND superseded_by IS NULL)"
            " ORDER BY id LIMIT ?", (limit,))

    def approve_pending(self, memory_id: int, *, actor: str | None = None,
                     actor_token: str | None = None) -> dict:
        """User approval: quarantined candidate becomes live.

        Refuses if the candidate still has pending contradictions — those
        must be resolved explicitly so approval cannot bypass review.
        Never activates a deleted/superseded row.
        """
        self._require_user(actor, "approve_pending", actor_token)
        with self.db.tx():
            row = self.get(memory_id)
            if not row or not self.is_quarantined(row):
                raise MemoryError(f"memory {memory_id} is not pending review")
            pending = self.db.query_one(
                "SELECT COUNT(*) AS n FROM memory_contradictions"
                " WHERE candidate_memory_id = ? AND status = 'pending'",
                (memory_id,))
            if pending and int(pending["n"]) > 0:
                raise MemoryError(
                    f"memory {memory_id} has pending contradictions; "
                    "resolve them instead of approving directly")
            if not self._activate_quarantined(memory_id, "user",
                                              "approve_pending"):
                raise MemoryError(f"memory {memory_id} is not pending review")
            return self.get(memory_id)

    def reject_pending(self, memory_id: int, *, actor: str | None = None,
                     actor_token: str | None = None) -> dict:
        """User rejection: quarantined candidate is deleted, never live."""
        self._require_user(actor, "reject_pending", actor_token)
        with self.db.tx():
            row = self.get(memory_id)
            if not row or not self.is_quarantined(row):
                raise MemoryError(f"memory {memory_id} is not pending review")
            self._delete_row(memory_id, "user", "reject_pending")
            self.db.execute(
                "UPDATE memory_contradictions SET status = 'rejected',"
                " decided_at = ? WHERE candidate_memory_id = ?"
                " AND status = 'pending'", (_now(), memory_id))
            return self.get(memory_id)

    def supersede(
        self, old_id: int, kind: str, origin: str, content: str,
        importance: float, *, evidence: str | None = None,
        confidence: float = 1.0, confirmed_by_user: bool = False,
        actor: str | None = None,
    ) -> int:
        """Replace a memory — only with explicit user approval (A4/B1).

        Approved when ``actor="user"``, ``confirmed_by_user=True`` together
        with ``actor="user"`` (the flag alone, from any other actor, is
        refused), or the evidence carries a
        user-authorisation token / cites a user message. Otherwise —
        including a bare ``user_fact`` claim with no evidence, whose origin
        is itself unverified — the replacement is quarantined, flagged for
        contradiction review, and ``MemoryError`` is raised; the existing
        memory stays live and the candidate stays out of retrieval.
        """
        self._check_actor(actor)
        if confirmed_by_user and actor != "user":
            raise MemoryError(
                "confirmed_by_user is only honoured with actor='user'; "
                f"refusing actor={actor!r}")
        old = self.get(old_id)
        if not old or old["status"] != STATUS_ACTIVE:
            raise MemoryError(f"memory {old_id} is not active")
        # Peek at evidence provenance without storing anything yet.
        try:
            info = self._validate_evidence(origin, evidence, actor)
        except EvidenceError:
            if origin == ORIGIN_CONFIRMED_FACT and actor != "user" \
                    and not confirmed_by_user:
                # Unverified confirmed_fact replacement: quarantine-flag
                # path below needs a storable origin; downgrade the claim.
                origin = ORIGIN_AGENT_INTERPRETATION
                if not (evidence and evidence.strip()):
                    raise
                info = self._validate_evidence(origin, evidence, actor)
            else:
                raise
        approved = bool(
            actor == "user" or confirmed_by_user
            or info["user_token"]
            or (origin in USER_ORIGINS and info["user_msg"]))
        if not approved:
            candidate_id = self.add(
                kind, origin, content, importance, evidence=evidence,
                confidence=confidence, actor=actor, pending_review=True)
            if candidate_id == old_id:
                return old_id  # identical content; nothing to replace
            candidate = self.get(candidate_id)
            if candidate and candidate["status"] == STATUS_ACTIVE:
                raise MemoryError(
                    "replacement duplicates an already-active memory "
                    f"({candidate_id}); user approval required to supersede "
                    f"memory {old_id}")
            self.flag_contradiction(old_id, candidate_id,
                                    similarity=None, evidence=evidence)
            raise MemoryError(
                "replacement cannot supersede without explicit user "
                "approval; candidate quarantined for contradiction review")
        with self.db.tx():
            old = self.get(old_id)
            if not old or old["status"] != STATUS_ACTIVE:
                raise MemoryError(f"memory {old_id} is not active")
            new_id = self.add(kind, origin, content, importance,
                              evidence=evidence, confidence=confidence,
                              conversation_id=old["conversation_id"],
                              actor="user")
            if new_id == old_id:
                return new_id
            new_row = self.get(new_id)
            if self.is_quarantined(new_row):
                # Explicit approval activates the quarantined duplicate.
                self._activate_quarantined(new_id, "user",
                                           "approved supersede")
            elif not new_row or new_row["status"] != STATUS_ACTIVE:
                raise MemoryError(
                    f"replacement memory {new_id} is not available")
            cur = self.db.execute(
                "UPDATE memories SET status = 'superseded', superseded_by = ?,"
                " updated_at = ? WHERE id = ? AND status = 'active'",
                (new_id, _now(), old_id))
            if cur.rowcount != 1:
                raise MemoryError(f"memory {old_id} is not active")
            self._log("user", "memory_superseded",
                      f"memory {old_id} active -> superseded by {new_id}")
            return new_id

    def delete(self, memory_id: int, *, actor: str | None = None,
               actor_token: str | None = None) -> None:
        """User-controlled soft delete; FTS index drops it immediately.

        An explicit agent actor is refused; the legacy no-actor call is
        the dashboard path (wiring: pass actor="user" after auth).
        """
        self._check_actor(actor)
        if actor == "agent":
            raise MemoryError("agent actor cannot delete memories")
        if self.actor_authority is not None:
            self._require_user(actor or "user", "delete", actor_token)
        self._delete_row(memory_id, actor or "user", "explicit delete")

    def purge(self, memory_id: int, *, actor: str | None = None,
               actor_token: str | None = None) -> None:
        """User-controlled hard delete (privacy path)."""
        self._check_actor(actor)
        if actor == "agent":
            raise MemoryError("agent actor cannot purge memories")
        if self.actor_authority is not None:
            self._require_user(actor or "user", "purge", actor_token)
        with self.db.tx():
            self.db.execute(
                "DELETE FROM memory_contradictions WHERE existing_memory_id = ?"
                " OR candidate_memory_id = ?", (memory_id, memory_id))
            cur = self.db.execute(
                "DELETE FROM memories WHERE id = ?", (memory_id,))
            if cur.rowcount == 1:
                self._log(actor or "user", "memory_purged",
                          f"memory {memory_id} hard-deleted")

    def purge_all(self, *, actor: str | None = None,
                  actor_token: str | None = None) -> int:
        """Hard-delete every memory incl. quarantined/deleted (privacy)."""
        self._check_actor(actor)
        if actor == "agent":
            raise MemoryError("agent actor cannot purge memories")
        if self.actor_authority is not None:
            self._require_user(actor or "user", "purge", actor_token)
        with self.db.tx():
            rows = self.db.query("SELECT id FROM memories ORDER BY id")
            for row in rows:
                self.purge(row["id"], actor=actor, actor_token=actor_token)
            return len(rows)

    def correct(self, memory_id: int, new_content: str, *,
                actor: str | None = None,
                actor_token: str | None = None) -> None:
        """User correction: re-stamps origin/evidence, audited (B1).

        Requires explicit ``actor="user"``: without it any core caller
        could launder an assumption into a confirmed_fact. A quarantined
        row stays quarantined after correction — correction is not
        approval. Deleted/superseded rows cannot be corrected back to life.
        """
        self._require_user(actor, "correct", actor_token)
        if not isinstance(new_content, str):
            raise MemoryError("corrected content must be a string")
        new_content = new_content.strip()
        if not new_content:
            raise MemoryError("corrected content must not be empty")
        if len(new_content) > _MAX_CONTENT:
            raise MemoryError("memory content too long")
        with self.db.tx():
            row = self.get(memory_id)
            if not row or not (row["status"] == STATUS_ACTIVE
                               or self.is_quarantined(row)):
                raise MemoryError(f"memory {memory_id} is not active")
            try:
                self.db.execute(
                    "UPDATE memories SET content = ?,"
                    " origin = 'confirmed_fact',"
                    " evidence = 'user:correction', confidence = 1.0,"
                    " content_hash = ?, updated_at = ? WHERE id = ?",
                    (new_content, content_hash(new_content), _now(),
                     memory_id))
            except sqlite3.IntegrityError as exc:
                raise MemoryError(
                    "correction would duplicate an existing active "
                    "memory with the same content") from exc
            self._log("user", "memory_corrected",
                      f"memory {memory_id} corrected (origin re-stamped)")

    # -- contradiction review (quarantine gate, no cosine auto-supersede) -------

    def flag_contradiction(self, existing_id: int, candidate_id: int | None,
                           *, similarity: float | None = None,
                           evidence: str | None = None,
                           candidate_content: str | None = None,
                           candidate_origin: str | None = None) -> int | None:
        """Queue a contradiction atomically (see inner for semantics).

        The pending-duplicate check and the insert/quarantine/log run
        in one ``db.tx()`` so concurrent flaggers cannot both pass
        the check and queue duplicate pending rows.
        """
        with self.db.tx():
            return self._flag_contradiction_inner(
                existing_id, candidate_id, similarity=similarity,
                evidence=evidence, candidate_content=candidate_content,
                candidate_origin=candidate_origin)

    def _flag_contradiction_inner(
            self, existing_id: int, candidate_id: int | None,
            *, similarity: float | None = None,
                           evidence: str | None = None,
                           candidate_content: str | None = None,
                           candidate_origin: str | None = None) -> int | None:
        """Queue a potential contradiction and quarantine the candidate.

        The candidate is held out of retrieval/search/export from this
        moment until explicit user resolution. A deleted or genuinely
        superseded candidate is never flagged (and never resurrected).
        """
        if candidate_id is not None and candidate_id == existing_id:
            return None
        existing = self.get(existing_id)
        if not existing:
            return None
        candidate = self.get(candidate_id) if candidate_id is not None else None
        if candidate_id is not None:
            if not candidate or candidate["status"] == STATUS_DELETED \
                    or (candidate["status"] == STATUS_SUPERSEDED
                        and not self.is_quarantined(candidate)):
                return None
        dupe = self.db.query_one(
            "SELECT id FROM memory_contradictions WHERE existing_memory_id = ?"
            " AND candidate_memory_id IS ? AND status = 'pending'",
            (existing_id, candidate_id))
        if dupe:
            if candidate and candidate["status"] == STATUS_ACTIVE:
                self._quarantine(candidate_id, "system",
                                 "contradiction candidate")
            return int(dupe["id"])
        with self.db.tx():
            cur = self.db.execute(
                "INSERT INTO memory_contradictions(existing_memory_id,"
                " candidate_memory_id, candidate_content, candidate_origin,"
                " evidence, similarity, created_at) VALUES(?,?,?,?,?,?,?)",
                (existing_id, candidate_id, candidate_content, candidate_origin,
                 evidence, similarity, _now()))
            contradiction_id = int(cur.lastrowid)
            if candidate and candidate["status"] == STATUS_ACTIVE:
                self._quarantine(candidate_id, "system",
                                 f"contradiction {contradiction_id} candidate")
            self._log("system", "contradiction_flagged",
                      f"contradiction {contradiction_id}: existing "
                      f"{existing_id} vs candidate {candidate_id}")
            return contradiction_id

    def detect_contradictions(self, memory_id: int) -> list[int]:
        """Flag similar-but-different active memories; quarantine candidate.

        Call only for unapproved candidates (consolidation output, agent
        replacements): flagging quarantines ``memory_id`` until review.
        Scans all kinds and all importance levels (see threshold note at
        CONTRADICTION_SIMILARITY); never auto-supersedes the existing row.
        """
        candidate = self.get(memory_id)
        if not candidate or not (candidate["status"] == STATUS_ACTIVE
                                 or self.is_quarantined(candidate)):
            return []
        vec = embeddings.embed(candidate["content"])
        flagged = []
        rows = self.db.query(
            "SELECT * FROM memories WHERE status = 'active'"
            " AND id != ? ORDER BY id LIMIT ?",
            (memory_id, _DETECT_SCAN_LIMIT))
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
            " e.status AS existing_status,"
            " cand.content AS candidate_stored_content,"
            " cand.origin AS candidate_stored_origin,"
            " cand.status AS candidate_status"
            " FROM memory_contradictions c"
            " JOIN memories e ON e.id = c.existing_memory_id"
            " LEFT JOIN memories cand ON cand.id = c.candidate_memory_id"
            " WHERE c.status = ? ORDER BY c.created_at, c.rowid", (status,))

    def resolve_contradiction(self, contradiction_id: int, accept: bool, *,
                              actor: str | None = None,
                              actor_token: str | None = None) -> dict:
        """Explicit user decision on a quarantined candidate (A4).

        Requires ``actor="user"``. Accept: candidate becomes live, the
        existing memory is superseded by it, and any other pending
        contradictions for the same candidate are resolved the same way
        (accepted, their existing memories superseded) so a later reject
        cannot delete an accepted candidate. Reject: a quarantined
        candidate is deleted (kept quarantined only while other pending
        contradictions still reference it); an already-active candidate
        is NEVER deleted or quarantined by a reject. Accept NEVER
        resurrects a deleted/superseded candidate: such a contradiction
        is marked rejected, the existing memory is untouched, and the
        result says why.
        """
        self._require_user(actor, "resolve_contradiction", actor_token)
        if not isinstance(accept, bool):
            raise MemoryError("accept must be a boolean")
        with self.db.tx():
            row = self.db.query_one(
                "SELECT * FROM memory_contradictions WHERE id = ?"
                " AND status = 'pending'", (contradiction_id,))
            if not row:
                raise MemoryError(
                    f"no pending contradiction {contradiction_id}")
            existing_id = row["existing_memory_id"]
            candidate_id = row["candidate_memory_id"]
            candidate = self.get(candidate_id) if candidate_id else None
            result_status = "accepted" if accept else "rejected"
            reason = None
            if accept and candidate_id is not None and (
                    not candidate
                    or candidate["status"] == STATUS_DELETED
                    or (candidate["status"] == STATUS_SUPERSEDED
                        and not self.is_quarantined(candidate))):
                # Deleted content must not come back via review.
                result_status = "rejected"
                reason = "candidate_deleted_or_superseded"
            cur = self.db.execute(
                "UPDATE memory_contradictions SET status = ?, decided_at = ?"
                " WHERE id = ? AND status = 'pending'",
                (result_status, _now(), contradiction_id))
            if cur.rowcount != 1:
                raise MemoryError("contradiction already decided")
            if result_status == "accepted":
                if candidate_id is None:
                    existing = self.get(existing_id)
                    if not (row["candidate_content"] or "").strip():
                        raise MemoryError(
                            "contradiction has no candidate content")
                    candidate_id = self.add(
                        existing["kind"] if existing else "fact",
                        ORIGIN_CONFIRMED_FACT, row["candidate_content"],
                        existing["importance"] if existing else 0.5,
                        evidence="user:confirmation", actor="user")
                    if self.is_quarantined(self.get(candidate_id)):
                        self._activate_quarantined(
                            candidate_id, "user",
                            f"contradiction {contradiction_id} accepted")
                elif self.is_quarantined(candidate):
                    if not self._activate_quarantined(
                            candidate_id, "user",
                            f"contradiction {contradiction_id} accepted"):
                        raise MemoryError(
                            f"candidate {candidate_id} is not pending review")
                # Candidate already active (legacy pre-quarantine row):
                # explicit acceptance simply confirms it.
                cur = self.db.execute(
                    "UPDATE memories SET status = 'superseded',"
                    " superseded_by = ?, updated_at = ?"
                    " WHERE id = ? AND status = 'active' AND id != ?",
                    (candidate_id, _now(), existing_id, candidate_id))
                if cur.rowcount == 1:
                    self._log("user", "memory_superseded",
                              f"memory {existing_id} active -> superseded "
                              f"by {candidate_id} (contradiction "
                              f"{contradiction_id} accepted)")
                # Resolve every other pending contradiction for this
                # candidate identically: the user accepted the candidate,
                # so no pending row may later reject/delete it.
                others = self.db.query(
                    "SELECT id, existing_memory_id FROM memory_contradictions"
                    " WHERE candidate_memory_id = ? AND status = 'pending'"
                    " AND id != ?", (candidate_id, contradiction_id))
                for other in others:
                    self.db.execute(
                        "UPDATE memory_contradictions SET status = 'accepted',"
                        " decided_at = ? WHERE id = ? AND status = 'pending'",
                        (_now(), other["id"]))
                    cur = self.db.execute(
                        "UPDATE memories SET status = 'superseded',"
                        " superseded_by = ?, updated_at = ?"
                        " WHERE id = ? AND status = 'active' AND id != ?",
                        (candidate_id, _now(), other["existing_memory_id"],
                         candidate_id))
                    if cur.rowcount == 1:
                        self._log(
                            "user", "memory_superseded",
                            f"memory {other['existing_memory_id']} active -> "
                            f"superseded by {candidate_id} (contradiction "
                            f"{other['id']} accepted with {contradiction_id})")
            elif not accept and candidate_id is not None and candidate:
                if candidate["status"] == STATUS_ACTIVE:
                    # Rejecting a contradiction must never delete (or
                    # quarantine) a live candidate — e.g. one already
                    # accepted via another contradiction.
                    reason = "candidate_active_kept"
                else:
                    others = self.db.query_one(
                        "SELECT COUNT(*) AS n FROM memory_contradictions"
                        " WHERE candidate_memory_id = ? AND status = 'pending'",
                        (candidate_id,))
                    if others and int(others["n"]) > 0:
                        reason = "kept_quarantined_other_contradictions_pending"
                    elif candidate["status"] != STATUS_DELETED:
                        self._delete_row(
                            candidate_id, "user",
                            f"contradiction {contradiction_id} rejected")
            self._log("user", "contradiction_resolved",
                      f"contradiction {contradiction_id} -> {result_status}"
                      + (f" ({reason})" if reason else ""))
            return {"id": contradiction_id, "status": result_status,
                    "existing_memory_id": existing_id,
                    "candidate_memory_id": candidate_id, "reason": reason}

    # -- search / maintenance -------------------------------------------------------

    def search(
        self, query: str, *, limit: int = 8, include_assumptions: bool = False,
    ) -> list[dict]:
        """FTS search over live memories; quarantined rows never match."""
        if not query.strip():
            return []
        limit = max(1, min(int(limit), 200))
        assumption_clause = "" if include_assumptions else \
            "AND m.origin != 'assumption' "
        return self.db.query(
            "SELECT m.* FROM memories_fts f JOIN memories m ON m.id = f.rowid "
            "WHERE memories_fts MATCH ? AND m.status = 'active' "
            + assumption_clause +
            "ORDER BY rank, m.importance DESC, m.id DESC LIMIT ?",
            (sanitize_fts_query(query), limit),
        )

    def prune(self, keep_max: int = 500, *, enabled: bool = False,
              max_delete: int = 100) -> int:
        """Opt-in maintenance prune (A6). Default: deletes nothing.

        The hourly maintenance loop calls ``prune()`` with no arguments,
        so the default must preserve user data. When explicitly enabled,
        only agent-origin memories beyond ``keep_max`` active rows are
        soft-deleted (lowest importance first, at most ``max_delete``
        per run); user_fact/confirmed_fact rows are never pruned, even
        if that leaves the store above ``keep_max``. Every deletion is
        logged to ``decision_log``.
        """
        if isinstance(keep_max, bool) or not isinstance(keep_max, int) \
                or keep_max < 0:
            raise MemoryError("keep_max must be an integer >= 0")
        if isinstance(max_delete, bool) or not isinstance(max_delete, int) \
                or max_delete < 0:
            raise MemoryError("max_delete must be an integer >= 0")
        if not enabled:
            return 0
        with self.db.tx():
            total = int(self.db.query_one(
                "SELECT COUNT(*) AS n FROM memories"
                " WHERE status = 'active'")["n"])
            excess = total - keep_max
            if excess <= 0 or max_delete == 0:
                return 0
            rows = self.db.query(
                "SELECT id FROM memories WHERE status = 'active'"
                " AND origin IN ('agent_observation',"
                " 'agent_interpretation', 'assumption')"
                " ORDER BY importance ASC, id ASC LIMIT ?",
                (min(excess, max_delete),))
            deleted = 0
            for row in rows:
                if self._delete_row(row["id"], "maintenance",
                                    f"prune keep_max={keep_max}"):
                    deleted += 1
            if deleted:
                self._log("maintenance", "memory_prune_run",
                          f"pruned {deleted} agent-origin memories "
                          f"(keep_max={keep_max})")
            return deleted

    def run_maintenance(self, *, enabled: bool = False,
                        keep_max: int = 500) -> dict:
        """Maintenance entry point for the integrator's loop.

        Safe by default: with ``enabled=False`` (the default) nothing is
        deleted. Wire an explicit user/config opt-in to pass True.
        """
        return {"enabled": bool(enabled),
                "pruned": self.prune(keep_max, enabled=enabled)}

    def export_all(self, include_inactive: bool = False, *,
                   include_pending_review: bool = False,
                   actor: str | None = None,
                   actor_token: str | None = None) -> str:
        """Export live memories by default.

        Quarantined and deleted/superseded content is excluded unless
        explicitly requested; ``include_inactive=True`` (which exposes
        deleted content) requires ``actor="user"``.
        """
        self._check_actor(actor)
        if include_inactive:
            self._require_user(actor, "export_all(include_inactive=True)", actor_token)
            rows = self.db.query("SELECT * FROM memories ORDER BY id")
        elif include_pending_review:
            rows = self.db.query(
                "SELECT * FROM memories WHERE status = 'active'"
                " OR status = 'pending_review'"
                " OR (status = 'superseded' AND superseded_by IS NULL)"
                " ORDER BY id")
        else:
            rows = self.db.query(
                "SELECT * FROM memories WHERE status = 'active' ORDER BY id")
        return json.dumps(rows, indent=2)
