"""Adaptive learning from explicit and implicit feedback.

- Explicit feedback lands at 0.9 confidence and stamps source='explicit'
  (so decay can never drain it); implicit starts at 0.2 with reinforcement
  (+0.1) and slow decay (-0.05).
- Implicit feedback can reinforce an established value but can never
  overwrite an explicit or gate-clearing value with a different one.
- Preferences enter prompts only above the 0.6 gate, as key -> value.
- Negative feedback deletes the preference.
- Trait proposals are bounded (±0.1) and go to the approval queue — the
  learning engine never applies trait changes directly and has no access to
  permissions, autonomy or identity APIs (structural guard). Deciding a
  proposal is a CAS transition inside a transaction, so concurrent
  decisions apply the trait delta at most once.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import uuid

from nova.core.personality import Personality
from nova.db import Database

logger = logging.getLogger(__name__)

CONFIDENCE_GATE = 0.6
EXPLICIT_CONFIDENCE = 0.9
IMPLICIT_CONFIDENCE = 0.2
IMPLICIT_REINFORCE = 0.1
IMPLICIT_DECAY = 0.05
TRAIT_PROPOSAL_LIMIT = 0.1

MAX_KEY_LENGTH = 200
MAX_VALUE_LENGTH = 1000
MAX_REASON_LENGTH = 1000

_TRAITS = ("warmth", "humor", "formality", "verbosity", "proactivity")


class LearningEngine:
    def __init__(self, db: Database, personality: Personality) -> None:
        self.db = db
        self.personality = personality

    # -- preferences ---------------------------------------------------------

    def _now(self) -> str:
        return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    def record_feedback(
        self, key: str, value: str, kind: str = "explicit", positive: bool = True,
    ) -> dict:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("preference key must not be empty")
        key = key.strip().lower()
        if len(key) > MAX_KEY_LENGTH:
            raise ValueError(f"preference key exceeds {MAX_KEY_LENGTH} characters")
        if kind not in ("explicit", "implicit"):
            raise ValueError("kind must be 'explicit' or 'implicit'")
        if not positive:
            self.db.execute("DELETE FROM preferences WHERE key = ?", (key,))
            return {"key": key, "deleted": True}
        if not isinstance(value, str) or not value.strip():
            raise ValueError("preference value must not be empty")
        value = value.strip()
        if len(value) > MAX_VALUE_LENGTH:
            raise ValueError(f"preference value exceeds {MAX_VALUE_LENGTH} characters")

        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT * FROM preferences WHERE key = ?", (key,)
            ).fetchone()
            existing = dict(row) if row is not None else None
            now = self._now()
            if existing is None:
                confidence = (
                    EXPLICIT_CONFIDENCE if kind == "explicit" else IMPLICIT_CONFIDENCE
                )
                conn.execute(
                    "INSERT INTO preferences(key, value, confidence, source, updated_at) "
                    "VALUES(?,?,?,?,?)",
                    (key, value, confidence, kind, now),
                )
            elif kind == "explicit":
                # Explicit feedback always wins and re-stamps the source so
                # the preference is immune to implicit decay.
                conn.execute(
                    "UPDATE preferences SET value = ?, confidence = ?, "
                    "source = 'explicit', updated_at = ? WHERE key = ?",
                    (value, EXPLICIT_CONFIDENCE, now, key),
                )
            elif existing["value"] == value:
                # Implicit reinforcement of the same value; source is left
                # untouched so an explicit preference stays explicit.
                confidence = round(
                    min(1.0, float(existing["confidence"]) + IMPLICIT_REINFORCE), 10
                )
                conn.execute(
                    "UPDATE preferences SET confidence = ?, updated_at = ? "
                    "WHERE key = ?",
                    (confidence, now, key),
                )
            elif (
                existing["source"] == "explicit"
                or float(existing["confidence"]) >= CONFIDENCE_GATE
            ):
                # A stray implicit signal must not flip an established value.
                result = dict(existing)
                result["ignored"] = True
                result["note"] = (
                    "implicit feedback with a different value does not "
                    "overwrite an established preference"
                )
                return result
            else:
                # Below the gate and implicit: the new value starts over.
                conn.execute(
                    "UPDATE preferences SET value = ?, confidence = ?, "
                    "source = 'implicit', updated_at = ? WHERE key = ?",
                    (value, IMPLICIT_CONFIDENCE, now, key),
                )
            row = conn.execute(
                "SELECT * FROM preferences WHERE key = ?", (key,)
            ).fetchone()
            return dict(row)

    def apply_decay(self) -> None:
        """Periodic maintenance: implicit preferences drift toward deletion.

        Idempotent per call in effect size (one decay step); safe for a
        background loop to call on a schedule. Explicit preferences are
        never decayed or deleted here.
        """
        with self.db.tx() as conn:
            conn.execute(
                "UPDATE preferences SET confidence = "
                "MAX(0.0, ROUND(confidence - ?, 10)) WHERE source = 'implicit'",
                (IMPLICIT_DECAY,),
            )
            conn.execute(
                "DELETE FROM preferences "
                "WHERE source = 'implicit' AND confidence <= 0.0"
            )

    def active_preferences(self) -> dict[str, str]:
        rows = self.db.query(
            "SELECT key, value FROM preferences WHERE confidence >= ? ORDER BY key",
            (CONFIDENCE_GATE,),
        )
        return {r["key"]: r["value"] for r in rows}

    def preference_rows(self) -> list[dict]:
        return self.db.query("SELECT * FROM preferences ORDER BY confidence DESC, key")

    # -- personality proposals (never applied directly) ------------------------

    def propose_trait_change(self, trait: str, delta: float, reason: str) -> dict | None:
        """Queue a bounded trait-evolution proposal for user approval."""
        if trait not in _TRAITS:
            raise ValueError(f"unknown trait {trait!r}")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise ValueError("trait delta must be a number")
        if not math.isfinite(float(delta)):
            raise ValueError("trait delta must be finite")
        if not isinstance(reason, str):
            raise ValueError("proposal reason must be a string")
        reason = reason.strip()[:MAX_REASON_LENGTH]
        bounded = max(-TRAIT_PROPOSAL_LIMIT, min(TRAIT_PROPOSAL_LIMIT, float(delta)))
        rounded = round(bounded, 2)
        if rounded == 0:
            return None
        now = self._now()
        pid = f"trait:{trait}:{uuid.uuid4().hex}"
        content = json.dumps({
            "trait": trait,
            "delta": rounded,
            "current": self.personality.traits()[trait],
            "reason": reason,
        })
        self.db.execute(
            "INSERT INTO proposals(id, type, content, status, created_at) "
            "VALUES(?, 'trait_change', ?, 'pending', ?)",
            (pid, content, now),
        )
        return {"id": pid, "content": json.loads(content)}

    def decide_proposal(self, proposal_id: str, accept: bool) -> dict:
        """Decide a pending proposal exactly once (CAS + audit in one tx)."""
        if not isinstance(proposal_id, str) or not proposal_id:
            raise ValueError("proposal_id must be a non-empty string")
        status = "accepted" if accept else "declined"
        # Snapshot so a failed transaction cannot leave in-memory traits
        # ahead of the database.
        traits_before = self.personality.traits()
        try:
            with self.db.tx() as conn:
                row = conn.execute(
                    "SELECT * FROM proposals WHERE id = ?", (proposal_id,)
                ).fetchone()
                if row is None or row["status"] != "pending":
                    raise ValueError(f"no pending proposal {proposal_id!r}")
                trait_change: tuple[str, float] | None = None
                if accept and row["type"] == "trait_change":
                    try:
                        data = json.loads(row["content"])
                        trait_change = (data["trait"], data["delta"])
                    except (json.JSONDecodeError, KeyError, TypeError) as exc:
                        raise ValueError(
                            f"proposal {proposal_id!r} has corrupt content"
                        ) from exc
                cursor = conn.execute(
                    "UPDATE proposals SET status = ?, decided_at = ?, decision = ? "
                    "WHERE id = ? AND status = 'pending'",
                    (status, self._now(), status, proposal_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError(f"no pending proposal {proposal_id!r}")
                applied = None
                if trait_change is not None:
                    # evolve_trait persists via db.set_setting on the same
                    # connection, so it participates in this transaction.
                    applied = self.personality.evolve_trait(*trait_change)
                conn.execute(
                    "INSERT INTO decision_log(actor, action, detail, created_at) "
                    "VALUES('user','proposal_decision',?,?)",
                    (f"{proposal_id} -> {status}", self._now()),
                )
                return {
                    "proposal": proposal_id,
                    "status": status,
                    "applied_trait_value": applied,
                }
        except BaseException:
            if self.personality.traits() != traits_before:
                self.personality._traits = traits_before  # noqa: SLF001
            raise
