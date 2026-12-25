"""Adaptive learning from explicit and implicit feedback.

- Explicit feedback lands at 0.9 confidence; implicit at 0.2 with
  reinforcement (+0.1) and slow decay (-0.05).
- Preferences enter prompts only above the 0.6 gate.
- Negative feedback deletes the preference.
- Trait proposals are bounded (±0.1) and go to the approval queue — the
  learning engine never applies trait changes directly and has no access to
  permissions, autonomy or identity APIs (structural guard).
"""

from __future__ import annotations

import datetime as _dt
import json

from nova.core.personality import Personality
from nova.db import Database

CONFIDENCE_GATE = 0.6
EXPLICIT_CONFIDENCE = 0.9
IMPLICIT_CONFIDENCE = 0.2
IMPLICIT_REINFORCE = 0.1
IMPLICIT_DECAY = 0.05
TRAIT_PROPOSAL_LIMIT = 0.1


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
        key = key.strip().lower()
        if not key:
            raise ValueError("preference key must not be empty")
        if kind not in ("explicit", "implicit"):
            raise ValueError("kind must be 'explicit' or 'implicit'")
        if not positive:
            self.db.execute("DELETE FROM preferences WHERE key = ?", (key,))
            return {"key": key, "deleted": True}
        existing = self.db.query_one("SELECT * FROM preferences WHERE key = ?", (key,))
        if existing is None:
            confidence = EXPLICIT_CONFIDENCE if kind == "explicit" else IMPLICIT_CONFIDENCE
            self.db.execute(
                "INSERT INTO preferences(key, value, confidence, source, updated_at) "
                "VALUES(?,?,?,?,?)",
                (key, value, confidence, kind, self._now()),
            )
        else:
            confidence = float(existing["confidence"])
            if kind == "explicit":
                confidence = EXPLICIT_CONFIDENCE
            else:
                confidence = min(1.0, confidence + IMPLICIT_REINFORCE)
            self.db.execute(
                "UPDATE preferences SET value = ?, confidence = ?, updated_at = ? "
                "WHERE key = ?",
                (value, confidence, self._now(), key),
            )
        row = self.db.query_one("SELECT * FROM preferences WHERE key = ?", (key,))
        return dict(row)

    def apply_decay(self) -> None:
        """Periodic maintenance: implicit preferences drift toward deletion."""
        self.db.execute(
            "UPDATE preferences SET confidence = MAX(0.0, confidence - ?) "
            "WHERE source = 'implicit'",
            (IMPLICIT_DECAY,),
        )
        self.db.execute("DELETE FROM preferences WHERE confidence <= 0.0")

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
        if trait not in ("warmth", "humor", "formality", "verbosity", "proactivity"):
            raise ValueError(f"unknown trait {trait!r}")
        delta = max(-TRAIT_PROPOSAL_LIMIT, min(TRAIT_PROPOSAL_LIMIT, float(delta)))
        if delta == 0:
            return None
        now = self._now()
        pid = f"trait:{trait}:{now}"
        content = json.dumps({
            "trait": trait,
            "delta": round(delta, 2),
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
        row = self.db.query_one(
            "SELECT * FROM proposals WHERE id = ? AND status = 'pending'", (proposal_id,)
        )
        if not row:
            raise ValueError(f"no pending proposal {proposal_id!r}")
        status = "accepted" if accept else "declined"
        self.db.execute(
            "UPDATE proposals SET status = ?, decided_at = ?, decision = ? WHERE id = ?",
            (status, self._now(), status, proposal_id),
        )
        applied = None
        if accept and row["type"] == "trait_change":
            data = json.loads(row["content"])
            applied = self.personality.evolve_trait(data["trait"], data["delta"])
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) "
            "VALUES('user','proposal_decision',?,?)",
            (f"{proposal_id} -> {status}", self._now()),
        )
        return {"proposal": proposal_id, "status": status, "applied_trait_value": applied}
