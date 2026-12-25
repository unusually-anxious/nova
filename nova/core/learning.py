"""Adaptive learning from explicit and implicit feedback.

- Explicit feedback lands at 0.9 confidence and stamps source='explicit'
  (so decay can never drain it); implicit starts at 0.2 with reinforcement
  (+0.1). Decay is OPT-IN maintenance (audit A6): ``apply_decay()`` with
  no arguments — what the hourly loop calls — changes nothing. An
  explicitly enabled decay step is at most -0.05, applies to implicit
  preferences only, runs at most once per ``min_interval_days`` (default
  7) unless forced, and logs every deletion. Explicit preferences are
  never decayed or deleted by maintenance, and implicit negative
  feedback cannot delete an explicit preference.
- Implicit feedback can reinforce an established value but can never
  overwrite an explicit or gate-clearing value with a different one.
- Preferences enter prompts only above the 0.6 gate, as key -> value.
- Negative feedback deletes the preference.
- Trait proposals are bounded (±0.1) and go to the approval queue — the
  learning engine never applies trait changes directly and has no access to
  permissions, autonomy or identity APIs (structural guard). Deciding a
  proposal requires explicit ``actor="user"`` (audit B1: the approval
  boundary must not be bypassable by an agent-origin call) and is a CAS
  transition inside a transaction, so concurrent decisions apply the
  trait delta at most once.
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
        *, actor: str = "user",
    ) -> dict:
        """Record preference feedback.

        ``kind="explicit"`` asserts a user statement, so an agent actor
        may only record implicit feedback. Implicit negative feedback
        never deletes an explicit preference. Deletions are logged.
        (Wiring: dashboard passes actor="user" after auth; agent paths
        must pass actor="agent".)
        """
        if actor not in ("user", "agent", "system"):
            raise ValueError(f"unknown actor {actor!r}")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("preference key must not be empty")
        key = key.strip().lower()
        if len(key) > MAX_KEY_LENGTH:
            raise ValueError(f"preference key exceeds {MAX_KEY_LENGTH} characters")
        if kind not in ("explicit", "implicit"):
            raise ValueError("kind must be 'explicit' or 'implicit'")
        if kind == "explicit" and actor == "agent":
            raise ValueError(
                "agent actor cannot record explicit (user-stated) feedback")
        if not positive:
            with self.db.tx() as conn:
                row = conn.execute(
                    "SELECT * FROM preferences WHERE key = ?", (key,)
                ).fetchone()
                if row is None:
                    return {"key": key, "deleted": False}
                existing = dict(row)
                if kind == "implicit" and existing["source"] == "explicit":
                    result = dict(existing)
                    result["ignored"] = True
                    result["note"] = (
                        "implicit negative feedback does not delete an "
                        "explicit preference")
                    return result
                conn.execute("DELETE FROM preferences WHERE key = ?", (key,))
                conn.execute(
                    "INSERT INTO decision_log(actor, action, detail,"
                    " created_at) VALUES(?,?,?,?)",
                    (actor, "preference_deleted",
                     f"preference {key!r} deleted by {kind} negative feedback",
                     self._now()))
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

    def apply_decay(self, *, enabled: bool = False, force: bool = False,
                    decay: float = IMPLICIT_DECAY,
                    min_interval_days: float = 7.0) -> dict:
        """Opt-in maintenance decay of implicit preferences (audit A6).

        Default (``enabled=False``) is a no-op that preserves all user
        data — this is what an hourly maintenance loop gets. When a user
        or config explicitly enables decay: one step of at most
        ``IMPLICIT_DECAY`` (0.05) is applied to implicit preferences
        only, at most once per ``min_interval_days`` unless ``force``,
        explicit preferences are never touched, and every deletion (and
        the run itself) is logged to ``decision_log``. At the default
        weekly cadence a gated implicit preference (0.6) takes ~12 weeks
        to drain, not ~12 hours.
        """
        summary = {"enabled": bool(enabled), "decayed": 0, "deleted": [],
                   "skipped": None}
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) \
                or not math.isfinite(float(decay)) \
                or not 0.0 < float(decay) <= IMPLICIT_DECAY:
            raise ValueError(
                f"decay must be a number in (0, {IMPLICIT_DECAY}]")
        if not enabled:
            summary["skipped"] = "decay is opt-in and not enabled"
            return summary
        now = _dt.datetime.now(_dt.timezone.utc)
        if not force:
            last = self.db.get_setting("learning_last_decay_at")
            if last:
                try:
                    last_dt = _dt.datetime.fromisoformat(last)
                except ValueError:
                    last_dt = None
                if last_dt is not None:
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=_dt.timezone.utc)
                    age_days = (now - last_dt).total_seconds() / 86400.0
                    if age_days < float(min_interval_days):
                        summary["skipped"] = (
                            f"last decay {age_days:.2f}d ago; minimum "
                            f"interval is {min_interval_days}d")
                        return summary
        with self.db.tx() as conn:
            rows = conn.execute(
                "SELECT key, confidence FROM preferences"
                " WHERE source = 'implicit'").fetchall()
            for row in rows:
                new_confidence = round(
                    max(0.0, float(row["confidence"]) - float(decay)), 10)
                if new_confidence <= 0.0:
                    conn.execute(
                        "DELETE FROM preferences WHERE key = ?"
                        " AND source = 'implicit'", (row["key"],))
                    summary["deleted"].append(row["key"])
                    conn.execute(
                        "INSERT INTO decision_log(actor, action, detail,"
                        " created_at) VALUES('maintenance',"
                        " 'preference_decay_deleted',?,?)",
                        (f"implicit preference {row['key']!r} decayed to "
                         "zero and was deleted", self._now()))
                else:
                    conn.execute(
                        "UPDATE preferences SET confidence = ?"
                        " WHERE key = ? AND source = 'implicit'",
                        (new_confidence, row["key"]))
                    summary["decayed"] += 1
            conn.execute(
                "INSERT INTO decision_log(actor, action, detail, created_at)"
                " VALUES('maintenance','preference_decay_run',?,?)",
                (f"decay step {float(decay)}: {summary['decayed']} decayed,"
                 f" {len(summary['deleted'])} deleted", self._now()))
            conn.execute(
                "INSERT INTO settings(key, value) VALUES"
                "('learning_last_decay_at', ?) ON CONFLICT(key) DO UPDATE"
                " SET value = excluded.value", (now.isoformat(),))
        return summary

    def run_maintenance(self, *, enabled: bool = False) -> dict:
        """Maintenance entry point; safe (no-op) unless explicitly enabled."""
        return self.apply_decay(enabled=enabled)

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

    def decide_proposal(self, proposal_id: str, accept: bool, *,
                        actor: str | None = None) -> dict:
        """Decide a pending proposal exactly once (CAS + audit in one tx).

        Requires explicit ``actor="user"``: this is the approval boundary
        for trait evolution (``evolve_trait``), so an agent-origin or
        unattributed call must not apply trait changes.
        """
        if actor != "user":
            raise ValueError(
                "decide_proposal requires explicit user approval "
                f"(actor='user'); refusing actor={actor!r}")
        if not isinstance(accept, bool):
            raise ValueError("accept must be a boolean")
        if not isinstance(proposal_id, str) or not proposal_id:
            raise ValueError("proposal_id must be a non-empty string")
        status = "accepted" if accept else "declined"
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
                result = {
                    "proposal": proposal_id,
                    "status": status,
                    "applied_trait_value": applied,
                }
        except BaseException:
            # The transaction rolled back, so the DB holds the truth.
            # Reload from it instead of restoring a pre-decide snapshot:
            # a snapshot restore would revert trait changes another
            # instance persisted while this decide was in flight, and
            # would leave in-memory traits ahead of the DB if
            # evolve_trait had already mutated them before the failure.
            try:
                self.personality.reload_traits()
            except Exception:  # noqa: BLE001 - never mask the real error
                logger.exception("trait reload after failed decide failed")
            raise
        # Committed: sync in-memory traits with the DB (the decide may
        # have been based on, or raced with, another instance's writes).
        self.personality.reload_traits()
        return result
