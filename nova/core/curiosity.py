"""Curiosity and initiative: interest model with bounded daily question budgets.

One batched model call per generated question, semantic dedupe against recent
proposals, a 24h cooldown after a decline, and per-autonomy-level daily
budgets (L1: 1/day, L2: 2/day, L3+: 3/day, L0: none). Interruptions stay rare.

Fresh installs bootstrap topics from active goals and stored memories so
curiosity is not dead until someone hand-seeds interests; `add_topic` lets
the user (via the dashboard) seed one explicitly. Interest decay is
time-based and watermarked in settings, so calling maintenance repeatedly
in one day cannot drain scores. Budget and dedupe are re-checked inside
the insert transaction, closing the check -> await model -> insert race.
Model failures (including budget exhaustion) skip the cycle quietly.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import re
import uuid
from collections import Counter

from nova.config import AgentConfig
from nova.core import embeddings
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelError, ModelManager
from nova.db import Database

logger = logging.getLogger(__name__)

DAILY_BUDGETS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}
DEDUPE_THRESHOLD = 0.8
DECLINE_COOLDOWN_HOURS = 24
MAX_TOPIC_LENGTH = 200
_DECAY_PER_DAY = 0.01
_DECAY_AFTER_DAYS = 7
_DECAY_WATERMARK_KEY = "curiosity_last_decay"

_QUESTION_SYSTEM = (
    "You generate ONE short, useful research question for the user about the given "
    "topic, grounded in their stored interests or memories. "
    'Reply with ONLY JSON: {"question": "...", "why": "one sentence"}. '
    "Do not repeat a question they already declined. Be concrete, not generic."
)

_STOPWORDS = frozenset({
    "about", "after", "again", "also", "because", "been", "before",
    "being", "between", "could", "does", "doing", "done", "each", "from",
    "have", "having", "into", "just", "like", "more", "most", "much",
    "never", "only", "other", "over", "really", "said", "same", "should",
    "some", "such", "than", "that", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "under", "very", "want",
    "wants", "were", "what", "when", "where", "which", "while", "will",
    "with", "would", "your", "user", "users", "likes", "enjoys", "prefers",
    "thing", "things", "today", "tomorrow", "yesterday",
})

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _coerce_moment(moment: _dt.datetime | None) -> _dt.datetime:
    if moment is None:
        return _dt.datetime.now(_dt.timezone.utc)
    if moment.tzinfo is None or moment.utcoffset() is None:
        return moment.replace(tzinfo=_dt.timezone.utc)
    return moment.astimezone(_dt.timezone.utc)


def _parse_stored(ts: object) -> _dt.datetime | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        parsed = _dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed.astimezone(_dt.timezone.utc)


def _clean_topic(topic: object) -> str:
    if not isinstance(topic, str):
        raise ValueError("topic must be a string")
    cleaned = " ".join(topic.strip().lower().split())
    if not cleaned:
        raise ValueError("topic must not be empty")
    if len(cleaned) > MAX_TOPIC_LENGTH:
        raise ValueError(f"topic exceeds {MAX_TOPIC_LENGTH} characters")
    return cleaned


def _finite_amount(amount: object, what: str = "amount") -> float:
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError(f"{what} must be a number")
    number = float(amount)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite")
    return number


class CuriosityEngine:
    def __init__(
        self, db: Database, config: AgentConfig, memory: MemoryStore,
        model: ModelManager | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.memory = memory
        self.model = model

    # -- interest model ----------------------------------------------------------

    def reinforce(self, topic: str, amount: float = 0.1) -> dict:
        """Adjust an interest score (clamped to [0, 1]); creates it if new."""
        topic = _clean_topic(topic)
        amount = max(-1.0, min(1.0, _finite_amount(amount)))
        now = _now()
        initial = min(1.0, max(0.0, 0.5 + amount))
        self.db.execute(
            "INSERT INTO interests(topic, score, muted, last_reinforced) "
            "VALUES(?,?,0,?) "
            "ON CONFLICT(topic) DO UPDATE SET "
            "score = MIN(1.0, MAX(0.0, interests.score + ?)), "
            "muted = CASE WHEN ? > 0 THEN 0 ELSE interests.muted END, "
            "last_reinforced = CASE WHEN ? > 0 THEN excluded.last_reinforced "
            "ELSE interests.last_reinforced END",
            (topic, initial, now, amount, amount, amount),
        )
        return self.db.query_one(
            "SELECT * FROM interests WHERE topic = ?", (topic,)
        )

    def add_topic(self, topic: str, score: float = 0.5) -> dict:
        """Explicitly seed/unmute a topic (dashboard route). Returns the row."""
        topic = _clean_topic(topic)
        score = min(1.0, max(0.0, _finite_amount(score, "score")))
        self.db.execute(
            "INSERT INTO interests(topic, score, muted, last_reinforced) "
            "VALUES(?,?,0,?) "
            "ON CONFLICT(topic) DO UPDATE SET muted = 0, "
            "score = MAX(interests.score, excluded.score), "
            "last_reinforced = excluded.last_reinforced",
            (topic, score, _now()),
        )
        return self.db.query_one(
            "SELECT * FROM interests WHERE topic = ?", (topic,)
        )

    def mute(self, topic: str) -> dict:
        topic = _clean_topic(topic)
        self.db.execute(
            "INSERT INTO interests(topic, score, muted, last_reinforced) VALUES(?,0,1,?) "
            "ON CONFLICT(topic) DO UPDATE SET muted = 1",
            (topic, _now()),
        )
        return self.db.query_one(
            "SELECT * FROM interests WHERE topic = ?", (topic,)
        )

    def topics(self, include_muted: bool = False) -> list[dict]:
        if include_muted:
            return self.db.query(
                "SELECT * FROM interests ORDER BY score DESC, topic ASC"
            )
        return self.db.query(
            "SELECT * FROM interests WHERE muted = 0 ORDER BY score DESC, topic ASC"
        )

    # -- bootstrap + decay (periodic maintenance) --------------------------------

    def bootstrap_topics(self) -> list[str]:
        """Seed interests from goals/memories when none exist yet.

        Only runs on a truly empty interests table, so muted or declined
        topics are never resurrected. Returns the topics created.
        """
        existing = self.db.query_one("SELECT COUNT(*) AS n FROM interests")
        if existing and int(existing["n"]) > 0:
            return []
        seeded: dict[str, float] = {}
        for goal in self.db.query(
            "SELECT title FROM goals WHERE status IN ('active','planned') "
            "ORDER BY priority DESC, created_at ASC, rowid ASC LIMIT 5"
        ):
            try:
                title = _clean_topic(str(goal["title"]))[:MAX_TOPIC_LENGTH]
            except ValueError:
                continue
            seeded.setdefault(title, 0.6)
        memories = self.db.query(
            "SELECT content, importance FROM memories "
            "WHERE status = 'active' AND origin != 'assumption' "
            "ORDER BY importance DESC, id DESC LIMIT 200"
        )
        counts: Counter[str] = Counter()
        best_importance: dict[str, float] = {}
        for row in memories:
            words = {
                w for w in _WORD_RE.findall(str(row["content"]).lower())
                if len(w) >= 4 and w not in _STOPWORDS
            }
            for word in words:
                counts[word] += 1
                importance = row["importance"]
                if isinstance(importance, (int, float)) and not isinstance(
                    importance, bool
                ):
                    best_importance[word] = max(
                        best_importance.get(word, 0.0), float(importance)
                    )
        ranked = sorted(
            counts,
            key=lambda w: (-counts[w], -best_importance.get(w, 0.0), w),
        )
        # Prefer repeated words; on a sparse store fall back to the most
        # important words available so a fresh install can still generate.
        word_candidates = [w for w in ranked if counts[w] >= 2] or ranked[:5]
        for word in word_candidates:
            if len(seeded) >= 10:
                break
            seeded.setdefault(word, 0.45 + min(0.15, 0.03 * counts[word]))
        now = _now()
        created: list[str] = []
        with self.db.tx() as conn:
            # Re-check inside the tx: a concurrent seed wins.
            row = conn.execute("SELECT COUNT(*) AS n FROM interests").fetchone()
            if row is not None and int(row["n"]) > 0:
                return []
            for topic, score in seeded.items():
                conn.execute(
                    "INSERT INTO interests(topic, score, muted, last_reinforced) "
                    "VALUES(?,?,0,?) ON CONFLICT(topic) DO NOTHING",
                    (topic, min(1.0, max(0.0, score)), now),
                )
                created.append(topic)
        return created

    def _decay_interests(self, moment: _dt.datetime | None = None) -> int:
        """Time-based decay, applied at most once per day (watermarked).

        Topics not reinforced for over a week lose 0.01 per elapsed day
        since the last decay run. Returns the number of decay days applied.
        """
        now = _coerce_moment(moment)
        today = now.date()
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = ?",
                (_DECAY_WATERMARK_KEY,),
            ).fetchone()
            last: _dt.date | None = None
            if row is not None:
                try:
                    last = _dt.date.fromisoformat(str(row["value"])[:10])
                except ValueError:
                    last = None
            if last is not None and last >= today:
                return 0
            days = 1 if last is None else min(90, (today - last).days)
            if days <= 0:
                return 0
            cutoff = (now - _dt.timedelta(days=_DECAY_AFTER_DAYS)).isoformat(
                timespec="seconds"
            )
            conn.execute(
                "UPDATE interests SET score = "
                "MAX(0.0, ROUND(score - ?, 10)) "
                "WHERE last_reinforced < ?",
                (_DECAY_PER_DAY * days, cutoff),
            )
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_DECAY_WATERMARK_KEY, today.isoformat()),
            )
            return days

    def maintain(self, moment: _dt.datetime | None = None) -> dict:
        """Periodic maintenance for background loops: decay + bootstrap."""
        decayed_days = self._decay_interests(moment)
        bootstrapped = self.bootstrap_topics()
        return {"decay_days_applied": decayed_days, "bootstrapped_topics": bootstrapped}

    # Backwards/forwards-compatible alias for background-loop wiring.
    maintenance = maintain

    # -- question generation ------------------------------------------------------

    def _questions_today(self, moment: _dt.datetime | None = None) -> int:
        day = _coerce_moment(moment).date().isoformat()
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM proposals WHERE type = 'curiosity' "
            "AND substr(created_at, 1, 10) = ?",
            (day,),
        )
        return int(row["n"]) if row else 0

    @staticmethod
    def _proposal_question(content: object) -> str:
        try:
            data = json.loads(content)  # type: ignore[arg-type]
        except (json.JSONDecodeError, TypeError):
            return ""
        if not isinstance(data, dict):
            return ""
        question = data.get("question", "")
        return question if isinstance(question, str) else ""

    def _declined_questions(self, limit: int = 30) -> list[str]:
        rows = self.db.query(
            "SELECT content FROM proposals WHERE type = 'curiosity' "
            "AND status = 'declined' ORDER BY decided_at DESC, rowid DESC LIMIT ?",
            (limit,),
        )
        return [
            q for q in (self._proposal_question(r["content"]) for r in rows) if q
        ]

    def _is_duplicate(self, question: str) -> bool:
        vec = embeddings.embed(question)
        for row in self.db.query(
            "SELECT content FROM proposals WHERE type = 'curiosity' "
            "ORDER BY created_at DESC, rowid DESC LIMIT 30"
        ):
            prior = self._proposal_question(row["content"])
            if prior and embeddings.cosine(vec, embeddings.embed(prior)) > DEDUPE_THRESHOLD:
                return True
        return False

    async def generate_question(self, moment: _dt.datetime | None = None) -> dict | None:
        now = _coerce_moment(moment)
        budget = DAILY_BUDGETS.get(self.config.autonomy_level, 0)
        if budget <= 0 or self.model is None:
            return None
        if self._questions_today(now) >= budget:
            return None
        self._decay_interests(now)
        topic_rows = self.topics()
        if not topic_rows:
            self.bootstrap_topics()
            topic_rows = self.topics()
        # declined_until is an absolute instant: still cooling down iff it
        # lies in the future (24h after the decline, not 48h).
        topic_rows = [
            t for t in topic_rows
            if (_parse_stored(t["declined_until"]) or now) <= now
        ]
        if not topic_rows:
            return None
        topic = topic_rows[0]["topic"]
        context = self.memory.search(topic, limit=3)
        context_text = "\n".join(f"- {m['content']}" for m in context) or "(none)"
        declined = "\n".join(f"- {q}" for q in self._declined_questions()) or "(none)"
        try:
            result = await self.model.chat(
                [
                    {"role": "system", "content": _QUESTION_SYSTEM},
                    {"role": "user",
                     "content": f"Topic: {topic}\nStored context:\n{context_text}\n"
                                f"Already declined (avoid these):\n{declined}"},
                ],
                model=getattr(self.config, 'structured_model', None),
                max_tokens=800,
                temperature=0.7,
            )
            raw = str(result["content"]).strip()
            if raw.startswith("```"):
                raw = raw.strip("`").strip()
                if raw.lower().startswith("json"):
                    raw = raw[4:].strip()
            data = json.loads(raw)
            if not isinstance(data, dict):
                return None
            question = str(data["question"]).strip()[:500]
            why = str(data.get("why", "")).strip()[:1000]
        except ModelError as exc:
            # Budget exhausted / provider failure: skip this cycle quietly.
            logger.info("curiosity generation skipped: %s", exc)
            return None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError,
                AttributeError):
            # Never offer a fabricated or malformed question; just skip.
            return None
        if not question:
            return None
        pid = f"curiosity:{uuid.uuid4().hex}"
        # Re-check budget + dedupe inside the insert transaction: another
        # caller may have spent the budget while the model was thinking.
        with self.db.tx() as conn:
            day = now.date().isoformat()
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM proposals WHERE type = 'curiosity' "
                "AND substr(created_at, 1, 10) = ?",
                (day,),
            ).fetchone()
            if row is not None and int(row["n"]) >= budget:
                return None
            if self._is_duplicate(question):
                return None
            conn.execute(
                "INSERT INTO proposals(id, type, content, status, created_at) "
                "VALUES(?, 'curiosity', ?, 'pending', ?)",
                (pid, json.dumps({"question": question, "why": why, "topic": topic}),
                 now.isoformat(timespec="seconds")),
            )
        return {"id": pid, "question": question, "why": why, "topic": topic}

    # -- user reaction ---------------------------------------------------------------

    def react(
        self, proposal_id: str, interested: bool,
        moment: _dt.datetime | None = None,
    ) -> dict:
        """Decide a pending curiosity proposal exactly once, atomically."""
        if not isinstance(proposal_id, str) or not proposal_id:
            raise ValueError("proposal_id must be a non-empty string")
        now = _coerce_moment(moment)
        now_iso = now.isoformat(timespec="seconds")
        status = "accepted" if interested else "declined"
        with self.db.tx() as conn:
            row = conn.execute(
                "SELECT * FROM proposals WHERE id = ? AND type = 'curiosity'",
                (proposal_id,),
            ).fetchone()
            if row is None or row["status"] != "pending":
                raise ValueError(f"no pending curiosity proposal {proposal_id!r}")
            try:
                data = json.loads(row["content"])
                topic = _clean_topic(data.get("topic", "")) if isinstance(data, dict) else ""
            except (json.JSONDecodeError, TypeError, ValueError):
                topic = ""
            cursor = conn.execute(
                "UPDATE proposals SET status = ?, decided_at = ?, decision = ? "
                "WHERE id = ? AND type = 'curiosity' AND status = 'pending'",
                (status, now_iso, status, proposal_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"no pending curiosity proposal {proposal_id!r}")
            if topic:
                if interested:
                    conn.execute(
                        "INSERT INTO interests(topic, score, muted, last_reinforced) "
                        "VALUES(?,0.65,0,?) "
                        "ON CONFLICT(topic) DO UPDATE SET "
                        "score = MIN(1.0, MAX(0.0, interests.score + 0.15)), "
                        "muted = 0, last_reinforced = excluded.last_reinforced",
                        (topic, now_iso),
                    )
                else:
                    declined_until = (
                        now + _dt.timedelta(hours=DECLINE_COOLDOWN_HOURS)
                    ).isoformat(timespec="seconds")
                    conn.execute(
                        "INSERT INTO interests(topic, score, muted, decline_count, "
                        "declined_until, last_reinforced) VALUES(?,0.45,0,1,?,?) "
                        "ON CONFLICT(topic) DO UPDATE SET "
                        "decline_count = COALESCE(interests.decline_count, 0) + 1, "
                        "score = MAX(0.0, interests.score - 0.05), "
                        "declined_until = excluded.declined_until",
                        (topic, declined_until, now_iso),
                    )
            return {"id": proposal_id, "status": status, "topic": topic}

    def pending_questions(self) -> list[dict]:
        rows = self.db.query(
            "SELECT * FROM proposals WHERE type = 'curiosity' AND status = 'pending' "
            "ORDER BY created_at DESC, rowid DESC"
        )
        out: list[dict] = []
        for row in rows:
            try:
                data = json.loads(row["content"])
            except (json.JSONDecodeError, TypeError):
                logger.warning("skipping corrupt curiosity proposal %s", row["id"])
                continue
            if not isinstance(data, dict):
                continue
            out.append({"id": row["id"], "created_at": row["created_at"], **data})
        return out
