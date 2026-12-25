"""Curiosity and initiative: interest model with bounded daily question budgets.

One batched model call per generated question, semantic dedupe against recent
proposals, a 24h cooldown after a decline, and per-autonomy-level daily
budgets (L1: 1/day, L2: 2/day, L3+: 3/day, L0: none). Interruptions stay rare.
"""

from __future__ import annotations

import datetime as _dt
import json
import uuid

from nova.config import AgentConfig
from nova.core import embeddings
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelManager
from nova.db import Database

DAILY_BUDGETS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}
DEDUPE_THRESHOLD = 0.8
DECLINE_COOLDOWN_HOURS = 24

_QUESTION_SYSTEM = (
    "You generate ONE short, useful research question for the user about the given "
    "topic, grounded in their stored interests or memories. "
    'Reply with ONLY JSON: {"question": "...", "why": "one sentence"}. '
    "Do not repeat a question they already declined. Be concrete, not generic."
)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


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

    def reinforce(self, topic: str, amount: float = 0.1) -> None:
        topic = topic.strip().lower()
        if not topic:
            raise ValueError("topic must not be empty")
        existing = self.db.query_one("SELECT * FROM interests WHERE topic = ?", (topic,))
        now = _now()
        if existing:
            score = min(1.0, float(existing["score"]) + amount)
            self.db.execute(
                "UPDATE interests SET score = ?, muted = 0, last_reinforced = ? "
                "WHERE topic = ?",
                (score, now, topic),
            )
        else:
            self.db.execute(
                "INSERT INTO interests(topic, score, muted, last_reinforced) "
                "VALUES(?,?,0,?)",
                (topic, min(1.0, 0.5 + amount), now),
            )

    def mute(self, topic: str) -> None:
        topic = topic.strip().lower()
        self.db.execute(
            "INSERT INTO interests(topic, score, muted, last_reinforced) VALUES(?,0,1,?) "
            "ON CONFLICT(topic) DO UPDATE SET muted = 1, last_reinforced = excluded.last_reinforced",
            (topic, _now()),
        )

    def topics(self, include_muted: bool = False) -> list[dict]:
        if include_muted:
            return self.db.query("SELECT * FROM interests ORDER BY score DESC")
        return self.db.query(
            "SELECT * FROM interests WHERE muted = 0 ORDER BY score DESC"
        )

    def _decay_interests(self) -> None:
        self.db.execute(
            "UPDATE interests SET score = MAX(0.0, score - 0.01) "
            "WHERE last_reinforced < datetime('now', '-7 days')"
        )

    # -- question generation ------------------------------------------------------

    def _questions_today(self) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM proposals WHERE type = 'curiosity' "
            "AND created_at >= ?",
            (_now()[:10],),
        )
        return int(row["n"]) if row else 0

    def _declined_questions(self, limit: int = 30) -> list[str]:
        rows = self.db.query(
            "SELECT content FROM proposals WHERE type = 'curiosity' "
            "AND status = 'declined' ORDER BY decided_at DESC LIMIT ?",
            (limit,),
        )
        out = []
        for row in rows:
            try:
                out.append(json.loads(row["content"]).get("question", ""))
            except (json.JSONDecodeError, AttributeError):
                continue
        return [q for q in out if q]

    def _is_duplicate(self, question: str) -> bool:
        vec = embeddings.embed(question)
        for row in self.db.query(
            "SELECT content FROM proposals WHERE type = 'curiosity' "
            "ORDER BY created_at DESC LIMIT 30"
        ):
            try:
                prior = json.loads(row["content"]).get("question", "")
            except (json.JSONDecodeError, AttributeError):
                continue
            if prior and embeddings.cosine(vec, embeddings.embed(prior)) > DEDUPE_THRESHOLD:
                return True
        return False

    async def generate_question(self, moment: _dt.datetime | None = None) -> dict | None:
        budget = DAILY_BUDGETS.get(self.config.autonomy_level, 0)
        if budget <= 0 or self._questions_today() >= budget:
            return None
        if self.model is None:
            return None
        self._decay_interests()
        topic_rows = self.topics()
        cooldown_cutoff = (_dt.datetime.now(_dt.timezone.utc) -
                           _dt.timedelta(hours=DECLINE_COOLDOWN_HOURS))\
            .isoformat(timespec="seconds")
        topic_rows = [
            t for t in topic_rows
            if not t["declined_until"] or t["declined_until"] < cooldown_cutoff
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
                max_tokens=400,
                temperature=0.7,
            )
            data = json.loads(result["content"].strip().strip("`").removeprefix("json"))
            question = str(data["question"]).strip()
            why = str(data.get("why", "")).strip()
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            # Never offer a fabricated or malformed question; just skip this cycle.
            return None
        if not question or self._is_duplicate(question):
            return None
        pid = f"curiosity:{uuid.uuid4().hex}"
        self.db.execute(
            "INSERT INTO proposals(id, type, content, status, created_at) "
            "VALUES(?, 'curiosity', ?, 'pending', ?)",
            (pid, json.dumps({"question": question, "why": why, "topic": topic}), _now()),
        )
        return {"id": pid, "question": question, "why": why, "topic": topic}

    # -- user reaction ---------------------------------------------------------------

    def react(self, proposal_id: str, interested: bool) -> dict:
        row = self.db.query_one(
            "SELECT * FROM proposals WHERE id = ? AND type = 'curiosity' "
            "AND status = 'pending'",
            (proposal_id,),
        )
        if not row:
            raise ValueError(f"no pending curiosity proposal {proposal_id!r}")
        status = "accepted" if interested else "declined"
        self.db.execute(
            "UPDATE proposals SET status = ?, decided_at = ?, decision = ? WHERE id = ?",
            (status, _now(), status, proposal_id),
        )
        data = json.loads(row["content"])
        topic = data.get("topic", "")
        if interested:
            self.reinforce(topic, 0.15)
            return {"id": proposal_id, "status": "accepted", "topic": topic}
        self.db.execute(
            "UPDATE interests SET decline_count = COALESCE(decline_count, 0) + 1, "
            "score = MAX(0.0, score - 0.05), declined_until = ? WHERE topic = ?",
            ((_dt.datetime.now(_dt.timezone.utc) +
              _dt.timedelta(hours=DECLINE_COOLDOWN_HOURS)).isoformat(timespec="seconds"),
             topic),
        )
        return {"id": proposal_id, "status": "declined", "topic": topic}

    def pending_questions(self) -> list[dict]:
        rows = self.db.query(
            "SELECT * FROM proposals WHERE type = 'curiosity' AND status = 'pending' "
            "ORDER BY created_at DESC"
        )
        return [
            {"id": r["id"], "created_at": r["created_at"],
             **json.loads(r["content"])}
            for r in rows
        ]
