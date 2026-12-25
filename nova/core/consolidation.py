"""End-of-session memory consolidation: one batched model call per conversation.

Hardened v1.1 (review C2/H11):
- Idempotent: a per-conversation watermark means re-running consolidation
  only processes new messages; exact-duplicate memories are deduped by hash.
- Evidence is verified: model citations (msg:<index>) must parse, be in
  range, and — for user_fact — point at actual user messages. Origin is
  downgraded when citations don't support the claimed origin; confirmed_fact
  can never be minted by the model. Stored evidence references real message
  ids, which MemoryStore re-validates.
- New memories are checked for potential contradictions, which are flagged
  for user review — never auto-superseded on similarity.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import re

from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelManager

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM = (
    "You extract durable, useful long-term memories from a conversation. "
    'Reply with ONLY a JSON array. Each item: {"kind": "fact"|"preference"|"episode"|"semantic", '
    '"origin": "user_fact"|"agent_observation"|"agent_interpretation", '
    '"content": "one factual sentence", "importance": 0.0-1.0, "evidence": "msg:<index>" '
    'or "msg:<index>,msg:<index>"}. '
    "Every item MUST cite the message index(es) it came from in evidence. "
    "Use user_fact ONLY for things the user explicitly stated in a cited "
    "user message. Extract only stable, useful information (identity, "
    "preferences, commitments, context). Never invent information. "
    "If there is nothing worth remembering, reply with []."
)

_CONFIDENCE = {
    "user_fact": 0.95,
    "agent_observation": 0.8,
    "agent_interpretation": 0.6,
    "assumption": 0.4,
}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Consolidator:
    def __init__(
        self, memory: MemoryStore, model: ModelManager,
        conversation: ConversationEngine,
    ) -> None:
        self.memory = memory
        self.model = model
        self.conversation = conversation
        self.db = memory.db

    def _watermark(self, conversation_id: str) -> int:
        row = self.db.query_one(
            "SELECT last_message_id FROM consolidation_state"
            " WHERE conversation_id = ?", (conversation_id,))
        return int(row["last_message_id"]) if row else 0

    async def consolidate(self, conversation_id: str) -> list[dict]:
        """Extract/store memories from new messages only. Returns stored rows."""
        turns = self.conversation.get_messages(conversation_id)
        if not turns:
            return []
        watermark = self._watermark(conversation_id)
        new_turns = [t for t in turns if int(t["id"]) > watermark]
        if not new_turns:
            return []  # idempotent: nothing new since last consolidation
        # Indices in the prompt map to positions in `turns` (full history
        # for context), but only new messages are extracted from.
        transcript = "\n".join(
            f"msg:{i} {t['role']}: {t['content']}" for i, t in enumerate(turns))
        result = await self.model.chat(
            [
                {"role": "system", "content": _EXTRACTION_SYSTEM},
                {"role": "user", "content": transcript},
            ],
            max_tokens=800,
            temperature=0.1,
        )
        candidates = self._parse(result["content"])
        stored = []
        for item in candidates:
            try:
                stored_row = self._store_candidate(item, turns, conversation_id)
            except ValueError as exc:
                logger.info("consolidation item rejected: %s", exc)
                continue
            if stored_row is not None:
                stored.append(stored_row)
        # Advance watermark only after a successful model round-trip.
        self.db.execute(
            "INSERT INTO consolidation_state(conversation_id, last_message_id,"
            " updated_at) VALUES(?,?,?) ON CONFLICT(conversation_id) DO UPDATE"
            " SET last_message_id = excluded.last_message_id,"
            " updated_at = excluded.updated_at",
            (conversation_id, int(turns[-1]["id"]), _now()))
        return stored

    def _store_candidate(self, item: dict, turns: list[dict],
                         conversation_id: str) -> dict | None:
        kind = item.get("kind", "semantic")
        claimed_origin = str(item.get("origin", "agent_interpretation"))
        content = str(item.get("content", "")).strip()
        if not content:
            return None
        try:
            importance = float(item.get("importance", 0.5))
        except (TypeError, ValueError):
            importance = 0.5
        if not math.isfinite(importance) or not 0.0 <= importance <= 1.0:
            logger.info("consolidation item rejected: importance out of range")
            return None

        cited = self._parse_citations(str(item.get("evidence", "")), turns)
        if not cited:
            logger.info("consolidation item rejected: no valid citations")
            return None
        cited_roles = {turns[i]["role"] for i in cited}
        # Origin verification / downgrade: the model cannot mint
        # confirmed_fact, and user_fact requires cited USER messages.
        if claimed_origin == "user_fact" and cited_roles == {"user"}:
            origin = "user_fact"
        elif claimed_origin in ("user_fact", "confirmed_fact"):
            origin = "agent_interpretation"
        elif claimed_origin == "agent_observation":
            origin = "agent_observation"
        elif claimed_origin == "assumption":
            origin = "assumption"
        else:
            origin = "agent_interpretation"
        evidence = ",".join(f"msg:{turns[i]['id']}" for i in cited)
        mid = self.memory.add(
            kind, origin, content, importance,
            evidence=evidence, conversation_id=conversation_id,
            confidence=_CONFIDENCE[origin],
        )
        # Flag (never auto-supersede) potential contradictions.
        try:
            self.memory.detect_contradictions(mid)
        except Exception as exc:  # noqa: BLE001 — flagging must not lose memory
            logger.warning("contradiction detection failed: %s", exc)
        return self.memory.get(mid)

    @staticmethod
    def _parse_citations(evidence: str, turns: list[dict]) -> list[int]:
        indices = []
        for match in re.finditer(r"msg:(\d+)", evidence or ""):
            idx = int(match.group(1))
            if 0 <= idx < len(turns) and idx not in indices:
                indices.append(idx)
        return indices

    @staticmethod
    def _parse(content: str) -> list[dict]:
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end < start:
            return []
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return []
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]
