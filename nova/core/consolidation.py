"""End-of-session memory consolidation: one batched model call per conversation.

The API-efficiency lever: instead of per-message extraction, the whole
conversation is sent once and the model returns candidate memories as JSON.
Unparseable output is rejected; unevidenced inferences are rejected by the
memory store's evidence guard. Nothing is stored without evidence or an
explicit user statement.
"""

from __future__ import annotations

import json
import logging

from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelManager

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM = (
    "You extract durable, useful long-term memories from a conversation. "
    'Reply with ONLY a JSON array. Each item: {"kind": "fact"|"preference"|"episode"|"semantic", '
    '"origin": "user_fact"|"confirmed_fact"|"agent_observation"|"agent_interpretation", '
    '"content": "one factual sentence", "importance": 0.0-1.0, "evidence": "msg:<index>" '
    'or "msg:<index>,msg:<index>"}. '
    "Rules: only user_statements (origin user_fact) or direct observations may omit nothing — "
    "every item MUST cite the message index(es) it came from in evidence. "
    "Extract only stable, useful information (identity, preferences, commitments, context). "
    "Never invent information. If there is nothing worth remembering, reply with []."
)


class Consolidator:
    def __init__(
        self, memory: MemoryStore, model: ModelManager, conversation: ConversationEngine,
    ) -> None:
        self.memory = memory
        self.model = model
        self.conversation = conversation

    async def consolidate(self, conversation_id: str) -> list[dict]:
        """Extract and store memories from one conversation. Returns stored rows."""
        turns = self.conversation.get_messages(conversation_id)
        if not turns:
            return []
        transcript = "\n".join(
            f"msg:{i} {t['role']}: {t['content']}" for i, t in enumerate(turns)
        )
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
                kind = item.get("kind", "semantic")
                origin = item.get("origin", "agent_interpretation")
                content = str(item.get("content", "")).strip()
                importance = float(item.get("importance", 0.5))
                evidence = str(item.get("evidence", "")).strip()
                if not content:
                    continue
                mid = self.memory.add(
                    kind, origin, content, importance,
                    evidence=evidence, conversation_id=conversation_id,
                    confidence=1.0 if origin in ("user_fact", "confirmed_fact") else 0.7,
                )
                stored.append(self.memory.get(mid))
            except ValueError as exc:  # noqa: PERF203 — includes EvidenceError
                logger.info("consolidation item rejected: %s", exc)
                continue
        return stored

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
