"""End-of-session memory consolidation: one batched model call per conversation.

Hardened v1.1, stabilised v1.1.1 (audit B1/B9/A4):
- Idempotent: a per-conversation watermark means re-running consolidation
  only processes new messages; exact-duplicate memories are deduped by hash.
- Citation existence is NOT entailment (B1): the model can never mint
  ``user_fact``/``confirmed_fact``. A claimed user_fact citing only user
  messages is downgraded to ``agent_interpretation`` at capped confidence
  and stored QUARANTINED (pending review, excluded from retrieval) until
  a user explicitly approves it. Other extracted claims are stored at
  capped confidence (<= 0.6); fabricated "user facts" never receive
  high confidence or live status.
- Evidence is verified: citations must parse, be in range, cite at least
  one NEW message (pre-watermark turns cannot be re-mined), and stored
  evidence references real message ids, which MemoryStore re-validates.
- New memories are checked for potential contradictions, which quarantine
  the candidate for user review — never auto-superseded on similarity.
- Watermark integrity (B9): the watermark advances ONLY after the model
  output parses successfully. Malformed output leaves the batch for a
  later retry; after ``MAX_PARSE_FAILURES`` consecutive malformed
  outputs for the same batch the batch is skipped (logged to
  ``decision_log``) so one poison batch cannot wedge consolidation
  forever. That bounded skip is the only path that drops a batch, and
  it is auditable.
- Bounded prompt: only a window is sent — up to ``CONTEXT_MESSAGES``
  prior turns for context plus up to ``MAX_NEW_MESSAGES_PER_RUN`` new
  turns, each truncated — never the entire history. If more new turns
  exist, the watermark advances only past the processed chunk and the
  next run continues. At most ``MAX_CANDIDATES_PER_RUN`` candidates are
  stored per run; excess candidates are dropped and logged.
- Concurrency: a per-conversation asyncio lock plus a cross-instance
  DB claim (settings table, expiring) ensure concurrent consolidation
  of the same conversation makes one model call, not two.
- Types are validated strictly: bool is not a number (``importance:
  true`` is rejected, not stored as 1.0), and kind/origin/content/
  evidence must be strings.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import math
import re
import time
import uuid

from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore, content_hash
from nova.core.model_manager import ModelManager

logger = logging.getLogger(__name__)

MAX_CANDIDATES_PER_RUN = 20
MAX_NEW_MESSAGES_PER_RUN = 40
CONTEXT_MESSAGES = 10
MAX_MESSAGE_CHARS = 2_000
MAX_PARSE_FAILURES = 3
_CLAIM_TTL_SECONDS = 300.0

_EXTRACTION_SYSTEM = (
    "You extract durable, useful long-term memories from a conversation. "
    'Reply with ONLY a JSON array of at most 20 items. Each item: '
    '{"kind": "fact"|"preference"|"episode"|"semantic", '
    '"origin": "user_fact"|"agent_observation"|"agent_interpretation", '
    '"content": "one factual sentence", "importance": 0.0-1.0, "evidence": "msg:<index>" '
    'or "msg:<index>,msg:<index>"}. '
    "Extract ONLY from messages marked [new]; messages marked [context] "
    "are background and must not be the sole citation. "
    "Every item MUST cite the message index(es) it came from in evidence. "
    "Use user_fact ONLY for things the user explicitly stated in a cited "
    "user message. Extract only stable, useful information (identity, "
    "preferences, commitments, context). Never invent information. "
    "If there is nothing worth remembering, reply with []."
)

# Confidence ceilings for model-extracted claims. Nothing consolidation
# produces is high-confidence: entailment is unverified (B1).
_CONFIDENCE = {
    "agent_observation": 0.6,
    "agent_interpretation": 0.5,
    "assumption": 0.4,
}
_CLAIMED_USER_FACT_CONFIDENCE = 0.5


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
        self._locks: dict[str, asyncio.Lock] = {}

    def _watermark(self, conversation_id: str) -> int:
        row = self.db.query_one(
            "SELECT last_message_id FROM consolidation_state"
            " WHERE conversation_id = ?", (conversation_id,))
        return int(row["last_message_id"]) if row else 0

    def _advance_watermark(self, conversation_id: str, message_id: int) -> None:
        self.db.execute(
            "INSERT INTO consolidation_state(conversation_id, last_message_id,"
            " updated_at) VALUES(?,?,?) ON CONFLICT(conversation_id) DO UPDATE"
            " SET last_message_id = excluded.last_message_id,"
            " updated_at = excluded.updated_at"
            " WHERE excluded.last_message_id >"
            " consolidation_state.last_message_id",
            (conversation_id, int(message_id), _now()))

    def _log(self, action: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at)"
            " VALUES('system',?,?,?)", (action, detail, _now()))

    # -- concurrency claim (cross-instance; settings table, no schema change) --

    def _claim(self, conversation_id: str) -> str | None:
        key = f"consolidation_claim:{conversation_id}"
        token = f"{uuid.uuid4().hex}:{time.time() + _CLAIM_TTL_SECONDS:.3f}"
        cur = self.db.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?)"
            " ON CONFLICT(key) DO NOTHING", (key, token))
        if cur.rowcount == 1:
            return token
        row = self.db.query_one(
            "SELECT value FROM settings WHERE key = ?", (key,))
        if not row:
            return None
        try:
            expiry = float(str(row["value"]).rsplit(":", 1)[1])
        except (ValueError, IndexError):
            expiry = 0.0
        if expiry > time.time():
            return None  # another run holds the claim
        # Expired claim (crashed run): take over with a CAS on the old value.
        cur = self.db.execute(
            "UPDATE settings SET value = ? WHERE key = ? AND value = ?",
            (token, key, row["value"]))
        return token if cur.rowcount == 1 else None

    def _release_claim(self, conversation_id: str, token: str) -> None:
        self.db.execute(
            "DELETE FROM settings WHERE key = ? AND value = ?",
            (f"consolidation_claim:{conversation_id}", token))

    async def consolidate(self, conversation_id: str) -> list[dict]:
        """Extract/store memories from new messages only. Returns stored rows.

        Concurrent calls for the same conversation serialise on a lock;
        the second then sees the advanced watermark and makes no model
        call. A second Consolidator instance/process is stopped by the
        DB claim and returns [] while a run is in flight.
        """
        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            token = self._claim(conversation_id)
            if token is None:
                logger.info(
                    "consolidation for %s already in flight; skipping",
                    conversation_id)
                return []
            try:
                return await self._consolidate_claimed(conversation_id)
            finally:
                self._release_claim(conversation_id, token)

    def _emergency_active(self) -> bool:
        return self.db.get_setting("emergency_stop") == "1"

    async def _consolidate_claimed(self, conversation_id: str) -> list[dict]:
        # Emergency stop: no model spend and no memory writes. Checked
        # before the model call and again after it (the stop may be
        # engaged while the call is in flight); on the post-model check
        # nothing is stored and the watermark is left untouched so the
        # batch can run once the stop is cleared.
        if self._emergency_active():
            logger.info(
                "consolidation for %s skipped: emergency stop active",
                conversation_id)
            return []
        turns = self.conversation.get_messages(conversation_id)
        if not turns:
            return []
        watermark = self._watermark(conversation_id)
        new_indices = [i for i, t in enumerate(turns)
                       if int(t["id"]) > watermark]
        if not new_indices:
            return []  # idempotent: nothing new since last consolidation
        first_new = new_indices[0]
        processed_indices = new_indices[:MAX_NEW_MESSAGES_PER_RUN]
        last_processed_id = int(turns[processed_indices[-1]]["id"])
        window_start = max(0, first_new - CONTEXT_MESSAGES)
        window = turns[window_start:processed_indices[-1] + 1]
        new_ids = {int(turns[i]["id"]) for i in processed_indices}
        # Indices in the prompt map to positions in `window`.
        transcript = "\n".join(
            "msg:{} {} [{}]: {}".format(
                i, t["role"],
                "new" if int(t["id"]) in new_ids else "context",
                str(t["content"])[:MAX_MESSAGE_CHARS])
            for i, t in enumerate(window))
        result = await self.model.chat(
            [
                {"role": "system", "content": _EXTRACTION_SYSTEM},
                {"role": "user", "content": transcript},
            ],
            model=getattr(getattr(self.model, 'config', None),
                          'structured_model', None),
            max_tokens=1200,
            temperature=0.1,
        )
        if self._emergency_active():
            logger.info(
                "consolidation for %s aborted after model call: "
                "emergency stop engaged; nothing stored, watermark held",
                conversation_id)
            return []
        content = result.get("content") if isinstance(result, dict) else None
        candidates = self._parse(content) if isinstance(content, str) else None
        if candidates is None:
            self._record_parse_failure(
                conversation_id, watermark, last_processed_id)
            return []
        self._clear_parse_failures(conversation_id)
        if len(candidates) > MAX_CANDIDATES_PER_RUN:
            self._log(
                "consolidation_candidates_capped",
                f"conversation {conversation_id}: model emitted "
                f"{len(candidates)} candidates; storing first "
                f"{MAX_CANDIDATES_PER_RUN}, dropping the rest")
            candidates = candidates[:MAX_CANDIDATES_PER_RUN]
        stored = []
        for item in candidates:
            if self._emergency_active():
                # Stop engaged mid-store (another thread/process): keep
                # what is already stored, hold the watermark so the
                # remainder is retried (dedup makes the retry safe).
                return stored
            try:
                stored_row = self._store_candidate(
                    item, window, new_ids, conversation_id)
            except ValueError as exc:
                logger.info("consolidation item rejected: %s", exc)
                continue
            if stored_row is not None:
                stored.append(stored_row)
        # Watermark advances only on a successful parse, and only past
        # the chunk actually processed.
        self._advance_watermark(conversation_id, last_processed_id)
        return stored

    def _record_parse_failure(self, conversation_id: str, watermark: int,
                              last_processed_id: int) -> None:
        """Malformed output: keep the batch, count failures, bound poison."""
        key = f"consolidation_parse_failures:{conversation_id}"
        raw = self.db.get_setting(key)
        try:
            failures = int(raw) if raw else 0
        except ValueError:
            failures = 0
        failures += 1
        logger.warning(
            "consolidation output unparseable for %s (failure %d/%d); "
            "watermark not advanced", conversation_id, failures,
            MAX_PARSE_FAILURES)
        if failures >= MAX_PARSE_FAILURES:
            # Poison batch: skip it (audited) rather than wedging forever.
            self._log(
                "consolidation_poison_batch_skipped",
                f"conversation {conversation_id}: {failures} consecutive "
                f"unparseable outputs; skipping messages "
                f"({watermark}, {last_processed_id}]")
            self._advance_watermark(conversation_id, last_processed_id)
            self._clear_parse_failures(conversation_id)
        else:
            self.db.set_setting(key, str(failures))

    def _clear_parse_failures(self, conversation_id: str) -> None:
        self.db.execute(
            "DELETE FROM settings WHERE key = ?",
            (f"consolidation_parse_failures:{conversation_id}",))

    def _store_candidate(self, item: dict, window: list[dict],
                         new_ids: set[int],
                         conversation_id: str) -> dict | None:
        kind = item.get("kind", "semantic")
        claimed_origin = item.get("origin", "agent_interpretation")
        content = item.get("content", "")
        evidence_raw = item.get("evidence", "")
        if not isinstance(kind, str) or not isinstance(claimed_origin, str) \
                or not isinstance(content, str) \
                or not isinstance(evidence_raw, str):
            logger.info("consolidation item rejected: non-string field")
            return None
        content = content.strip()
        if not content:
            return None
        importance = item.get("importance", 0.5)
        if isinstance(importance, bool) \
                or not isinstance(importance, (int, float)) \
                or not math.isfinite(float(importance)) \
                or not 0.0 <= float(importance) <= 1.0:
            logger.info("consolidation item rejected: bad importance %r",
                        importance)
            return None
        cited = self._parse_citations(evidence_raw, window)
        if not cited:
            logger.info("consolidation item rejected: no valid citations")
            return None
        if not any(int(window[i]["id"]) in new_ids for i in cited):
            logger.info(
                "consolidation item rejected: cites only context/"
                "pre-watermark messages")
            return None
        cited_roles = {window[i]["role"] for i in cited}
        # Origin downgrade (B1): consolidation can never mint user_fact or
        # confirmed_fact. A claimed user_fact supported only by user
        # citations becomes a quarantined interpretation pending explicit
        # user approval; anything else is a capped-confidence agent claim.
        quarantine = False
        if claimed_origin in ("user_fact", "confirmed_fact") \
                and cited_roles == {"user"}:
            origin = "agent_interpretation"
            confidence = _CLAIMED_USER_FACT_CONFIDENCE
            quarantine = True
        elif claimed_origin in ("user_fact", "confirmed_fact"):
            origin = "agent_interpretation"
            confidence = _CONFIDENCE[origin]
        elif claimed_origin == "agent_observation":
            origin = "agent_observation"
            confidence = _CONFIDENCE[origin]
        elif claimed_origin == "assumption":
            origin = "assumption"
            confidence = _CONFIDENCE[origin]
        else:
            origin = "agent_interpretation"
            confidence = _CONFIDENCE[origin]
        # Exact duplicate already live/quarantined: return it untouched.
        # In particular, never run contradiction detection (which
        # quarantines the candidate) against an established active row
        # merely because the model re-extracted it.
        duplicate = self.db.query_one(
            "SELECT * FROM memories WHERE content_hash = ? AND kind = ?"
            " AND (status = 'active' OR status = 'pending_review'"
            " OR (status = 'superseded' AND superseded_by IS NULL))"
            " ORDER BY id LIMIT 1", (content_hash(content), kind))
        if duplicate:
            return duplicate
        evidence = ",".join(f"msg:{window[i]['id']}" for i in cited)
        mid = self.memory.add(
            kind, origin, content, float(importance),
            evidence=evidence, conversation_id=conversation_id,
            confidence=confidence, actor="agent",
            pending_review=quarantine,
        )
        # Flag (and thereby quarantine) potential contradictions; never
        # auto-supersede. Skip if add() returned a pre-existing live row.
        row = self.memory.get(mid)
        if row and (row["status"] != "active" or not quarantine):
            try:
                self.memory.detect_contradictions(mid)
            except Exception as exc:  # noqa: BLE001 — flagging must not lose memory
                logger.warning("contradiction detection failed: %s", exc)
        return self.memory.get(mid)

    @staticmethod
    def _parse_citations(evidence: str, window: list[dict]) -> list[int]:
        indices = []
        for match in re.finditer(r"msg:(\d+)", evidence or ""):
            idx = int(match.group(1))
            if 0 <= idx < len(window) and idx not in indices:
                indices.append(idx)
        return indices

    @staticmethod
    def _parse(content: str) -> list[dict] | None:
        """Parsed candidate list, or None if the output is unparseable.

        Distinguishing malformed output (None: watermark must not
        advance) from a valid empty result ([]: advance) is the B9 fix.
        """
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`").strip()
            if text.startswith("json"):
                text = text[4:].strip()
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end < start:
            return None
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(data, list):
            return None
        return [item for item in data if isinstance(item, dict)]
