"""AMD Token Lab model access (OpenAI-compatible API).

Primary model DeepSeek-V4.1-Flash (chat/structured), fallback/reasoning
GLM-5.3-Flash. Handles rate-limit
retries (429 + Retry-After), fallback, streaming, and three separate daily
budgets:
- total model requests (every HTTP attempt, including failures/429s),
- successful requests,
- token usage (provider usage when available, documented estimator fallback).

Budget reservation is atomic (single BEGIN IMMEDIATE transaction) before each
attempt: total requests and estimated tokens are counted at reservation, and
a successful-call slot is leased (settings-table reservation list with
expiry, so a crashed process's slot is eventually reclaimable) -- concurrent
calls therefore cannot overspend any of the three budgets. Every attempt
settles exactly once and writes a usage_log row: success, HTTP/transport
failure, malformed payload, cancellation, and abandoned/interrupted streams
included. Settlement caps *accounted* usage at the budget and records any
provider-reported excess explicitly as overage (usage_summary + decision_log
+ the raw usage_log row): a provider that reports more than was reserved can
exceed the nominal token budget in reality, and this module does not claim
otherwise -- it caps accounting, blocks further calls, and surfaces the
overage honestly.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import math
import time
import uuid
from email.utils import parsedate_to_datetime
from typing import Any, AsyncIterator

import httpx

from nova.config import AgentConfig
from nova.credentials import MissingCredential as StoreMissingCredential
from nova.credentials import SecretStore
from nova.core.chat_extras import messages_for_model, model_supports_vision
from nova.db import Database

logger = logging.getLogger(__name__)


class ModelError(RuntimeError):
    pass


class MissingCredential(ModelError, StoreMissingCredential):
    """Chat-facing missing credential; also a store MissingCredential."""


class BudgetExceeded(ModelError):
    pass


class InvalidModelRequest(ModelError, ValueError):
    """Caller supplied invalid parameters (e.g. negative max_tokens)."""


def estimate_tokens(text: str) -> int:
    """Documented fallback estimator: ~4 chars/token, min 1 for non-empty."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


# Rough per-image prompt cost for budget reservation. Image data URIs
# must NOT be estimated by length (a 2 MiB image would reserve ~700k
# tokens); providers bill vision by tiles/tokens, not base64 chars.
IMAGE_TOKEN_ESTIMATE = 1024


def _estimate_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        content = m.get("content") or ""
        if isinstance(content, str):
            total += estimate_tokens(content) + 4  # role/framing overhead
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += IMAGE_TOKEN_ESTIMATE
                elif isinstance(part, dict) and part.get("type") == "text":
                    total += estimate_tokens(str(part.get("text") or ""))
                else:
                    total += estimate_tokens(
                        json.dumps(part, default=str))
            total += 4
        else:
            total += estimate_tokens(json.dumps(content, default=str)) + 4
    return total


def _safe_int(value: Any) -> int | None:
    """Non-negative int or None. Negative/bool/non-numeric usage is malformed
    and must never mint budget, so it is treated as missing (estimated)."""
    try:
        if value is None or isinstance(value, bool):
            return None
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if result >= 0 else None


class _Attempt:
    """One reserved model attempt; settle() is idempotent (exactly once)."""

    def __init__(self, manager: "ModelManager", reservation: dict, model: str,
                 prompt_estimate: int) -> None:
        self._manager = manager
        self.reservation = reservation
        self.model = model
        self.prompt_estimate = prompt_estimate
        self.settled = False
        self.info: dict = {}

    def settle(self, ok: bool, actual_tokens: int | None = None,
               prompt_tokens: int | None = None,
               completion_tokens: int | None = None,
               estimated: bool = True) -> dict:
        if self.settled:
            return self.info
        self.settled = True
        if prompt_tokens is None:
            prompt_tokens = self.prompt_estimate
        if completion_tokens is None:
            completion_tokens = 0
        if actual_tokens is None:
            actual_tokens = prompt_tokens + completion_tokens
        self.info = self._manager._settle_reservation(
            self.reservation, self.model, ok, actual_tokens,
            prompt_tokens, completion_tokens, estimated)
        return self.info


class ModelManager:
    def __init__(
        self,
        config: AgentConfig,
        db: Database,
        secrets: SecretStore,
        transport: httpx.AsyncTransport | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.secrets = secrets
        self._reservations: dict[str, dict] = {}
        self._client = httpx.AsyncClient(
            base_url=config.endpoint,
            timeout=httpx.Timeout(90.0, connect=15.0),
            transport=transport,
            trust_env=False,  # proxy env must not route/break model traffic
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def set_endpoint(self, endpoint: str) -> None:
        """Point the client at a new base URL live (API-key settings).

        Caller validates the URL (nova.api_key_settings); in-flight
        requests keep the URL they were built with.
        """
        self.config.endpoint = endpoint
        self._client.base_url = httpx.URL(endpoint)

    def _api_key(self) -> str:
        try:
            return self.secrets.get_api_key()
        except StoreMissingCredential as exc:
            raise MissingCredential(str(exc)) from exc

    # -- validation ------------------------------------------------------------

    def _validate_max_tokens(self, max_tokens: int | None) -> int:
        effective = self.config.max_tokens if max_tokens is None else max_tokens
        if isinstance(effective, bool) or not isinstance(effective, int) \
                or effective <= 0:
            raise InvalidModelRequest(
                f"max_tokens must be a positive integer, got {effective!r}")
        return effective

    @staticmethod
    def _validate_request(messages, temperature) -> None:
        if not isinstance(messages, list) or not messages or \
                any(not isinstance(m, dict) for m in messages):
            raise InvalidModelRequest("messages must be a non-empty list of objects")
        if temperature is not None and (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(float(temperature))):
            raise InvalidModelRequest(
                f"temperature must be a finite number, got {temperature!r}")

    # -- budgets ---------------------------------------------------------------

    def _messages_for_candidate(self, messages, model: str):
        """Per-candidate payload: image bytes only to vision models.

        Fallback candidates that are not allowlisted in
        ``vision_models`` get the image parts replaced by a text note,
        so a primary failure never leaks image bytes to a model the
        operator did not verify for vision.
        """
        try:
            return messages_for_model(
                messages,
                vision_capable=model_supports_vision(self.config, model),
                model=model)
        except ValueError as exc:
            raise InvalidModelRequest(str(exc)) from exc

    def _today(self) -> str:
        tz_name = getattr(self.config, "timezone", "UTC") or "UTC"
        try:
            from nova.timezones import resolve_timezone
            tz = resolve_timezone(tz_name)
        except Exception:  # noqa: BLE001 — bad tz falls back to UTC
            tz = _dt.timezone.utc
        return _dt.datetime.now(tz).strftime("%Y-%m-%d")

    def _budget_limits(self) -> tuple[int, int, int]:
        def _limit(value, fallback):
            if value is None:
                value = fallback
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                return max(0, int(fallback))

        daily_calls = getattr(self.config, "daily_model_calls", 200)
        total = _limit(getattr(self.config, "daily_model_requests", None),
                       max(int(daily_calls or 0) * 2, 1))
        successful = _limit(
            getattr(self.config, "daily_successful_model_calls", None),
            daily_calls)
        tokens = _limit(getattr(self.config, "daily_token_budget", None),
                        500_000)
        return total, successful, tokens

    def _lease_seconds(self) -> float:
        value = getattr(self.config, "model_reservation_lease_seconds", None)
        try:
            return max(1.0, float(value)) if value is not None else 600.0
        except (TypeError, ValueError):
            return 600.0

    @staticmethod
    def _reservation_key(day: str) -> str:
        return f"model_success_reservations:{day}"

    @staticmethod
    def _overage_key(day: str) -> str:
        return f"model_budget_overage:{day}"

    @staticmethod
    def _load_setting_json(conn, key: str, default):
        row = conn.execute(
            "SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            data = json.loads(row[0])
        except (TypeError, ValueError):
            return default
        return data if isinstance(data, type(default)) else default

    @staticmethod
    def _save_setting_json(conn, key: str, value) -> None:
        conn.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)))

    def usage_summary(self) -> dict:
        day = self._today()
        row = self.db.query_one(
            "SELECT * FROM model_budget_day WHERE day = ?", (day,)) or {}
        total_lim, success_lim, token_lim = self._budget_limits()
        now = time.time()

        def _setting(key, default):
            row = self.db.query_one(
                "SELECT value FROM settings WHERE key = ?", (key,))
            if not row:
                return default
            try:
                data = json.loads(row["value"])
            except (TypeError, ValueError):
                return default
            return data if isinstance(data, type(default)) else default

        reservations = _setting(self._reservation_key(day), [])
        overage = _setting(self._overage_key(day), {})
        reserved_success = sum(
            1 for r in reservations
            if isinstance(r, dict) and float(r.get("expires_at") or 0) > now)
        reserved_tokens = sum(
            max(0, int(r.get("reserved_tokens") or 0))
            for r in reservations
            if isinstance(r, dict) and float(r.get("expires_at") or 0) > now)
        successful = int(row.get("successful_requests") or 0)
        return {
            "day": day,
            "total_requests": int(row.get("total_requests") or 0),
            "successful_requests": successful,
            "reserved_successful_requests": reserved_success,
            "reserved_tokens": reserved_tokens,
            "total_tokens": int(row.get("total_tokens") or 0),
            "daily_model_requests": total_lim,
            "daily_successful_model_calls": success_lim,
            "daily_token_budget": token_lim,
            # Explicit provider overage beyond the accounted caps.
            "token_overage": int(overage.get("tokens") or 0),
            "successful_overage": int(overage.get("successful") or 0),
            "total_request_overage": int(overage.get("total_requests") or 0),
            # Back-compat keys
            "calls_today": successful,
            "daily_budget": success_lim,
        }

    def calls_today(self) -> int:
        """Successful calls today (back-compat semantics)."""
        return self.usage_summary()["successful_requests"]

    def _reserve_full(self, estimated_tokens: int) -> dict:
        """Atomically reserve total request + success slot + estimated tokens.

        Raises BudgetExceeded before any HTTP attempt if any budget would be
        exceeded, counting settled usage *and* live reservations.
        """
        if isinstance(estimated_tokens, bool) \
                or not isinstance(estimated_tokens, int) \
                or estimated_tokens < 0:
            raise InvalidModelRequest(
                f"estimated_tokens must be a non-negative integer, "
                f"got {estimated_tokens!r}")
        day = self._today()
        total_lim, success_lim, token_lim = self._budget_limits()
        request_id = uuid.uuid4().hex
        expires_at = time.time() + self._lease_seconds()
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO model_budget_day(day) VALUES(?)"
                " ON CONFLICT(day) DO NOTHING", (day,))
            row = conn.execute(
                "SELECT total_requests, successful_requests, total_tokens"
                " FROM model_budget_day WHERE day = ?", (day,)).fetchone()
            total, successful, tokens = int(row[0]), int(row[1]), int(row[2])
            now = time.time()
            reservations = [r for r in self._load_setting_json(
                conn, self._reservation_key(day), [])
                if isinstance(r, dict)
                and float(r.get("expires_at") or 0) > now]
            if total >= total_lim:
                raise BudgetExceeded(
                    f"Daily total model request budget reached ({total_lim})")
            if successful + len(reservations) >= success_lim:
                raise BudgetExceeded(
                    f"Daily successful model call budget reached ({success_lim})")
            if tokens + estimated_tokens > token_lim:
                raise BudgetExceeded(
                    f"Daily token budget would be exceeded "
                    f"({tokens}+{estimated_tokens} > {token_lim})")
            # reserved_tokens is tracked per reservation so capped
            # settlement can distinguish settled usage from other
            # in-flight reservations (see _settle_reservation).
            reservations.append({"id": request_id, "expires_at": expires_at,
                                 "reserved_tokens": estimated_tokens})
            self._save_setting_json(conn, self._reservation_key(day),
                                    reservations)
            conn.execute(
                "UPDATE model_budget_day SET total_requests = total_requests + 1,"
                " total_tokens = total_tokens + ? WHERE day = ?",
                (estimated_tokens, day))
        reservation = {
            "request_id": request_id, "day": day,
            "reserved_tokens": estimated_tokens, "success_reserved": True,
            "total_counted": True, "expires_at": expires_at,
        }
        self._reservations[request_id] = reservation
        return reservation

    def _reserve(self, estimated_tokens: int) -> str:
        """Back-compat wrapper returning the request id."""
        return self._reserve_full(estimated_tokens)["request_id"]

    def _renew_reservation(self, reservation: dict) -> None:
        """Extend a success-slot lease (long streams). Best-effort."""
        day = reservation["day"]
        expires_at = time.time() + self._lease_seconds()
        try:
            with self.db.tx() as conn:
                reservations = self._load_setting_json(
                    conn, self._reservation_key(day), [])
                for entry in reservations:
                    if isinstance(entry, dict) \
                            and entry.get("id") == reservation["request_id"]:
                        entry["expires_at"] = expires_at
                self._save_setting_json(conn, self._reservation_key(day),
                                        reservations)
            reservation["expires_at"] = expires_at
        except Exception:  # noqa: BLE001 — renewal must not kill the stream
            logger.warning("model reservation renewal failed", exc_info=True)

    def _settle_reservation(self, reservation: dict, model: str, ok: bool,
                            actual_tokens: int, prompt_tokens: int,
                            completion_tokens: int, estimated: bool) -> dict:
        """Log the attempt exactly once and reconcile accounted counters.

        Accounted tokens/successes/total are capped at their budgets; any
        provider-reported excess is recorded as explicit overage in the
        settings overage record and decision_log, while usage_log keeps the
        raw reported numbers.
        """
        request_id = reservation["request_id"]
        day = reservation["day"]
        reserved_tokens = int(reservation.get("reserved_tokens") or 0)
        actual_tokens = max(0, int(actual_tokens))
        prompt_tokens = max(0, int(prompt_tokens))
        completion_tokens = max(0, int(completion_tokens))
        total_lim, success_lim, token_lim = self._budget_limits()
        info = {"request_id": request_id, "accounted_tokens": actual_tokens,
                "actual_tokens": actual_tokens, "token_overage": 0,
                "successful_overage": 0, "total_request_overage": 0,
                "duplicate": False}
        with self.db.tx() as conn:
            existing = conn.execute(
                "SELECT id FROM usage_log WHERE request_id = ?",
                (request_id,)).fetchone()
            if existing is not None:
                info["duplicate"] = True
                self._reservations.pop(request_id, None)
                return info
            conn.execute(
                "INSERT INTO model_budget_day(day) VALUES(?)"
                " ON CONFLICT(day) DO NOTHING", (day,))
            row = conn.execute(
                "SELECT total_requests, successful_requests, total_tokens"
                " FROM model_budget_day WHERE day = ?", (day,)).fetchone()
            total, successful, tokens = int(row[0]), int(row[1]), int(row[2])
            # Release the success-slot lease (held = still ours).
            reservations = self._load_setting_json(
                conn, self._reservation_key(day), [])
            held = any(isinstance(r, dict) and r.get("id") == request_id
                       for r in reservations)
            reservations = [r for r in reservations
                            if not (isinstance(r, dict)
                                    and r.get("id") == request_id)]
            self._save_setting_json(conn, self._reservation_key(day),
                                    reservations)
            conn.execute(
                "INSERT INTO usage_log(model, prompt_tokens, completion_tokens,"
                " total_tokens, estimated, ok, request_id, created_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (model, prompt_tokens, completion_tokens, actual_tokens,
                 1 if estimated else 0, 1 if ok else 0, request_id,
                 _dt.datetime.now(_dt.timezone.utc).isoformat(
                     timespec="seconds")))
            # Tokens: the counter mixes settled accounted usage with
            # in-flight reservations. Capping the mixed counter at the
            # budget would erase *other* reservations from accounting,
            # letting later calls overspend. Separate them: cap only
            # settled usage, then add other reservations back untouched.
            others_reserved = sum(
                max(0, int(r.get("reserved_tokens") or 0))
                for r in reservations if isinstance(r, dict))
            base_tokens = tokens - reserved_tokens
            settled_base = max(0, base_tokens - others_reserved)
            if settled_base >= token_lim:
                accounted_total = settled_base + others_reserved
                token_overage = actual_tokens
                info["accounted_tokens"] = 0
            else:
                uncapped = settled_base + actual_tokens
                capped = min(uncapped, token_lim)
                accounted_total = capped + others_reserved
                token_overage = uncapped - capped
                info["accounted_tokens"] = capped - settled_base
            info["token_overage"] = int(token_overage)
            # Successes: a held lease guarantees a slot; an expired/forced
            # success is counted only up to the cap, excess is overage.
            successful_overage = 0
            if ok:
                if successful < success_lim:
                    successful += 1
                else:
                    successful_overage = 1
            info["successful_overage"] = successful_overage
            # Total requests were counted at reservation; forced logs
            # (_log_usage past budget) count only up to the cap.
            total_overage = 0
            if not reservation.get("total_counted"):
                if total < total_lim:
                    total += 1
                else:
                    total_overage = 1
            info["total_request_overage"] = total_overage
            conn.execute(
                "UPDATE model_budget_day SET total_requests = ?,"
                " successful_requests = ?, total_tokens = ? WHERE day = ?",
                (total, successful, accounted_total, day))
            if token_overage or successful_overage or total_overage:
                overage = self._load_setting_json(
                    conn, self._overage_key(day), {})
                overage["tokens"] = int(overage.get("tokens") or 0) \
                    + int(token_overage)
                overage["successful"] = int(overage.get("successful") or 0) \
                    + successful_overage
                overage["total_requests"] = \
                    int(overage.get("total_requests") or 0) + total_overage
                self._save_setting_json(conn, self._overage_key(day), overage)
                conn.execute(
                    "INSERT INTO decision_log(actor, action, detail, created_at)"
                    " VALUES(?,?,?,?)",
                    ("system", "model_budget_overage",
                     json.dumps({"request_id": request_id, "model": model,
                                 "day": day, "actual_tokens": actual_tokens,
                                 "token_overage": int(token_overage),
                                 "successful_overage": successful_overage,
                                 "total_request_overage": total_overage}),
                     _dt.datetime.now(_dt.timezone.utc).isoformat(
                         timespec="seconds")))
                logger.warning(
                    "model budget overage recorded: %s", info)
        self._reservations.pop(request_id, None)
        return info

    def _settle(self, request_id: str, model: str, ok: bool,
                reserved_tokens: int, actual_tokens: int | None,
                prompt_tokens: int, completion_tokens: int,
                estimated: bool) -> dict:
        """Back-compat settlement by request id."""
        reservation = self._reservations.get(request_id) or {
            "request_id": request_id, "day": self._today(),
            "reserved_tokens": reserved_tokens, "success_reserved": False,
            "total_counted": False, "expires_at": 0,
        }
        final = reserved_tokens if actual_tokens is None else actual_tokens
        return self._settle_reservation(
            reservation, model, ok, final, prompt_tokens, completion_tokens,
            estimated)

    def _log_usage(self, model: str, ok: bool, usage: dict | None) -> None:
        """Back-compat direct log of already-incurred usage.

        Accounted counters stay capped; usage past a budget is recorded as
        explicit overage rather than silently exceeding the counters.
        """
        usage = usage if isinstance(usage, dict) else {}
        prompt = _safe_int(usage.get("prompt_tokens")) or 0
        completion = _safe_int(usage.get("completion_tokens")) or 0
        reported_total = _safe_int(usage.get("total_tokens")) or 0
        actual = max(prompt + completion, reported_total)
        try:
            reservation = self._reserve_full(actual)
        except BudgetExceeded:
            reservation = {
                "request_id": uuid.uuid4().hex, "day": self._today(),
                "reserved_tokens": 0, "success_reserved": False,
                "total_counted": False, "expires_at": 0,
            }
        self._settle_reservation(reservation, model, ok, actual, prompt,
                                 completion, False)

    # -- payload parsing ---------------------------------------------------------

    @staticmethod
    def _extract_content(message: Any, model: str) -> str:
        if not isinstance(message, dict):
            raise ModelError(f"model {model} returned malformed message")
        content = message.get("content")
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part, str):
                    parts.append(part)
                else:
                    raise ModelError(
                        f"model {model} returned malformed content parts")
            return "".join(parts)
        raise ModelError(f"model {model} returned malformed content")

    def _parse_usage(self, usage: Any, model: str, prompt_estimate: int,
                     content: str) -> tuple[int, int, int, bool]:
        if usage is None:
            usage = {}
        if not isinstance(usage, dict):
            raise ModelError(f"model {model} returned malformed usage")
        prompt = _safe_int(usage.get("prompt_tokens"))
        completion = _safe_int(usage.get("completion_tokens"))
        reported_total = _safe_int(usage.get("total_tokens"))
        estimated = False
        if prompt is None:
            prompt = prompt_estimate
            estimated = True
        if completion is None:
            completion = estimate_tokens(content)
            estimated = True
        # Never trust a total smaller than prompt+completion (undercount).
        total = max(prompt + completion, reported_total or 0)
        return prompt, completion, total, estimated

    # -- chat --------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict | None = None,
    ) -> dict[str, Any]:
        """One completion. Returns content/tool_calls/finish/usage/model."""
        self._validate_request(messages, temperature)
        self._validate_max_tokens(max_tokens)
        if not self.secrets.has_api_key():
            raise MissingCredential(
                "No AMD API key configured; chat is disabled until one is provided.")
        # Explicit model first, then configured primary/fallback: an
        # explicit structured/reasoning choice must still fall back on
        # empty completion or provider failure, never dead-end.
        order = list(dict.fromkeys(
            [m for m in (model, self.config.primary_model,
                         self.config.fallback_model) if m]))
        last_error: Exception | None = None
        for candidate in order:
            attempts = 0
            while attempts < 2:
                attempts += 1
                try:
                    return await self._chat_once(
                        candidate, messages, tools=tools, max_tokens=max_tokens,
                        temperature=temperature, response_format=response_format)
                except _RateLimited as exc:
                    last_error = exc
                    logger.warning("model %s rate limited: %s", candidate, exc)
                    if attempts < 2 and exc.retry_after <= 60:
                        await asyncio.sleep(exc.retry_after)
                        continue
                    break  # fall back rather than retrying early/late
                except (BudgetExceeded, MissingCredential,
                        InvalidModelRequest):
                    raise
                except _NonRetryable as exc:
                    # Auth/bad-request errors: fallback would mask the cause.
                    raise ModelError(str(exc)) from exc
                except ModelError as exc:
                    last_error = exc
                    break
        raise ModelError(f"All models failed; last error: {last_error!r}")

    async def _chat_once(
        self, model: str, messages: list[dict], *,
        tools: list[dict] | None, max_tokens: int | None,
        temperature: float | None, response_format: dict | None,
    ) -> dict[str, Any]:
        effective_max = self._validate_max_tokens(max_tokens)
        if model == getattr(self.config, "reasoning_model", None):
            # Reasoning models spend tokens thinking before answering;
            # below ~2000 the visible reply truncates or comes back
            # empty (live-verified). Floor the budget; accounting
            # reserves the floored amount, so budgets stay honest.
            effective_max = max(effective_max, 2000)
        wire_messages = self._messages_for_candidate(messages, model)
        prompt_estimate = _estimate_messages_tokens(wire_messages)
        reservation = self._reserve_full(prompt_estimate + effective_max)
        attempt = _Attempt(self, reservation, model, prompt_estimate)
        body: dict[str, Any] = {
            "model": model, "messages": wire_messages,
            "max_tokens": effective_max}
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
        if response_format:
            body["response_format"] = response_format
        try:
            resp = await self._client.post(
                "/chat/completions", json=body,
                headers={"Authorization": f"Bearer {self._api_key()}"})
        except asyncio.CancelledError:
            attempt.settle(False)
            raise
        except httpx.HTTPError as exc:
            attempt.settle(False)
            raise ModelError(f"model {model} transport error: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 — settle every attempt
            attempt.settle(False)
            raise ModelError(f"model {model} request error: {exc}") from exc
        try:
            if resp.status_code == 429:
                attempt.settle(False)
                raise _RateLimited(
                    _parse_retry_after(resp.headers.get("Retry-After")))
            if resp.status_code >= 400:
                attempt.settle(False)
                if 400 <= resp.status_code < 500 and resp.status_code != 408:
                    raise _NonRetryable(
                        f"model {model} HTTP {resp.status_code} (not retryable)")
                raise ModelError(f"model {model} HTTP {resp.status_code}")
            try:
                data = resp.json()
            except ValueError as exc:
                raise ModelError(f"model {model} returned invalid JSON") from exc
            if not isinstance(data, dict):
                raise ModelError(f"model {model} returned malformed payload")
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ModelError(f"model {model} returned no choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise ModelError(f"model {model} returned malformed choice")
            message = choice.get("message")
            content = self._extract_content(message, model)
            tool_calls = message.get("tool_calls") if isinstance(message, dict) \
                else None
            if tool_calls is None:
                tool_calls = []
            if not isinstance(tool_calls, list):
                raise ModelError(f"model {model} returned malformed tool_calls")
            if not content.strip() and not tool_calls:
                # Empty completion (e.g. reasoning model spent the whole
                # token budget thinking): treat as a model failure so the
                # fallback model is tried, instead of persisting/rendering
                # an empty assistant reply.
                raise ModelError(
                    f"model {model} returned an empty completion "
                    f"(finish_reason={choice.get('finish_reason')!r})")
            usage = data.get("usage")
            prompt_tokens, completion_tokens, total, estimated = \
                self._parse_usage(usage, model, prompt_estimate, content)
        except (_RateLimited, _NonRetryable):
            raise
        except ModelError:
            attempt.settle(False)
            raise
        except asyncio.CancelledError:
            attempt.settle(False)
            raise
        except Exception as exc:  # noqa: BLE001 — malformed payloads are graceful
            attempt.settle(False)
            raise ModelError(
                f"model {model} returned malformed payload: {exc}") from exc
        info = attempt.settle(True, total, prompt_tokens, completion_tokens,
                              estimated)
        result: dict[str, Any] = {
            "content": content,
            "tool_calls": tool_calls,
            "finish": choice.get("finish_reason")
            if isinstance(choice.get("finish_reason"), (str, type(None)))
            else str(choice.get("finish_reason")),
            "usage": usage if isinstance(usage, dict) else {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total},
            "model": data.get("model") if isinstance(data.get("model"), str)
            else model,
        }
        if info.get("token_overage") or info.get("successful_overage"):
            result["budget_overage"] = {
                "token_overage": info["token_overage"],
                "successful_overage": info["successful_overage"],
                "accounted_tokens": info["accounted_tokens"],
                "actual_tokens": info["actual_tokens"],
            }
        return result

    async def stream_chat(
        self, messages: list[dict], *,
        model: str | None = None, max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[dict]:
        """Yield {'delta': str} chunks; final chunk carries finish/usage/model.

        True streaming; falls back to the secondary model if the primary
        fails before the first chunk. Budgets apply per attempt, and every
        attempt settles -- including consumer abandonment (aclose) and
        cancellation mid-stream. Optional *tools* are forwarded so streamed
        chat can use the same tool definitions as the non-streaming path.
        """
        self._validate_request(messages, temperature)
        self._validate_max_tokens(max_tokens)
        if not self.secrets.has_api_key():
            raise MissingCredential("No AMD API key configured; chat is disabled.")
        # Explicit model first, then configured primary/fallback: an
        # explicit structured/reasoning choice must still fall back on
        # empty completion or provider failure, never dead-end.
        order = list(dict.fromkeys(
            [m for m in (model, self.config.primary_model,
                         self.config.fallback_model) if m]))
        last_error: Exception | None = None
        for candidate in order:
            # Some providers reject stream_options with HTTP 400: retry
            # the same model exactly once without it before giving up /
            # falling back. Each attempt reserves and settles separately.
            variants = ((True, True), (False, True), (False, False)) \
                if tools else ((True, False), (False, False))
            for include_stream_options, send_tools in variants:
                yielded = False
                inner = self._stream_once(
                    candidate, messages, max_tokens=max_tokens,
                    temperature=temperature,
                    include_stream_options=include_stream_options,
                    tools=tools if send_tools else None)
                try:
                    async for chunk in inner:
                        yielded = True
                        yield chunk
                    return
                except _StreamOptionsRejected as exc:
                    last_error = exc
                    if yielded:
                        raise ModelError(str(exc)) from exc
                    logger.warning(
                        "stream model %s rejected stream_options (400); "
                        "retrying once without it", candidate)
                    continue
                except _ToolsRejected as exc:
                    last_error = exc
                    if yielded:
                        raise ModelError(str(exc)) from exc
                    logger.warning(
                        "stream model %s rejected tools (400); "
                        "retrying once without tools", candidate)
                    continue
                except (BudgetExceeded, MissingCredential,
                        InvalidModelRequest):
                    raise
                except _NonRetryable as exc:
                    raise ModelError(str(exc)) from exc
                except ModelError as exc:
                    last_error = exc
                    if yielded:
                        raise
                    logger.warning("stream model %s failed pre-chunk: %s",
                                   candidate, exc)
                    break
                finally:
                    await inner.aclose()
        raise ModelError(f"All models failed; last error: {last_error!r}")

    async def _stream_once(
        self, model: str, messages: list[dict], *,
        max_tokens: int | None, temperature: float | None,
        include_stream_options: bool = True,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[dict]:
        effective_max = self._validate_max_tokens(max_tokens)
        if model == getattr(self.config, "reasoning_model", None):
            # Reasoning models spend tokens thinking before answering;
            # below ~2000 the visible reply truncates or comes back
            # empty (live-verified). Floor the budget; accounting
            # reserves the floored amount, so budgets stay honest.
            effective_max = max(effective_max, 2000)
        wire_messages = self._messages_for_candidate(messages, model)
        prompt_estimate = _estimate_messages_tokens(wire_messages)
        reservation = self._reserve_full(prompt_estimate + effective_max)
        attempt = _Attempt(self, reservation, model, prompt_estimate)
        body: dict[str, Any] = {
            "model": model, "messages": wire_messages,
            "max_tokens": effective_max, "stream": True,
        }
        if include_stream_options:
            body["stream_options"] = {"include_usage": True}
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
        finish = None
        completion_text: list[str] = []
        usage: dict = {}
        tool_acc: dict[int, dict] = {}
        saw_done = False
        last_renew = time.time()
        try:
            async with self._client.stream(
                    "POST", "/chat/completions", json=body,
                    headers={"Authorization":
                             f"Bearer {self._api_key()}"}) as resp:
                if resp.status_code == 429:
                    await resp.aread()
                    attempt.settle(False)
                    raise ModelError(f"model {model} rate limited (429)")
                if resp.status_code >= 400:
                    await resp.aread()
                    attempt.settle(False)
                    if resp.status_code == 400 and include_stream_options:
                        raise _StreamOptionsRejected(
                            f"model {model} HTTP 400 with stream_options")
                    if resp.status_code == 400 and tools:
                        raise _ToolsRejected(
                            f"model {model} HTTP 400 with tools")
                    if 400 <= resp.status_code < 500 and resp.status_code != 408:
                        raise _NonRetryable(
                            f"model {model} HTTP {resp.status_code} (not retryable)")
                    raise ModelError(f"model {model} HTTP {resp.status_code}")
                async for line in resp.aiter_lines():
                    if time.time() - last_renew > self._lease_seconds() / 2:
                        self._renew_reservation(reservation)
                        last_renew = time.time()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        raise ModelError(
                            f"model {model} returned malformed stream chunk"
                        ) from exc
                    if not isinstance(chunk, dict):
                        raise ModelError(
                            f"model {model} returned malformed stream chunk")
                    if chunk.get("usage") is not None:
                        if not isinstance(chunk["usage"], dict):
                            raise ModelError(
                                f"model {model} returned malformed usage")
                        usage = chunk["usage"]
                    choices = chunk.get("choices")
                    if choices is None:
                        continue
                    if not isinstance(choices, list):
                        raise ModelError(
                            f"model {model} returned malformed stream choices")
                    if not choices:
                        continue
                    choice = choices[0]
                    if not isinstance(choice, dict):
                        raise ModelError(
                            f"model {model} returned malformed stream choice")
                    delta = choice.get("delta")
                    if delta is None:
                        delta = {}
                    if not isinstance(delta, dict):
                        raise ModelError(
                            f"model {model} returned malformed stream delta")
                    content = delta.get("content")
                    if content is not None:
                        if isinstance(content, list):
                            content = self._extract_content(
                                {"content": content}, model)
                        if not isinstance(content, str):
                            raise ModelError(
                                f"model {model} returned malformed delta content")
                        if content:
                            completion_text.append(content)
                            yield {"delta": content}
                    raw_calls = delta.get("tool_calls")
                    if raw_calls is not None:
                        if not isinstance(raw_calls, list):
                            raise ModelError(
                                f"model {model} returned malformed stream tool_calls")
                        _merge_stream_tool_calls(tool_acc, raw_calls, model)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"] \
                            if isinstance(choice["finish_reason"], str) \
                            else str(choice["finish_reason"])
        except (ModelError, _NonRetryable, _StreamOptionsRejected):
            attempt.settle(False, prompt_estimate
                           + estimate_tokens("".join(completion_text)),
                           prompt_estimate,
                           estimate_tokens("".join(completion_text)), True)
            raise
        except asyncio.CancelledError:
            attempt.settle(False, prompt_estimate
                           + estimate_tokens("".join(completion_text)),
                           prompt_estimate,
                           estimate_tokens("".join(completion_text)), True)
            raise
        except httpx.HTTPError as exc:
            attempt.settle(False, prompt_estimate
                           + estimate_tokens("".join(completion_text)),
                           prompt_estimate,
                           estimate_tokens("".join(completion_text)), True)
            raise ModelError(f"model {model} transport error: {exc}") from exc
        except GeneratorExit:
            # Consumer abandoned the stream: settle synchronously (no yield
            # is allowed while closing) with partial-output accounting.
            attempt.settle(False, prompt_estimate
                           + estimate_tokens("".join(completion_text)),
                           prompt_estimate,
                           estimate_tokens("".join(completion_text)), True)
            raise
        except Exception as exc:  # noqa: BLE001 — settle every attempt
            attempt.settle(False, prompt_estimate
                           + estimate_tokens("".join(completion_text)),
                           prompt_estimate,
                           estimate_tokens("".join(completion_text)), True)
            raise ModelError(f"model {model} stream error: {exc}") from exc
        if not saw_done and finish is None:
            attempt.settle(False, prompt_estimate
                           + estimate_tokens("".join(completion_text)),
                           prompt_estimate,
                           estimate_tokens("".join(completion_text)), True)
            raise ModelError(f"model {model} stream ended without finish")
        try:
            prompt_tokens, completion_tokens, total, estimated = \
                self._parse_usage(usage, model, prompt_estimate,
                                  "".join(completion_text))
        except ModelError:
            attempt.settle(False)
            raise
        info = attempt.settle(True, total, prompt_tokens, completion_tokens,
                              estimated)
        final: dict[str, Any] = {
            "finish": finish,
            "model": model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total,
            },
        }
        if tool_acc:
            final["tool_calls"] = [tool_acc[i] for i in sorted(tool_acc)]
        if info.get("token_overage") or info.get("successful_overage"):
            final["budget_overage"] = {
                "token_overage": info["token_overage"],
                "successful_overage": info["successful_overage"],
                "accounted_tokens": info["accounted_tokens"],
                "actual_tokens": info["actual_tokens"],
            }
        yield final


class _RateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"rate limited, retry after {retry_after}s")
        self.retry_after = retry_after


class _NonRetryable(Exception):
    pass


class _StreamOptionsRejected(Exception):
    """HTTP 400 on a streaming request that sent stream_options."""


class _ToolsRejected(Exception):
    """HTTP 400 on a streaming request that sent tools."""


def _merge_stream_tool_calls(tool_acc: dict[int, dict], deltas: list,
                             model: str) -> None:
    """Accumulate OpenAI-style streamed tool_call fragments by index."""
    for item in deltas:
        if not isinstance(item, dict):
            raise ModelError(f"model {model} returned malformed stream tool_call")
        try:
            idx = int(item.get("index", 0))
        except (TypeError, ValueError) as exc:
            raise ModelError(
                f"model {model} returned malformed stream tool_call index"
            ) from exc
        slot = tool_acc.setdefault(idx, {
            "id": "", "type": "function",
            "function": {"name": "", "arguments": ""},
        })
        if item.get("id"):
            slot["id"] = str(item["id"])
        if item.get("type"):
            slot["type"] = str(item["type"])
        fn = item.get("function") or {}
        if fn and not isinstance(fn, dict):
            raise ModelError(
                f"model {model} returned malformed stream tool_call function")
        if isinstance(fn, dict):
            if fn.get("name"):
                slot["function"]["name"] = (
                    slot["function"]["name"] + str(fn["name"])
                    if slot["function"]["name"] else str(fn["name"]))
            if fn.get("arguments"):
                slot["function"]["arguments"] += str(fn["arguments"])


def _parse_retry_after(value: str | None) -> float:
    if not value:
        return 1.0
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        if when is not None:
            if when.tzinfo is None:
                when = when.replace(tzinfo=_dt.timezone.utc)
            return max(0.0, (when - _dt.datetime.now(_dt.timezone.utc))
                       .total_seconds())
    except (TypeError, ValueError):
        pass
    return 1.0
