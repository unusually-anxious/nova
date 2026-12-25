"""AMD Token Lab model access (OpenAI-compatible API).

Primary model GLM-5.3-Flash, fallback DeepSeek-V4.1-Flash. Handles rate-limit
retries (429 + Retry-After), fallback, streaming, and — v1.1 — three
separate enforced daily budgets:
- total model requests (every HTTP attempt, including failures/429s),
- successful requests,
- token usage (provider usage when available, documented estimator fallback).
Budget reservation is atomic (single transaction) before each attempt, so
concurrent calls cannot overspend; failures are logged, never free.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import uuid
from email.utils import parsedate_to_datetime
from typing import Any, AsyncIterator

import httpx

from nova.config import AgentConfig
from nova.credentials import SecretStore
from nova.db import Database

logger = logging.getLogger(__name__)


class ModelError(RuntimeError):
    pass


class MissingCredential(ModelError):
    pass


class BudgetExceeded(ModelError):
    pass


def estimate_tokens(text: str) -> int:
    """Documented fallback estimator: ~4 chars/token, min 1 for non-empty."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _estimate_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        content = m.get("content") or ""
        if isinstance(content, str):
            total += estimate_tokens(content) + 4  # role/framing overhead
        else:
            total += estimate_tokens(json.dumps(content, default=str)) + 4
    return total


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
        self._client = httpx.AsyncClient(
            base_url=config.endpoint,
            timeout=httpx.Timeout(90.0, connect=15.0),
            transport=transport,
            trust_env=False,  # proxy env must not route/break model traffic
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- budgets ---------------------------------------------------------------

    def _today(self) -> str:
        tz_name = getattr(self.config, "timezone", "UTC") or "UTC"
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(tz_name)
        except Exception:  # noqa: BLE001 — bad tz falls back to UTC
            tz = _dt.timezone.utc
        return _dt.datetime.now(tz).strftime("%Y-%m-%d")

    def _budget_limits(self) -> tuple[int, int, int]:
        total = int(getattr(self.config, "daily_model_requests", 0)
                    or max(self.config.daily_model_calls * 2, 1))
        successful = int(getattr(self.config, "daily_successful_model_calls", 0)
                         or self.config.daily_model_calls)
        tokens = int(getattr(self.config, "daily_token_budget", 0) or 500_000)
        return total, successful, tokens

    def usage_summary(self) -> dict:
        day = self._today()
        row = self.db.query_one(
            "SELECT * FROM model_budget_day WHERE day = ?", (day,)) or {}
        total_lim, success_lim, token_lim = self._budget_limits()
        return {
            "day": day,
            "total_requests": int(row.get("total_requests") or 0),
            "successful_requests": int(row.get("successful_requests") or 0),
            "total_tokens": int(row.get("total_tokens") or 0),
            "daily_model_requests": total_lim,
            "daily_successful_model_calls": success_lim,
            "daily_token_budget": token_lim,
            # Back-compat keys
            "calls_today": int(row.get("successful_requests") or 0),
            "daily_budget": success_lim,
        }

    def calls_today(self) -> int:
        """Successful calls today (back-compat semantics)."""
        return self.usage_summary()["successful_requests"]

    def _reserve(self, estimated_tokens: int) -> str:
        """Atomically reserve one total request + estimated tokens.

        Raises BudgetExceeded before any HTTP attempt if any of the three
        budgets would be exceeded. Returns a request id for settlement.
        """
        day = self._today()
        total_lim, success_lim, token_lim = self._budget_limits()
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO model_budget_day(day) VALUES(?)"
                " ON CONFLICT(day) DO NOTHING", (day,))
            row = conn.execute(
                "SELECT * FROM model_budget_day WHERE day = ?", (day,)).fetchone()
            total, successful, tokens = row[1], row[2], row[3]
            if total >= total_lim:
                raise BudgetExceeded(
                    f"Daily total model request budget reached ({total_lim})")
            if successful >= success_lim:
                raise BudgetExceeded(
                    f"Daily successful model call budget reached ({success_lim})")
            if tokens + estimated_tokens > token_lim:
                raise BudgetExceeded(
                    f"Daily token budget would be exceeded "
                    f"({tokens}+{estimated_tokens} > {token_lim})")
            conn.execute(
                "UPDATE model_budget_day SET total_requests = total_requests + 1,"
                " total_tokens = total_tokens + ? WHERE day = ?",
                (estimated_tokens, day))
        return uuid.uuid4().hex

    def _settle(self, request_id: str, model: str, ok: bool,
                reserved_tokens: int, actual_tokens: int | None,
                prompt_tokens: int, completion_tokens: int,
                estimated: bool) -> None:
        """Log the attempt and reconcile counters (success + token delta)."""
        day = self._today()
        final_tokens = reserved_tokens if actual_tokens is None else actual_tokens
        delta = final_tokens - reserved_tokens
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO usage_log(model, prompt_tokens, completion_tokens,"
                " total_tokens, estimated, ok, request_id, created_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (model, prompt_tokens, completion_tokens, final_tokens,
                 1 if estimated else 0, 1 if ok else 0, request_id,
                 _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")))
            conn.execute(
                "UPDATE model_budget_day SET successful_requests ="
                " successful_requests + ?, total_tokens = MAX(0, total_tokens + ?)"
                " WHERE day = ?",
                (1 if ok else 0, delta, day))

    def _log_usage(self, model: str, ok: bool, usage: dict | None) -> None:
        """Back-compat direct log (counts as a total request too)."""
        usage = usage or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        try:
            request_id = self._reserve(prompt + completion)
        except BudgetExceeded:
            request_id = uuid.uuid4().hex
            day = self._today()
            with self.db.tx() as conn:
                conn.execute(
                    "INSERT INTO model_budget_day(day, total_requests, total_tokens)"
                    " VALUES(?,1,?) ON CONFLICT(day) DO UPDATE SET"
                    " total_requests = total_requests + 1,"
                    " total_tokens = total_tokens + excluded.total_tokens",
                    (day, prompt + completion))
            self._settle(request_id, model, ok, prompt + completion,
                         prompt + completion, prompt, completion, False)
            return
        self._settle(request_id, model, ok, prompt + completion,
                     prompt + completion, prompt, completion, False)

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
        if not self.secrets.has_api_key():
            raise MissingCredential(
                "No AMD API key configured; chat is disabled until one is provided.")
        order = [model] if model else [self.config.primary_model,
                                       self.config.fallback_model]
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
                except BudgetExceeded:
                    raise
                except MissingCredential:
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
        effective_max = max_tokens or self.config.max_tokens
        prompt_estimate = _estimate_messages_tokens(messages)
        reserved = prompt_estimate + effective_max
        request_id = self._reserve(reserved)
        body: dict[str, Any] = {
            "model": model, "messages": messages, "max_tokens": effective_max}
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
        if response_format:
            body["response_format"] = response_format
        try:
            resp = await self._client.post(
                "/chat/completions", json=body,
                headers={"Authorization": f"Bearer {self.secrets.get_api_key()}"})
        except httpx.HTTPError as exc:
            self._settle(request_id, model, False, reserved, prompt_estimate,
                         prompt_estimate, 0, True)
            raise ModelError(f"model {model} transport error: {exc}") from exc
        if resp.status_code == 429:
            self._settle(request_id, model, False, reserved, prompt_estimate,
                         prompt_estimate, 0, True)
            raise _RateLimited(_parse_retry_after(resp.headers.get("Retry-After")))
        if resp.status_code >= 400:
            self._settle(request_id, model, False, reserved, prompt_estimate,
                         prompt_estimate, 0, True)
            if 400 <= resp.status_code < 500 and resp.status_code != 408:
                raise _NonRetryable(
                    f"model {model} HTTP {resp.status_code} (not retryable)")
            raise ModelError(f"model {model} HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            self._settle(request_id, model, False, reserved, prompt_estimate,
                         prompt_estimate, 0, True)
            raise ModelError(f"model {model} returned invalid JSON") from exc
        choices = data.get("choices") or []
        if not choices:
            self._settle(request_id, model, False, reserved, prompt_estimate,
                         prompt_estimate, 0, True)
            raise ModelError(f"model {model} returned no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens = _safe_int(usage.get("prompt_tokens"))
        completion_tokens = _safe_int(usage.get("completion_tokens"))
        if prompt_tokens is None and completion_tokens is None:
            prompt_tokens = prompt_estimate
            completion_tokens = estimate_tokens(content)
            estimated = True
        else:
            prompt_tokens = prompt_tokens or 0
            completion_tokens = completion_tokens or 0
            estimated = False
        total = _safe_int(usage.get("total_tokens"))
        if total is None:
            total = prompt_tokens + completion_tokens
        self._settle(request_id, model, True, reserved, total,
                     prompt_tokens, completion_tokens, estimated)
        return {
            "content": content,
            "tool_calls": message.get("tool_calls") or [],
            "finish": choice.get("finish_reason"),
            "usage": usage,
            "model": data.get("model", model),
        }

    async def stream_chat(
        self, messages: list[dict], *,
        model: str | None = None, max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[dict]:
        """Yield {'delta': str} chunks; final chunk carries {'finish': str}.

        True streaming; falls back to the secondary model if the primary
        fails before the first chunk. Budgets apply per attempt.
        """
        if not self.secrets.has_api_key():
            raise MissingCredential("No AMD API key configured; chat is disabled.")
        order = [model] if model else [self.config.primary_model,
                                       self.config.fallback_model]
        last_error: Exception | None = None
        for candidate in order:
            yielded = False
            try:
                async for chunk in self._stream_once(
                        candidate, messages, max_tokens=max_tokens,
                        temperature=temperature):
                    yielded = True
                    yield chunk
                return
            except BudgetExceeded:
                raise
            except _NonRetryable as exc:
                raise ModelError(str(exc)) from exc
            except ModelError as exc:
                last_error = exc
                if yielded:
                    raise
                logger.warning("stream model %s failed pre-chunk: %s",
                               candidate, exc)
                continue
        raise ModelError(f"All models failed; last error: {last_error!r}")

    async def _stream_once(
        self, model: str, messages: list[dict], *,
        max_tokens: int | None, temperature: float | None,
    ) -> AsyncIterator[dict]:
        effective_max = max_tokens or self.config.max_tokens
        prompt_estimate = _estimate_messages_tokens(messages)
        reserved = prompt_estimate + effective_max
        request_id = self._reserve(reserved)
        body: dict[str, Any] = {
            "model": model, "messages": messages,
            "max_tokens": effective_max, "stream": True,
            "stream_options": {"include_usage": True},
        }
        if temperature is not None:
            body["temperature"] = temperature
        finish = None
        completion_text = []
        usage: dict = {}
        settled = False
        try:
            async with self._client.stream(
                    "POST", "/chat/completions", json=body,
                    headers={"Authorization":
                             f"Bearer {self.secrets.get_api_key()}"}) as resp:
                if resp.status_code == 429:
                    await resp.aread()
                    self._settle(request_id, model, False, reserved,
                                 prompt_estimate, prompt_estimate, 0, True)
                    settled = True
                    raise ModelError(f"model {model} rate limited (429)")
                if resp.status_code >= 400:
                    await resp.aread()
                    self._settle(request_id, model, False, reserved,
                                 prompt_estimate, prompt_estimate, 0, True)
                    settled = True
                    if 400 <= resp.status_code < 500 and resp.status_code != 408:
                        raise _NonRetryable(
                            f"model {model} HTTP {resp.status_code} (not retryable)")
                    raise ModelError(f"model {model} HTTP {resp.status_code}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        completion_text.append(delta)
                        yield {"delta": delta}
                    if choices[0].get("finish_reason"):
                        finish = choices[0]["finish_reason"]
        except httpx.HTTPError as exc:
            if not settled:
                self._settle(request_id, model, False, reserved,
                             prompt_estimate, prompt_estimate, 0, True)
            raise ModelError(f"model {model} transport error: {exc}") from exc
        prompt_tokens = _safe_int(usage.get("prompt_tokens"))
        completion_tokens = _safe_int(usage.get("completion_tokens"))
        if prompt_tokens is None and completion_tokens is None:
            prompt_tokens = prompt_estimate
            completion_tokens = estimate_tokens("".join(completion_text))
            estimated = True
        else:
            prompt_tokens = prompt_tokens or 0
            completion_tokens = completion_tokens or 0
            estimated = False
        total = _safe_int(usage.get("total_tokens"))
        if total is None:
            total = prompt_tokens + completion_tokens
        self._settle(request_id, model, True, reserved, total,
                     prompt_tokens, completion_tokens, estimated)
        yield {"finish": finish}


class _RateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"rate limited, retry after {retry_after}s")
        self.retry_after = retry_after


class _NonRetryable(Exception):
    pass


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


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
