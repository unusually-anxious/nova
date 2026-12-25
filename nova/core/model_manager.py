"""AMD Token Lab model access (OpenAI-compatible API).

Primary model GLM-5.3-Flash, fallback DeepSeek-V4.1-Flash. Handles rate-limit
retries (429 + Retry-After), daily call budgets, usage logging and streaming.
The transport is injectable for tests.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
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
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- budget ------------------------------------------------------------

    def _today_prefix(self) -> str:
        return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT")

    def calls_today(self) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM usage_log WHERE ok = 1 AND created_at >= ?",
            (self._today_prefix(),),
        )
        return int(row["n"]) if row else 0

    def _check_budget(self) -> None:
        if self.calls_today() >= self.config.daily_model_calls:
            raise BudgetExceeded(
                f"Daily model call budget reached ({self.config.daily_model_calls})"
            )

    def _log_usage(self, model: str, ok: bool, usage: dict | None) -> None:
        usage = usage or {}
        self.db.execute(
            "INSERT INTO usage_log(model, prompt_tokens, completion_tokens, ok, created_at) "
            "VALUES(?, ?, ?, ?, ?)",
            (
                model,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                1 if ok else 0,
                _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            ),
        )

    # -- chat ----------------------------------------------------------------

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
        self._check_budget()
        order = [model] if model else [self.config.primary_model, self.config.fallback_model]
        last_error: Exception | None = None
        for candidate in order:
            try:
                return await self._chat_once(
                    candidate, messages,
                    tools=tools, max_tokens=max_tokens,
                    temperature=temperature, response_format=response_format,
                )
            except _RateLimited as exc:
                logger.warning("model %s rate limited: %s", candidate, exc)
                await asyncio.sleep(min(exc.retry_after, 60))
                last_error = exc
                try:
                    return await self._chat_once(
                        candidate, messages,
                        tools=tools, max_tokens=max_tokens,
                        temperature=temperature, response_format=response_format,
                    )
                except Exception as exc2:  # noqa: BLE001 — any retry failure falls back
                    last_error = exc2
            except httpx.HTTPStatusError as exc:
                last_error = exc
                logger.warning("model %s HTTP %s", candidate, exc.response.status_code)
                self._log_usage(candidate, False, None)
            except httpx.HTTPError as exc:
                last_error = exc
                logger.warning("model %s transport error: %s", candidate, exc)
                self._log_usage(candidate, False, None)
        raise ModelError(f"All models failed; last error: {last_error!r}")

    async def _chat_once(
        self,
        model: str,
        messages: list[dict],
        *,
        tools: list[dict] | None,
        max_tokens: int | None,
        temperature: float | None,
        response_format: dict | None,
    ) -> dict[str, Any]:
        if not self.secrets.has_api_key():
            raise MissingCredential(
                "No AMD API key configured; chat is disabled until one is provided."
            )
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
        if response_format:
            body["response_format"] = response_format
        resp = await self._client.post(
            "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.secrets.get_api_key()}"},
        )
        if resp.status_code == 429:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            raise _RateLimited(retry_after)
        resp.raise_for_status()
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        self._log_usage(model, True, usage)
        return {
            "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls") or [],
            "finish": choice.get("finish_reason"),
            "usage": usage,
            "model": data.get("model", model),
        }

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[dict]:
        """Yield {'delta': str} chunks; final chunk carries {'finish': str}."""
        self._check_budget()
        if not self.secrets.has_api_key():
            raise MissingCredential("No AMD API key configured; chat is disabled.")
        chosen = model or self.config.primary_model
        body = {
            "model": chosen,
            "messages": messages,
            "max_tokens": max_tokens or self.config.max_tokens,
            "stream": True,
        }
        if temperature is not None:
            body["temperature"] = temperature
        resp = await self._client.post(
            "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.secrets.get_api_key()}"},
        )
        resp.raise_for_status()
        finish = None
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
            choices = chunk.get("choices") or [{}]
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield {"delta": delta}
            if choices[0].get("finish_reason"):
                finish = choices[0]["finish_reason"]
        self._log_usage(chosen, True, None)
        yield {"finish": finish}


class _RateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"rate limited, retry after {retry_after}s")
        self.retry_after = retry_after


def _parse_retry_after(value: str | None) -> float:
    try:
        return max(0.0, float(value)) if value else 1.0
    except ValueError:
        return 1.0
