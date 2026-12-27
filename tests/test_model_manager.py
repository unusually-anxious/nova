from __future__ import annotations

import json

import httpx
import pytest

from nova.config import AgentConfig
from nova.credentials import SecretStore
from nova.core.model_manager import (
    BudgetExceeded, MissingCredential, ModelError, ModelManager,
)
from nova.db import Database


def _resp(content: str, model: str = "GLM-5.3-Flash", pt: int = 10, ct: int = 5):
    return {
        "choices": [{"message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct},
        "model": model,
    }


def _transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def _mgr(handler, config: AgentConfig | None = None) -> ModelManager:
    cfg = config or AgentConfig()
    db = Database()
    secrets = SecretStore("config/secrets.json")
    secrets.secrets_path.parent.mkdir(parents=True, exist_ok=True)
    secrets.secrets_path.write_text('{"api_key": "test-key"}')
    return ModelManager(cfg, db, secrets, transport=_transport(handler))


@pytest.mark.asyncio
async def test_basic_inference_and_usage_log(tmp_ws):
    seen_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_resp("Hello!"))

    db = Database()
    mgr = _mgr(handler)
    result = await mgr.chat([{"role": "user", "content": "hi"}])
    assert result["content"] == "Hello!"
    assert result["model"] == "GLM-5.3-Flash"  # provider-reported name
    assert seen_bodies[0]["model"] == "DeepSeek-V4.1-Flash"  # primary
    assert seen_bodies[0]["max_tokens"] == 1500  # config default
    row = mgr.db.query_one("SELECT * FROM usage_log")
    assert row["ok"] == 1 and row["prompt_tokens"] == 10 and row["completion_tokens"] == 5
    db.close()


@pytest.mark.asyncio
async def test_missing_credentials(tmp_ws):
    db = Database()
    secrets = SecretStore("config/secrets.json")
    mgr = ModelManager(AgentConfig(), db, secrets, transport=_transport(
        lambda req: httpx.Response(200, json=_resp("x"))))
    with pytest.raises(MissingCredential):
        await mgr.chat([{"role": "user", "content": "hi"}])
    db.close()


@pytest.mark.asyncio
async def test_429_retries_same_model(tmp_ws):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json=_resp("ok after retry"))

    mgr = _mgr(handler)
    result = await mgr.chat([{"role": "user", "content": "hi"}])
    assert result["content"] == "ok after retry"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_429_twice_falls_back(tmp_ws):
    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "DeepSeek-V4.1-Flash":
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json=_resp("from fallback", model="GLM-5.3-Flash"))

    mgr = _mgr(handler)
    result = await mgr.chat([{"role": "user", "content": "hi"}])
    assert result["content"] == "from fallback"
    assert result["model"] == "GLM-5.3-Flash"


@pytest.mark.asyncio
async def test_401_does_not_fall_back(tmp_ws):
    # v1.1 (M16): auth errors must not be masked by fallback.
    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "DeepSeek-V4.1-Flash":
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(200, json=_resp("fb", model="GLM-5.3-Flash"))

    mgr = _mgr(handler)
    with pytest.raises(ModelError):
        await mgr.chat([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_network_error_falls_back(tmp_ws):
    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "DeepSeek-V4.1-Flash":
            raise httpx.ConnectError("down")
        return httpx.Response(200, json=_resp("fb"))

    mgr = _mgr(handler)
    result = await mgr.chat([{"role": "user", "content": "hi"}])
    assert result["content"] == "fb"


@pytest.mark.asyncio
async def test_both_models_fail(tmp_ws):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    mgr = _mgr(handler)
    with pytest.raises(ModelError):
        await mgr.chat([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_daily_budget_blocks(tmp_ws):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_resp("ok"))

    cfg = AgentConfig(daily_model_calls=2)
    mgr = _mgr(handler, cfg)
    await mgr.chat([{"role": "user", "content": "1"}])
    await mgr.chat([{"role": "user", "content": "2"}])
    with pytest.raises(BudgetExceeded):
        await mgr.chat([{"role": "user", "content": "3"}])


@pytest.mark.asyncio
async def test_tool_call_passthrough(tmp_ws):
    tool_call = {
        "id": "call_1", "type": "function",
        "function": {"name": "note_write", "arguments": '{"title": "t"}'},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["tools"][0]["function"]["name"] == "get_time"
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "",
                                     "tool_calls": [tool_call]},
                         "finish_reason": "tool_calls"}],
            "usage": {}, "model": "GLM-5.3-Flash",
        })

    mgr = _mgr(handler)
    result = await mgr.chat(
        [{"role": "user", "content": "what time is it?"}],
        tools=[{"type": "function",
                "function": {"name": "get_time", "parameters": {"type": "object"}}}],
    )
    assert result["tool_calls"][0]["function"]["name"] == "note_write"
    assert result["finish"] == "tool_calls"


@pytest.mark.asyncio
async def test_streaming(tmp_ws):
    sse = (
        'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=sse)

    mgr = _mgr(handler)
    chunks = []
    async for chunk in mgr.stream_chat([{"role": "user", "content": "hi"}]):
        chunks.append(chunk)
    assert "".join(c["delta"] for c in chunks if "delta" in c) == "Hello"
    assert chunks[-1]["finish"] == "stop"
    assert chunks[-1]["model"]
    assert "usage" in chunks[-1]
