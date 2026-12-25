"""v1.1.1 stabilization regressions: model budgets (workstream A).

Covers audit A1/B8. Mocked transports and temp DBs only.
"""
from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest

from nova.config import AgentConfig
from nova.credentials import SecretStore
from nova.core.model_manager import (
    BudgetExceeded, InvalidModelRequest, ModelError, ModelManager,
)
from nova.db import Database


def _ok(pt=10, ct=5, total=None, content="hi"):
    usage = {"prompt_tokens": pt, "completion_tokens": ct}
    if total is not None:
        usage["total_tokens"] = total
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content},
                     "finish_reason": "stop"}],
        "usage": usage, "model": "m"})


def _mgr(handler, tmp_ws, db=None, **budget):
    cfg = AgentConfig()
    for key, value in budget.items():
        setattr(cfg, key, value)
    secrets = SecretStore(tmp_ws / "config" / "secrets.json")
    secrets.secrets_path.parent.mkdir(parents=True, exist_ok=True)
    secrets.secrets_path.write_text('{"api_key": "test-key"}')
    return ModelManager(cfg, db or Database(), secrets,
                        transport=httpx.MockTransport(handler))


# -- A1: atomic reservations ---------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_successful_budget_reserved(tmp_ws):
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        await asyncio.sleep(0.05)
        return _ok()

    mgr = _mgr(handler, tmp_ws, daily_model_requests=100,
               daily_successful_model_calls=1, daily_token_budget=10_000_000)
    results = await asyncio.gather(
        *[mgr.chat([{"role": "user", "content": "hi"}], max_tokens=100)
          for _ in range(5)], return_exceptions=True)
    assert sum(1 for r in results if isinstance(r, dict)) == 1
    assert sum(1 for r in results if isinstance(r, BudgetExceeded)) == 4
    assert calls["n"] == 1  # losers never reach HTTP
    summary = mgr.usage_summary()
    assert summary["successful_requests"] == 1
    assert summary["total_requests"] == 1
    assert summary["reserved_successful_requests"] == 0
    assert len(mgr.db.query("SELECT * FROM usage_log")) == 1


def test_concurrent_budget_threads_separate_connections(tmp_ws):
    db_path = str(tmp_ws / "nova.db")
    calls = {"n": 0}
    lock = threading.Lock()

    def handler(request):
        with lock:
            calls["n"] += 1
        time.sleep(0.1)
        return _ok()

    managers = []
    for _ in range(5):
        managers.append(_mgr(handler, tmp_ws, db=Database(db_path),
                             daily_model_requests=100,
                             daily_successful_model_calls=1,
                             daily_token_budget=10_000_000))
    outcomes = []

    def worker(mgr):
        try:
            outcomes.append(asyncio.run(mgr.chat(
                [{"role": "user", "content": "hi"}], max_tokens=100)))
        except Exception as exc:  # noqa: BLE001
            outcomes.append(exc)

    threads = [threading.Thread(target=worker, args=(m,)) for m in managers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert calls["n"] == 1
    assert sum(1 for o in outcomes if isinstance(o, dict)) == 1
    assert sum(1 for o in outcomes if isinstance(o, BudgetExceeded)) == 4
    assert managers[0].usage_summary()["successful_requests"] == 1
    for m in managers:
        m.db.close()


@pytest.mark.asyncio
async def test_provider_usage_overage_capped_and_recorded(tmp_ws):
    mgr = _mgr(lambda r: _ok(pt=999_999, ct=999_999, total=1_999_998), tmp_ws,
               daily_model_requests=100, daily_successful_model_calls=100,
               daily_token_budget=100_000)
    result = await mgr.chat([{"role": "user", "content": "hi"}],
                            max_tokens=100)
    assert result["content"] == "hi"  # already paid for; not discarded
    assert result["budget_overage"]["actual_tokens"] == 1_999_998
    assert result["budget_overage"]["token_overage"] == 1_899_998
    summary = mgr.usage_summary()
    assert summary["total_tokens"] == 100_000  # accounted capped at budget
    assert summary["token_overage"] == 1_899_998  # excess explicit, not hidden
    row = mgr.db.query_one("SELECT * FROM usage_log")
    assert row["total_tokens"] == 1_999_998  # raw provider numbers kept
    assert mgr.db.query(
        "SELECT * FROM decision_log WHERE action='model_budget_overage'")
    with pytest.raises(BudgetExceeded):
        await mgr.chat([{"role": "user", "content": "hi"}], max_tokens=100)


@pytest.mark.asyncio
async def test_inconsistent_total_tokens_not_undercounted(tmp_ws):
    mgr = _mgr(lambda r: _ok(pt=5000, ct=5000, total=1), tmp_ws,
               daily_token_budget=10_000_000)
    await mgr.chat([{"role": "user", "content": "hi"}], max_tokens=100)
    assert mgr.usage_summary()["total_tokens"] == 10_000


@pytest.mark.asyncio
async def test_negative_or_invalid_max_tokens_mints_nothing(tmp_ws):
    mgr = _mgr(lambda r: _ok(), tmp_ws, daily_token_budget=1000)
    await mgr.chat([{"role": "user", "content": "hi"}], max_tokens=100)
    before = mgr.usage_summary()
    for bad in (-100_000, -1, 0, 1.5, True, "100"):
        with pytest.raises(InvalidModelRequest):
            await mgr.chat([{"role": "user", "content": "hi"}],
                           max_tokens=bad)
        with pytest.raises(InvalidModelRequest):
            async for _ in mgr.stream_chat(
                    [{"role": "user", "content": "hi"}], max_tokens=bad):
                pass
    after = mgr.usage_summary()
    assert after["total_tokens"] == before["total_tokens"]
    assert after["total_requests"] == before["total_requests"]
    assert len(mgr.db.query("SELECT * FROM usage_log")) == 1


@pytest.mark.asyncio
async def test_failed_attempt_releases_success_slot(tmp_ws):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": "boom"})
        return _ok()

    mgr = _mgr(handler, tmp_ws, daily_model_requests=100,
               daily_successful_model_calls=1, daily_token_budget=10_000_000)
    # Primary fails, fallback succeeds within the same chat() call: the
    # failed attempt must release its success slot for the fallback.
    result = await mgr.chat([{"role": "user", "content": "hi"}],
                            max_tokens=100)
    assert result["content"] == "hi"
    summary = mgr.usage_summary()
    assert summary["successful_requests"] == 1
    assert summary["total_requests"] == 2
    assert summary["reserved_successful_requests"] == 0


# -- B8: malformed payloads / cancellation settlement --------------------------

@pytest.mark.parametrize("payload", [
    [1, 2],
    {"choices": ["x"]},
    {"choices": [{"message": {"content": "hi"}}], "usage": "oops"},
    {"choices": [{"message": {"content": 42}}], "usage": {}},
    {"choices": [{"message": {"content": "hi", "tool_calls": "x"}}]},
    {"choices": "nope"},
])
@pytest.mark.asyncio
async def test_malformed_payload_graceful_and_settled(tmp_ws, payload):
    mgr = _mgr(lambda r: httpx.Response(200, json=payload), tmp_ws,
               daily_model_requests=100, daily_successful_model_calls=100,
               daily_token_budget=10_000)
    with pytest.raises(ModelError):
        await mgr.chat([{"role": "user", "content": "hi"}],
                       model="GLM-5.3-Flash", max_tokens=1000)
    rows = mgr.db.query("SELECT * FROM usage_log")
    # Explicit model falls back (GLM -> primary DeepSeek); both
    # malformed attempts settle exactly once, neither leaks.
    assert len(rows) == 2 and all(r["ok"] == 0 for r in rows)
    summary = mgr.usage_summary()
    assert summary["successful_requests"] == 0
    assert summary["reserved_successful_requests"] == 0
    # Reservation released: only the prompt estimate remains accounted,
    # not the full prompt+max_tokens reservation.
    assert summary["total_tokens"] < 1000


@pytest.mark.asyncio
async def test_content_parts_normalized(tmp_ws):
    payload = {"choices": [{"message": {"content": [
        {"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]},
        "finish_reason": "stop"}], "usage": {"prompt_tokens": 3,
                                             "completion_tokens": 2}}
    mgr = _mgr(lambda r: httpx.Response(200, json=payload), tmp_ws)
    result = await mgr.chat([{"role": "user", "content": "hi"}],
                            max_tokens=100)
    assert result["content"] == "Hello"


@pytest.mark.asyncio
async def test_cancelled_chat_settles_reservation(tmp_ws):
    async def handler(request):
        await asyncio.sleep(10)
        return _ok()

    mgr = _mgr(handler, tmp_ws, daily_token_budget=100_000)
    task = asyncio.create_task(mgr.chat(
        [{"role": "user", "content": "hi"}], max_tokens=1000))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    rows = mgr.db.query("SELECT * FROM usage_log")
    assert len(rows) == 1 and rows[0]["ok"] == 0
    summary = mgr.usage_summary()
    assert summary["successful_requests"] == 0
    assert summary["reserved_successful_requests"] == 0
    assert summary["total_tokens"] < 1000  # full reservation did not leak


@pytest.mark.asyncio
async def test_abandoned_stream_settles_reservation(tmp_ws):
    body = ('data: {"choices": [{"delta": {"content": "hello"}}]}\n\n'
            'data: {"choices": [{"delta": {"content": " world"},'
            '"finish_reason": "stop"}],'
            '"usage": {"prompt_tokens": 10, "completion_tokens": 5}}\n\n'
            'data: [DONE]\n\n')
    mgr = _mgr(lambda r: httpx.Response(
        200, text=body, headers={"content-type": "text/event-stream"}),
        tmp_ws, daily_token_budget=100_000)
    gen = mgr.stream_chat([{"role": "user", "content": "hi"}],
                          max_tokens=1000)
    first = await gen.__anext__()
    assert first == {"delta": "hello"}
    await gen.aclose()  # consumer abandons mid-stream
    rows = mgr.db.query("SELECT * FROM usage_log")
    assert len(rows) == 1 and rows[0]["ok"] == 0
    summary = mgr.usage_summary()
    assert summary["reserved_successful_requests"] == 0
    assert summary["total_tokens"] < 1000


@pytest.mark.asyncio
async def test_malformed_stream_chunk_settles(tmp_ws):
    body = 'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [1,2]\n\n'
    mgr = _mgr(lambda r: httpx.Response(
        200, text=body, headers={"content-type": "text/event-stream"}),
        tmp_ws, daily_token_budget=100_000)
    with pytest.raises(ModelError):
        async for _ in mgr.stream_chat(
                [{"role": "user", "content": "hi"}],
                model="GLM-5.3-Flash", max_tokens=1000):
            pass
    rows = mgr.db.query("SELECT * FROM usage_log")
    assert len(rows) == 1 and rows[0]["ok"] == 0
    assert mgr.usage_summary()["reserved_successful_requests"] == 0


@pytest.mark.asyncio
async def test_stream_overage_capped_and_surfaced(tmp_ws):
    body = ('data: {"choices": [{"delta": {"content": "hi"},'
            '"finish_reason": "stop"}],'
            '"usage": {"prompt_tokens": 50000, "completion_tokens": 50000}}\n\n'
            'data: [DONE]\n\n')
    mgr = _mgr(lambda r: httpx.Response(
        200, text=body, headers={"content-type": "text/event-stream"}),
        tmp_ws, daily_token_budget=1000)
    chunks = [c async for c in mgr.stream_chat(
        [{"role": "user", "content": "hi"}], max_tokens=100)]
    assert chunks[-1]["finish"] == "stop"
    assert chunks[-1]["budget_overage"]["token_overage"] == 99_000
    summary = mgr.usage_summary()
    assert summary["total_tokens"] == 1000
    assert summary["token_overage"] == 99_000
    assert summary["successful_requests"] == 1


def test_settle_is_idempotent_and_log_usage_capped(tmp_ws):
    mgr = _mgr(lambda r: _ok(), tmp_ws, daily_model_requests=1,
               daily_successful_model_calls=1, daily_token_budget=100)
    request_id = mgr._reserve(50)
    mgr._settle(request_id, "m", True, 50, 40, 30, 10, False)
    mgr._settle(request_id, "m", True, 50, 40, 30, 10, False)  # duplicate
    summary = mgr.usage_summary()
    assert summary["successful_requests"] == 1
    assert summary["total_tokens"] == 40
    assert len(mgr.db.query("SELECT * FROM usage_log")) == 1
    # Direct log past every budget: accounted caps hold, overage explicit.
    mgr._log_usage("m", True, {"prompt_tokens": 500, "completion_tokens": 500})
    summary = mgr.usage_summary()
    assert summary["total_requests"] == 1
    assert summary["successful_requests"] == 1
    assert summary["total_tokens"] == 100
    assert summary["token_overage"] == 940
    assert summary["successful_overage"] == 1
    assert summary["total_request_overage"] == 1
    assert len(mgr.db.query("SELECT * FROM usage_log")) == 2


@pytest.mark.asyncio
async def test_cancelled_stream_settles_reservation(tmp_ws):
    async def handler(request):
        await asyncio.sleep(10)
        return httpx.Response(200, text="data: [DONE]\n\n")

    mgr = _mgr(handler, tmp_ws, daily_token_budget=100_000)

    async def consume():
        async for _ in mgr.stream_chat(
                [{"role": "user", "content": "hi"}], max_tokens=1000):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    rows = mgr.db.query("SELECT * FROM usage_log")
    assert len(rows) == 1 and rows[0]["ok"] == 0
    assert mgr.usage_summary()["reserved_successful_requests"] == 0
    assert mgr.usage_summary()["total_tokens"] < 1000
