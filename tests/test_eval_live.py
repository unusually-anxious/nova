"""Phase 8 live evaluation suite: opt-in, hard cap, accounting (mocked).

No test here touches the network or a real model: every backend is a
scripted fake, and the surrogate backend is exercised only through its
pure response parser.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from nova.coding.benchmarks_phase3 import PHASE3_BENCHMARKS
from nova.coding.eval_live import (
    MAX_CALL_CAP, CallCapExceeded, CappedBackend, LiveOptInError,
    SurrogateTokenLabBackend, require_opt_in, run_live_suite,
    summarize_records)


def run(coro):
    return asyncio.run(coro)


class FakeBackend:
    """Scripted backend: queued contents (or exceptions), fixed usage."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        self.calls.append({"role": role, "model": model,
                           "max_tokens": max_tokens})
        if not self.replies:
            raise RuntimeError("script exhausted")
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return {"content": item, "model": model or "fake-model",
                "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                          "reasoning_tokens": 10, "total_tokens": 150,
                          "cost": 0.001},
                "cost_usd": 0.001, "finish_reason": "stop"}


# -- opt-in guard -----------------------------------------------------------

def test_require_opt_in():
    with pytest.raises(LiveOptInError):
        require_opt_in({})
    with pytest.raises(LiveOptInError):
        require_opt_in({"NOVA_EVAL_LIVE": "yes"})
    require_opt_in({"NOVA_EVAL_LIVE": "1"})  # no raise


def test_suite_refuses_without_opt_in_and_never_calls_backend(tmp_path):
    backend = FakeBackend(["{}"])
    with pytest.raises(LiveOptInError):
        run(run_live_suite(backend, env={}, work_root=tmp_path))
    assert backend.calls == []


# -- hard cap ---------------------------------------------------------------

def test_capped_backend_enforces_cap_counting_errors():
    backend = FakeBackend([RuntimeError("boom"), "ok", "never reached"])
    capped = CappedBackend(backend, cap=2)
    with pytest.raises(RuntimeError, match="boom"):
        run(capped.chat([{"role": "user", "content": "x"}]))
    assert run(capped.chat([{"role": "user", "content": "x"}]))[
        "content"] == "ok"
    # Third attempt is refused before touching the inner backend.
    with pytest.raises(CallCapExceeded):
        run(capped.chat([{"role": "user", "content": "x"}]))
    assert len(backend.calls) == 2
    assert capped.attempts == 2 and capped.refused == 1
    assert capped.remaining == 0
    totals = summarize_records(capped.records)
    assert totals["calls"] == 2 and totals["errors"] == 1
    assert totals["total_tokens"] == 150  # only the successful call
    assert totals["cost_usd"] == pytest.approx(0.001)


def test_cap_above_hard_maximum_refused():
    with pytest.raises(ValueError):
        CappedBackend(FakeBackend([]), cap=MAX_CALL_CAP + 1)
    with pytest.raises(ValueError):
        CappedBackend(FakeBackend([]), cap=0)


def test_accounting_sums_tokens_cost_latency():
    records = [
        {"usage": {"prompt_tokens": 10, "completion_tokens": 5,
                   "reasoning_tokens": 2, "total_tokens": 15},
         "cost_usd": 0.002, "latency_s": 1.5, "error": None},
        {"usage": {}, "cost_usd": None, "latency_s": 0.5,
         "error": "RuntimeError: x"},
        {"usage": {"prompt_tokens": 1, "completion_tokens": 1,
                   "total_tokens": 2},
         "cost_usd": 0.0005, "latency_s": 2.0, "error": None},
    ]
    totals = summarize_records(records)
    assert totals["calls"] == 3 and totals["errors"] == 1
    assert totals["prompt_tokens"] == 11
    assert totals["completion_tokens"] == 6
    assert totals["reasoning_tokens"] == 2
    assert totals["total_tokens"] == 17
    assert totals["cost_usd"] == pytest.approx(0.0025)
    assert totals["model_latency_s"] == pytest.approx(4.0)


# -- surrogate response parsing (no network) --------------------------------

def test_surrogate_parse_response_ok_and_error():
    parsed = SurrogateTokenLabBackend.parse_response(200, {
        "model": "DeepSeek-V4.1-Flash",
        "choices": [{"message": {"content": "{}"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                  "total_tokens": 5, "cost": 0.0001}})
    assert parsed["content"] == "{}"
    assert parsed["cost_usd"] == pytest.approx(0.0001)
    assert parsed["finish_reason"] == "stop"
    with pytest.raises(RuntimeError, match="HTTP 404"):
        SurrogateTokenLabBackend.parse_response(
            404, {"error": {"code": "model_not_found"}})


# -- end-to-end mocked suite --------------------------------------------------

def test_mocked_suite_task_with_challenge_accounting(tmp_path):
    benchmark = PHASE3_BENCHMARKS[0]
    assert benchmark.id == "phase3-small-bug-fix"
    plan = benchmark.scripted_replies[0]
    challenge_reply = json.dumps({"tests": []})
    backend = FakeBackend([plan, challenge_reply])
    report = run(run_live_suite(
        backend, tasks=[benchmark], env={"NOVA_EVAL_LIVE": "1"},
        work_root=tmp_path / "work"))
    assert report["totals"]["attempts"] == 2
    assert report["totals"]["cap"] == MAX_CALL_CAP
    assert report["totals"]["total_tokens"] == 300
    assert report["totals"]["cost_usd"] == pytest.approx(0.002)
    task = report["tasks"][0]
    assert task["outcome"] == "done", task
    assert task["grade_passed"] is True
    assert task["verifier_verdict"] == "pass"
    assert task["challenge_review"] is True
    assert task["challenge"] is not None
    assert task["calls"] == 2
    # Structured plan routed to DeepSeek, challenge review to GLM.
    assert backend.calls[0]["model"] == "DeepSeek-V4.1-Flash"
    assert backend.calls[1]["model"] == "GLM-5.3-Flash"
    assert backend.calls[1]["role"] == "review"


def test_mocked_suite_cap_exhaustion_skips_remaining_tasks(tmp_path):
    # Cap of 1: first task consumes it (plan only, no challenge),
    # second task is recorded as skipped, never attempted.
    benchmarks = list(PHASE3_BENCHMARKS[:2])
    backend = FakeBackend([benchmarks[0].scripted_replies[0]])
    report = run(run_live_suite(
        backend, cap=1, tasks=benchmarks, challenge_task_id=None,
        env={"NOVA_EVAL_LIVE": "1"}, work_root=tmp_path / "work"))
    assert report["totals"]["attempts"] == 1
    assert len(backend.calls) == 1
    assert report["tasks"][1]["outcome"] == "skipped_call_cap_exhausted"
    assert report["tasks"][1]["calls"] == 0
