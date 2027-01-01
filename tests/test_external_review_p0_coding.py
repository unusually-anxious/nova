"""Regression tests for external-review P0/P1 fixes.

Covers: CI isolation, shadow-routing privacy fail-closed, fallback
hard-constraint re-check, stale verify-first intent, verdict_hash
finalization, Windows killpg guards, routing-tools permission seeding
+ anti-self-grading, dashboard recursive redaction + emergency-stop
guards + test-host gating, frontend candidate_content/SSE ack, budget
seeding on resume, verifier off the event loop, router-override race.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from nova.coding.jobs import JobStore
from nova.coding.loop import CodingLoop
from nova.coding.model_client import (
    BudgetLedger, JobBudget, StructuredModelClient)
from nova.coding.policy import ApprovalPolicy
from nova.coding.routing import (
    AdaptiveRouter, ModelCandidate, PerformanceLedger, RoutingConfig,
    RoutingError)
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceBackend, InferenceRouter,
    InferenceUnavailable, ModelAssignment)

CALC_BUGGY = "def subtract_numbers(a, b):\n    return a + b\n"
TEST_CALC = ("from calc import subtract_numbers\n\n\n"
             "def test_subtract():\n    assert subtract_numbers(5, 3) == 2\n")
PLAN_FIX = json.dumps({"plan": {
    "summary": "fix subtract", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "fix return",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return a - b"}}]}})
COLD_A = {t: "model-a" for t in
          ("planning", "coding", "debugging", "review", "structured",
           "lightweight")}


def _candidates(*, local_b=False):
    return [
        ModelCandidate(provider="p", model="model-a", version="v-a",
                       structured_reliable=True,
                       est_cost_per_call_usd=0.001),
        ModelCandidate(provider="p", model="model-b", version="v-b",
                       location="local" if local_b else "cloud",
                       structured_reliable=True,
                       est_cost_per_call_usd=0.001),
    ]


def _make_env(tmp_path, *, backend=None, config=None, cands=None,
              budget=None):
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "calc.py").write_text(CALC_BUGGY, encoding="utf-8")
    (repo / "test_calc.py").write_text(TEST_CALC, encoding="utf-8")
    if backend is None:
        backend = FakeInferenceBackend(replies=[PLAN_FIX],
                                       default_reply=None)
    client = StructuredModelClient(
        backend, budget=budget or JobBudget(),
        routing={"planning": "model-a", "debugging": "model-a"})
    ledger = router = None
    if config is not None:
        ledger = PerformanceLedger(tmp_path / "ledger.db")
        router = AdaptiveRouter(ledger, cands or _candidates(), config)
    store = JobStore(tmp_path / "jobs.db")
    loop = CodingLoop(
        store, client,
        policy=ApprovalPolicy(trusted_projects=("proj",)),
        state_root=tmp_path / "state",
        performance_ledger=ledger, adaptive_router=router)
    return loop, store, backend, repo, ledger


def _run(loop, repo, **kw):
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj", **kw)
    return asyncio.run(loop.run(job.id))


def _config(**over):
    kw = dict(min_samples=5, exploration_cap=0.0, cold_start=COLD_A)
    kw.update(over)
    return RoutingConfig(**kw)


# -- CI isolation ------------------------------------------------------

def test_conftest_isolates_coding_state(tmp_path):
    root = os.environ["NOVA_CODING_STATE_ROOT"]
    xdg = os.environ["XDG_STATE_HOME"]
    assert "nova-state" in root and "nova-state" in xdg
    assert str(Path.home()) not in root


def test_pyproject_metadata_mit_license_choice():
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert 'requires-python = ">=3.10"' in text
    assert 'license = { text = "MIT" }' in text
    license_text = (Path(__file__).parent.parent / "LICENSE").read_text()
    assert license_text.startswith("MIT License")
    assert "Copyright (c) 2026 Kaitlyn Chavez" in license_text
    assert "[tool.ruff]" in text and "[tool.mypy]" in text
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert "faulthandler_timeout = 120" in pyproject
    assert not (Path(__file__).parent.parent / "pytest.ini").exists()


# -- shadow routing / fallback hard constraints ------------------------

@pytest.mark.parametrize("privacy", ["local_only", "personal",
                                     "secrets_adjacent"])
def test_shadow_routing_refusal_fails_closed_for_privacy(tmp_path, privacy):
    loop, store, backend, repo, ledger = _make_env(
        tmp_path, config=_config(mode="shadow"))
    done = _run(loop, repo, privacy_class=privacy)
    assert done.state in ("failed", "escalated")
    assert "routing refused" in (done.error or "")
    assert backend.calls == []  # payload never reached cloud model
    store.close(); ledger.close()


def test_shadow_eligible_local_but_configured_cloud_fails_closed(tmp_path):
    # A local candidate is eligible, but shadow would execute the
    # configured cloud model: must fail closed, not leak.
    loop, store, backend, repo, ledger = _make_env(
        tmp_path, config=_config(mode="shadow"),
        cands=_candidates(local_b=True))
    done = _run(loop, repo, privacy_class="local_only")
    assert done.state in ("failed", "escalated")
    assert backend.calls == []
    store.close(); ledger.close()


def test_shadow_standard_budget_refusal_still_proceeds(tmp_path):
    # Shadow log-and-proceed is preserved for non-privacy refusals
    # where the configured model itself is eligible.
    loop, store, backend, repo, ledger = _make_env(
        tmp_path, config=_config(mode="shadow",
                                 max_cost_per_job_usd=0.0005))
    done = _run(loop, repo)
    assert done.state == "done", done.error
    assert backend.calls
    store.close(); ledger.close()


class _FlakyB:
    def __init__(self):
        self.calls = []

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kw):
        self.calls.append(model)
        if model == "model-b":
            raise InferenceUnavailable("local model down")
        return {"content": PLAN_FIX, "model": model,
                "usage": {"total_tokens": 10}, "cost_usd": 0.001}


def test_fallback_to_cloud_refused_for_personal(tmp_path):
    backend = _FlakyB()
    cold_b = {t: "model-b" for t in COLD_A}
    loop, store, _b, repo, ledger = _make_env(
        tmp_path, backend=backend,
        config=_config(mode="active",
                       active_task_types=frozenset({"planning"}),
                       cold_start=cold_b),
        cands=_candidates(local_b=True))
    done = _run(loop, repo, privacy_class="personal")
    assert done.state in ("failed", "escalated")
    assert backend.calls == ["model-b"]  # no cloud fallback retry
    decisions = done.checkpoint.get("routing_decisions") or []
    assert any("fallback refused" in (d.get("error") or "")
               for d in decisions)
    store.close(); ledger.close()


# -- stale verify-first cache ------------------------------------------

def test_recovery_test_intent_unique_per_epoch(tmp_path):
    loop, store, backend, repo, _l = _make_env(tmp_path)
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    intents = []

    class FakeRegistry:
        async def execute(self, actor, tool, args, intent_id=None,
                          source=None):
            intents.append(intent_id)
            return {"state": "done", "duplicate": False,
                    "result": {"exit_code": 0, "passed": 1, "failed": 0}}

    for epoch in (0, 1, 2):
        checkpoint = {"iteration": 0, "test_intent_epoch": epoch,
                      "deadline_epoch": time.time() + 600}
        result = asyncio.run(loop._run_tests(FakeRegistry(), job,
                                             checkpoint))
        assert result["exit_code"] == 0
    assert len(set(intents)) == 3, intents
    store.close()


# -- verdict_hash --------------------------------------------------------

def test_verdict_hash_finalize_after_loop_mutation():
    from nova.coding.verification import (
        VERDICT_SCHEMA, finalize_verdict, validate_verdict_detailed)
    verdict = {
        "schema": VERDICT_SCHEMA, "verdict": "pass",
        "verifier_id": "v1", "created_at": "2026-01-01T00:00:00Z",
        "diff_hash": "abc", "workspace_fingerprint_before": "x",
        "workspace_fingerprint_after": "x", "source_unchanged": True,
        "clean_copy": True, "checks": [], "findings": [],
        "defects": [], "evidence": {}, "summary": "pass"}
    finalize_verdict(verdict)
    assert validate_verdict_detailed(verdict) == []
    # Loop-style mutation without re-finalizing reads as tampered.
    verdict["findings"].append({"severity": "high", "message": "x"})
    verdict["verdict"] = "needs_changes"
    verdict["challenge_report"] = {"defects": []}
    assert validate_verdict_detailed(verdict)
    finalize_verdict(verdict)
    assert validate_verdict_detailed(verdict) == []
    verdict["verdict"] = "pass"  # tamper after finalize
    assert validate_verdict_detailed(verdict)


# -- Windows killpg guards -----------------------------------------------

def _simulate_windows(monkeypatch):
    # Windows lacks killpg/getpgid (and SIGKILL, but deleting that
    # here would break POSIX subprocess.kill itself; on Windows
    # proc.kill() uses TerminateProcess and works).
    monkeypatch.delattr(os, "killpg", raising=False)
    monkeypatch.delattr(os, "getpgid", raising=False)


def test_runners_timeout_without_killpg(tmp_path, monkeypatch):
    from nova.coding.runners import Runners
    _simulate_windows(monkeypatch)
    ws = SimpleNamespace(root=tmp_path, state_dir=tmp_path)
    runners = Runners(ws)
    result = runners._run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout=0.3)
    assert result["timed_out"] is True


def test_challenge_timeout_without_killpg(tmp_path, monkeypatch):
    from nova.coding.challenge import _run_pytest
    _simulate_windows(monkeypatch)
    (tmp_path / "test_slow.py").write_text(
        "import time\ndef test_slow():\n    time.sleep(30)\n")
    result = _run_pytest(tmp_path, "test_slow.py", timeout_s=0.5)
    assert result["timed_out"] is True


# -- routing tools ---------------------------------------------------------

def _routing_registry(tmp_path):
    from nova.coding.routing import default_candidates
    from nova.coding.routing_tools import RoutingTools, register_routing_tools
    from nova.config import AgentConfig
    from nova.core.tools import ToolRegistry
    from nova.db import Database
    ledger = PerformanceLedger(tmp_path / "routing.db")
    router = AdaptiveRouter(ledger, default_candidates(), RoutingConfig())
    db = Database(tmp_path / "nova.db")
    registry = ToolRegistry(AgentConfig(), db)
    register_routing_tools(registry, router)
    return registry, db, ledger, RoutingTools(router)


def test_routing_tools_disabled_survives_reregister(tmp_path):
    from nova.coding.routing_tools import register_routing_tools
    registry, db, ledger, _tools = _routing_registry(tmp_path)
    assert registry.is_allowed("model_route_stats")
    registry.set_permission("model_route_stats", False)
    # Re-registration (restart) must not re-enable a user disable.
    from nova.coding.routing import AdaptiveRouter, default_candidates
    router2 = AdaptiveRouter(ledger, default_candidates(), RoutingConfig())
    register_routing_tools(registry, router2)
    assert not registry.is_allowed("model_route_stats")
    assert registry.is_allowed("model_route_explain")
    spec = registry.get("model_route_record_outcome")
    assert spec.risk_class == "sensitive"  # agent cannot self-grade
    db.close(); ledger.close()


def test_record_outcome_rejects_self_grading(tmp_path):
    registry, db, ledger, tools = _routing_registry(tmp_path)
    base = dict(provider="amd-tokenlab", model="DeepSeek-V4.1-Flash",
                version="tokenlab-2026-12", task_type="coding",
                success=True, grader="verifier")
    with pytest.raises(RoutingError, match="refused"):
        tools.record_outcome(**base, evidence_ref="fabricated")
    with pytest.raises(RoutingError, match="refused"):
        tools.record_outcome(**base, evidence_ref="job:jt",
                             decision_id="does-not-exist")
    decided = tools.decide(task_type="coding", job_id="jt")
    decision_id = decided["decision"]["decision_id"]
    with pytest.raises(RoutingError, match="refused"):
        tools.record_outcome(**base, evidence_ref="unrelated-evidence",
                             decision_id=decision_id)
    recorded = tools.record_outcome(**base, evidence_ref="job:jt",
                                    decision_id=decision_id)
    assert recorded["recorded"]
    with pytest.raises(RoutingError, match="refused"):
        tools.record_outcome(**base, evidence_ref="job:jt",
                             decision_id=decision_id)  # duplicate
    db.close(); ledger.close()


# -- dashboard -------------------------------------------------------------

def test_dashboard_recursive_redaction():
    from nova.dashboard import _redact_op
    op = {
        "args_json": json.dumps({
            "title": "t",
            "nested": {"api_key": "sekrit1",
                       "items": [{"password": "sekrit2"}, {"ok": 1}]}}),
        "outcome": json.dumps(
            {"result": {"token": "sekrit3", "value": "keep"}}),
    }
    redacted = _redact_op(op)
    blob = redacted["args_json"] + redacted["outcome"]
    for secret in ("sekrit1", "sekrit2", "sekrit3"):
        assert secret not in blob
    assert "keep" in redacted["outcome"]


def test_dashboard_test_hosts_only_under_env_flag(monkeypatch):
    from nova.dashboard import _allowed_hosts
    monkeypatch.delenv("NOVA_ALLOW_TEST_HOSTS", raising=False)
    assert "testserver" not in _allowed_hosts()
    monkeypatch.setenv("NOVA_ALLOW_TEST_HOSTS", "1")
    assert "testserver" in _allowed_hosts()


@pytest.fixture()
def dash_client(tmp_ws, monkeypatch):
    import nova.dashboard as dashboard_module
    from fastapi.testclient import TestClient
    from nova.credentials import SecretStore
    from nova.dashboard import AgentState, create_app
    token = "test-dashboard-token-123"
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        token, data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as client:
        client._token = token
        client._module = dashboard_module
        yield client


def _dash_login(client):
    resp = client.post("/api/login", json={"token": client._token})
    assert resp.status_code == 200, resp.text


def _dash_stepup(client, method, resource, params=None, ceiling=None):
    resp = client.post("/api/security/stepup", json={
        "token": client._token, "method": method, "resource": resource,
        "params": params or {}, "ceiling": ceiling})
    assert resp.status_code == 200, resp.text
    return {"X-Nova-Stepup": resp.json()["nonce"]}


def test_dashboard_emergency_stop_blocks_mutations(dash_client):
    client = dash_client
    _dash_login(client)
    # Step-up nonces first (auth runs before the emergency guard).
    h_settings = _dash_stepup(client, "PATCH", "/api/settings",
                              {"autonomy_level": 2}, ceiling=2)
    h_contra = _dash_stepup(
        client, "POST", "/api/memories/contradictions/1/resolve",
        {"accept": True})
    h_decline = _dash_stepup(client, "POST", "/api/operations/op1/decline")
    h_resolve = _dash_stepup(client, "POST", "/api/operations/op1/resolve",
                             {"resolution": "discard"})
    core = client._module._STATE.core
    core.db.set_setting("emergency_stop", "1")
    checks = [
        client.patch("/api/settings", headers=h_settings,
                     json={"autonomy_level": 2}),
        client.post("/api/memories/contradictions/1/resolve",
                    headers=h_contra, json={"accept": True}),
        client.post("/api/operations/op1/decline", headers=h_decline),
        client.post("/api/operations/op1/resolve", headers=h_resolve,
                    json={"resolution": "discard"}),
        client.post("/api/goals", json={"title": "x"}),
        client.post("/api/curiosity/topics", json={"topic": "tea"}),
        client.post("/api/curiosity/topics/tea/mute"),
        client.post("/api/curiosity/p1/react", json={"interested": True}),
        client.post("/api/reminders", json={
            "message": "m", "due_at": "2999-01-01T00:00:00Z"}),
        client.delete("/api/reminders/r1"),
        client.post("/api/reminders/fire-due"),
    ]
    assert [c.status_code for c in checks] == [403] * len(checks), \
        [c.text for c in checks]


def test_frontend_candidate_content_and_sse_ack():
    html = (Path(__file__).parent.parent / "nova" / "static"
            / "index.html").read_text(encoding="utf-8")
    assert "c.candidate_content" in html
    assert '"/api/notifications/"' in html and '"/ack"' in html
    assert "payload.delivery_id" in html


# -- budget reset on resume ------------------------------------------------

def test_budget_ledger_seed_prior_spend_fresh_only():
    ledger = BudgetLedger(JobBudget(max_calls=5))
    assert ledger.seed_prior_spend(calls=3, tokens=100, cost_usd=0.5)
    snap = ledger.snapshot()
    assert snap["calls"] == 3 and snap["tokens"] == 100
    assert snap["cost_usd"] == pytest.approx(0.5)
    # Second seed must not double-count.
    assert not ledger.seed_prior_spend(calls=3, tokens=100, cost_usd=0.5)
    assert ledger.snapshot()["calls"] == 3


def test_budget_caps_and_spend_survive_resume(tmp_path):
    # Persisted job cap is 1 call and 1 call already spent: a fresh
    # client on resume must refuse further model spend.
    loop, store, backend, repo, _l = _make_env(
        tmp_path, budget=JobBudget(max_calls=20))
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj",
                      budget=JobBudget(max_calls=1, max_tokens=60000,
                                       max_cost_usd=1.0,
                                       max_wall_seconds=1800))
    checkpoint = dict(job.checkpoint)
    checkpoint["stage"] = "planning"
    checkpoint["context"] = "ctx"
    checkpoint["budget_spend"] = {"calls": 1, "tokens": 10,
                                  "cost_usd": 0.001}
    store.update_checkpoint(job.id, checkpoint, merge=False)
    done = asyncio.run(loop.run(job.id))
    assert done.state in ("failed", "escalated")
    assert backend.calls == []
    assert "budget" in (done.error or "").lower()
    store.close()


# -- verifier off event loop ------------------------------------------------

def test_verifier_runs_off_event_loop(tmp_path, monkeypatch):
    import nova.coding.verification as verification
    from nova.coding.verification import VERDICT_SCHEMA

    class SlowVerifier:
        def __init__(self, *a, **kw):
            pass

        def verify(self, **kw):
            time.sleep(0.3)  # synchronous subprocess-style work
            return {"schema": VERDICT_SCHEMA, "verdict": "pass",
                    "verifier_id": "slow", "created_at": "t",
                    "diff_hash": "d",
                    "workspace_fingerprint_before": "x",
                    "workspace_fingerprint_after": "x",
                    "source_unchanged": True, "clean_copy": True,
                    "checks": [], "findings": [], "defects": [],
                    "evidence": {}, "summary": "pass"}

    monkeypatch.setattr(verification, "IndependentVerifier", SlowVerifier)
    loop, store, backend, repo, _l = _make_env(tmp_path)
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    coding = SimpleNamespace(
        git_diff=lambda: "",
        ledger=SimpleNamespace(record=lambda *a, **kw: "ev1"))
    ticks = 0

    async def run():
        nonlocal ticks

        async def ticker():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.02)

        task = asyncio.create_task(ticker())
        try:
            return await loop._verify(job, {}, coding)
        finally:
            task.cancel()

    verdict = asyncio.run(run())
    assert verdict["verdict"] == "pass"
    assert ticks >= 5, f"event loop blocked during verify (ticks={ticks})"
    from nova.coding.verification import validate_verdict_detailed
    assert validate_verdict_detailed(verdict) == []
    store.close()


# -- shared-router override race ---------------------------------------------

class _SlowBackend(InferenceBackend):
    def __init__(self):
        super().__init__("fake")
        self.seen = []

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kw):
        self.seen.append(model)
        await asyncio.sleep(0.05)
        return {"content": "ok", "model": model,
                "usage": {"total_tokens": 1}, "cost_usd": 0.0}


def test_concurrent_overrides_do_not_mutate_shared_router():
    async def run():
        backend = _SlowBackend()
        router = InferenceRouter()
        router.add_backend(backend)
        router.assign(ModelAssignment(role="planning", provider="fake",
                                      model="model-a",
                                      fallback_provider="fake",
                                      fallback_model="model-a"))
        client1 = StructuredModelClient(
            router, budget=JobBudget(), est_cost_per_call_usd=0.001)
        client2 = StructuredModelClient(
            router, budget=JobBudget(), est_cost_per_call_usd=0.001)
        msgs = [{"role": "user", "content": "hi"}]
        r1, r2, r3 = await asyncio.gather(
            client1.call_text("planning", msgs, model_override="model-b",
                              provider_override="fake"),
            client2.call_text("planning", msgs, model_override="model-c",
                              provider_override="fake"),
            client1.call_text("planning", msgs))
        return router, backend, r1, r2, r3

    router, backend, r1, r2, r3 = asyncio.run(run())
    assert r1["model"] == "model-b"
    assert r2["model"] == "model-c"
    assert r3["model"] == "model-a"  # non-override unaffected
    assert router.assignments["planning"].model == "model-a"
    assert sorted(backend.seen) == ["model-a", "model-b", "model-c"]


def test_disable_fallback_strips_router_fallback():
    class FailingBackend(InferenceBackend):
        def __init__(self):
            super().__init__("fake")
            self.seen = []

        async def chat(self, messages, *, role="generation", model=None,
                       max_tokens=None, **kw):
            self.seen.append(model)
            raise InferenceUnavailable("down")

    async def run():
        backend = FailingBackend()
        router = InferenceRouter()
        router.add_backend(backend)
        router.assign(ModelAssignment(role="planning", provider="fake",
                                      model="model-a",
                                      fallback_provider="fake",
                                      fallback_model="model-b"))
        client = StructuredModelClient(router, budget=JobBudget())
        with pytest.raises(Exception):
            await client.call_text(
                "planning", [{"role": "user", "content": "hi"}],
                disable_fallback=True)
        return backend

    backend = asyncio.run(run())
    assert backend.seen == ["model-a"]  # fallback never attempted
