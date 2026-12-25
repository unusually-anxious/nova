"""Remediation F8 (preventive cost cap) + F5 (routing wired into loop).

F8: concurrent calls sharing a budget envelope reserve estimated cost
(+ headroom) atomically before executing; unpriced calls reserve the
whole remaining envelope, so they serialise instead of racing past
the cap.  Settlement releases the unused reservation; overage from
provider variance is recorded and blocks further calls.

F5: the coding loop consults the AdaptiveRouter per model call --
shadow by default (would-choose logged, configured model executes),
active only for opted-in task types -- and graded outcomes land in
the performance ledger per executed cell with real version and the
decision_id that produced the call.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from nova.coding.jobs import JobStore
from nova.coding.loop import CodingLoop
from nova.coding.model_client import (
    BudgetExceededError, BudgetLedger, JobBudget, StructuredModelClient)
from nova.coding.policy import ApprovalPolicy
from nova.coding.routing import (
    AdaptiveRouter, ModelCandidate, Outcome, PerformanceLedger,
    RoutingConfig)
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceRouter, InferenceUnavailable,
    ModelAssignment)

CALC_BUGGY = '''"""Calc."""


def subtract_numbers(a, b):
    return a + b
'''
TEST_CALC = '''from calc import subtract_numbers


def test_subtract():
    assert subtract_numbers(5, 3) == 2
'''
PLAN_FIX = json.dumps({"plan": {
    "summary": "fix subtract", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "fix return",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return a - b"}}]}})

COLD = {t: "model-a" for t in
        ("planning", "coding", "debugging", "review", "structured",
         "lightweight")}


def candidates(provider="p"):
    return [
        ModelCandidate(provider=provider, model="model-a", version="v-a",
                       structured_reliable=True,
                       est_cost_per_call_usd=0.001),
        ModelCandidate(provider=provider, model="model-b", version="v-b",
                       structured_reliable=True,
                       est_cost_per_call_usd=0.001),
    ]


def seed(ledger, model, version, *, successes, failures, provider="p",
         task_type="planning"):
    for i in range(successes):
        ledger.record_outcome(Outcome(
            provider=provider, model=model, version=version,
            task_type=task_type, success=True, grader="tests",
            evidence_ref=f"seed-{model}-ok-{i}", cost_usd=0.001))
    for i in range(failures):
        ledger.record_outcome(Outcome(
            provider=provider, model=model, version=version,
            task_type=task_type, success=False, grader="tests",
            evidence_ref=f"seed-{model}-bad-{i}", cost_usd=0.001))


def make_job_env(tmp_path, *, backend=None, client=None, router=None,
                 ledger=None, config=None, cands=None):
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "calc.py").write_text(CALC_BUGGY, encoding="utf-8")
    (repo / "test_calc.py").write_text(TEST_CALC, encoding="utf-8")
    if backend is None:
        backend = FakeInferenceBackend(replies=[PLAN_FIX],
                                       default_reply=None)
    if client is None:
        client = StructuredModelClient(
            backend, budget=JobBudget(),
            routing={"planning": "model-a", "debugging": "model-a"})
    if router is None and config is not None:
        ledger = ledger or PerformanceLedger(tmp_path / "ledger.db")
        router = AdaptiveRouter(ledger, cands or candidates(), config)
    store = JobStore(tmp_path / "jobs.db")
    loop = CodingLoop(
        store, client,
        policy=ApprovalPolicy(trusted_projects=("proj",)),
        state_root=tmp_path / "state",
        performance_ledger=ledger, adaptive_router=router)
    return loop, store, backend, repo


def run_job(loop, repo, **submit_kwargs):
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj",
                      **submit_kwargs)
    return asyncio.run(loop.run(job.id))


def mature_config(**overrides):
    kwargs = dict(min_samples=5, exploration_cap=0.0, cold_start=COLD)
    kwargs.update(overrides)
    return RoutingConfig(**kwargs)


def seed_mature_better_b(ledger, provider="p"):
    seed(ledger, "model-a", "v-a", successes=1, failures=9,
         provider=provider)
    seed(ledger, "model-b", "v-b", successes=10, failures=0,
         provider=provider)


# ----------------------------------------------------------------------
# F8: preventive cost reservation
# ----------------------------------------------------------------------

class CostlyBackend:
    """Each call settles a fixed cost after a delay (concurrency)."""

    def __init__(self, cost, *, report_cost=True):
        self.calls = 0
        self.cost = cost
        self.report_cost = report_cost

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kw):
        self.calls += 1
        await asyncio.sleep(0.05)
        result = {"content": "ok", "model": model or "fake",
                  "usage": {"total_tokens": 10}}
        if self.report_cost:
            result["cost_usd"] = self.cost
        return result


def test_f8_concurrent_unpriced_calls_cannot_overshoot_cap():
    """Probe replica: 4 concurrent $0.60 settles vs $1.00 cap."""
    async def run():
        backend = CostlyBackend(0.60)
        client = StructuredModelClient(
            backend, budget=JobBudget(max_calls=10, max_tokens=100000,
                                      max_cost_usd=1.00,
                                      max_wall_seconds=600))
        results = await asyncio.gather(*[
            client.call_text("coding",
                             [{"role": "user", "content": "hi"}])
            for _ in range(4)], return_exceptions=True)
        return backend, client, results

    backend, client, results = asyncio.run(run())
    executed = [r for r in results if isinstance(r, dict)]
    denied = [r for r in results
              if isinstance(r, BudgetExceededError)]
    snap = client.budget_snapshot()
    assert backend.calls == 1 and len(executed) == 1 and len(denied) == 3
    assert snap["cost_usd"] == pytest.approx(0.60)
    assert snap["overage_cost_usd"] == 0.0
    assert snap["reserved_cost_usd"] == 0.0  # reservation settled/released


def test_f8_shared_ledger_across_clients_serialises_unpriced():
    async def run():
        ledger = BudgetLedger(JobBudget(max_calls=10, max_tokens=100000,
                                        max_cost_usd=1.00,
                                        max_wall_seconds=600))
        backends = [CostlyBackend(0.60), CostlyBackend(0.60)]
        clients = [StructuredModelClient(b, budget=ledger)
                   for b in backends]
        results = await asyncio.gather(*[
            c.call_text("coding", [{"role": "user", "content": "hi"}])
            for c in clients], return_exceptions=True)
        return backends, ledger, results

    backends, ledger, results = asyncio.run(run())
    assert sum(b.calls for b in backends) == 1
    assert ledger.snapshot()["cost_usd"] == pytest.approx(0.60)
    assert sum(isinstance(r, BudgetExceededError) for r in results) == 1


def test_f8_priced_estimate_plus_headroom_bounds_concurrency():
    async def run():
        backend = CostlyBackend(0.10)
        # est tokens = 1 + 1024; $0.20/1k -> base $0.205, reserve
        # x1.25 headroom = $0.25625; $1.00 cap admits 3 concurrent.
        client = StructuredModelClient(
            backend, budget=JobBudget(max_calls=10, max_tokens=100000,
                                      max_cost_usd=1.00,
                                      max_wall_seconds=600),
            model_prices_usd_per_1k_tokens={"DeepSeek-V4.1-Flash": 0.20})
        results = await asyncio.gather(*[
            client.call_text("coding",
                             [{"role": "user", "content": "hi"}])
            for _ in range(4)], return_exceptions=True)
        # Settlement released reservations: a further call fits.
        extra = await client.call_text(
            "coding", [{"role": "user", "content": "hi"}])
        return backend, client, results, extra

    backend, client, results, extra = asyncio.run(run())
    assert sum(isinstance(r, dict) for r in results) == 3
    assert sum(isinstance(r, BudgetExceededError) for r in results) == 1
    assert backend.calls == 4 and extra["cost_usd"] == pytest.approx(0.10)
    assert client.budget_snapshot()["cost_usd"] == pytest.approx(0.40)


def test_f8_configured_estimate_stands_when_cost_unreported():
    async def run():
        backend = CostlyBackend(0.0, report_cost=False)
        client = StructuredModelClient(
            backend, budget=JobBudget(max_calls=10, max_tokens=100000,
                                      max_cost_usd=0.15,
                                      max_wall_seconds=600),
            est_cost_per_call_usd=0.10)
        first = await client.call_text(
            "coding", [{"role": "user", "content": "hi"}])
        with pytest.raises(BudgetExceededError):
            # Reserve $0.125 > remaining $0.05: denied preventively.
            await client.call_text(
                "coding", [{"role": "user", "content": "hi"}])
        return backend, client, first

    backend, client, first = asyncio.run(run())
    assert backend.calls == 1
    assert first["cost_usd"] == pytest.approx(0.10)  # base estimate stands
    assert client.budget_snapshot()["cost_usd"] == pytest.approx(0.10)


def test_f8_single_call_overage_recorded_and_blocks_further():
    """Residual provider variance: one call may settle above the cap."""
    async def run():
        backend = CostlyBackend(1.50)
        client = StructuredModelClient(
            backend, budget=JobBudget(max_calls=10, max_tokens=100000,
                                      max_cost_usd=1.00,
                                      max_wall_seconds=600))
        await client.call_text("coding",
                               [{"role": "user", "content": "hi"}])
        with pytest.raises(BudgetExceededError):
            await client.call_text("coding",
                                   [{"role": "user", "content": "hi"}])
        return backend, client

    backend, client = asyncio.run(run())
    snap = client.budget_snapshot()
    assert backend.calls == 1
    assert snap["cost_usd"] == pytest.approx(1.50)
    assert snap["overage_cost_usd"] == pytest.approx(0.50)


def test_f8_cost_config_validation():
    backend = CostlyBackend(0.0)
    with pytest.raises(ValueError):
        StructuredModelClient(backend, cost_headroom_factor=0.5)
    with pytest.raises(ValueError):
        StructuredModelClient(backend, est_cost_per_call_usd=-1)
    with pytest.raises(ValueError):
        StructuredModelClient(
            backend, model_prices_usd_per_1k_tokens={"m": 0})


# ----------------------------------------------------------------------
# F5: routing wired into the loop
# ----------------------------------------------------------------------

def test_shadow_job_logs_would_choose_and_feeds_executed_cell(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger)
    loop, store, backend, repo = make_job_env(
        tmp_path, ledger=ledger, config=mature_config(mode="shadow"))
    before = ledger.cell_stats("p", "model-a", "planning", version="v-a")
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    # Shadow: configured model executed, adaptive choice only logged.
    assert backend.calls[0]["model"] == "model-a"
    decisions = ledger.decisions()
    assert len(decisions) == 1
    detail = decisions[0]["detail"]
    assert detail["mode"] == "shadow"
    assert detail["would_choose"]["model"] == "model-b"
    assert detail["job_id"] == done.id
    # Graded outcome fed the executed cell, linked to the decision.
    after = ledger.cell_stats("p", "model-a", "planning", version="v-a")
    assert after["n"] == before["n"] + 1
    assert after["successes"] == before["successes"] + 1
    outcomes = [o for o in ledger.outcomes() if o["job_id"] == done.id]
    assert len(outcomes) == 1
    assert outcomes[0]["model"] == "model-a"
    assert outcomes[0]["version"] == "v-a"  # real version, not "unknown"
    assert outcomes[0]["decision_id"] == decisions[0]["id"]
    assert outcomes[0]["grader"] in ("verifier", "tests")
    assert outcomes[0]["success"] == 1
    # Dashboard read path (stats_report) shows the job-fed cell.
    cells = loop.adaptive_router.stats_report()["cells"]
    assert any(c["model"] == "model-a" and c["task_type"] == "planning"
               and c["n"] == after["n"] for c in cells)
    events = [e["kind"] for e in store.events(done.id)]
    assert "routing_decision" in events
    assert "routing_outcome_recorded" in events
    store.close()
    ledger.close()


def test_active_job_executes_chosen_model_and_feeds_its_cell(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger)
    loop, store, backend, repo = make_job_env(
        tmp_path, ledger=ledger,
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"})))
    before = ledger.cell_stats("p", "model-b", "planning", version="v-b")
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    assert backend.calls[0]["model"] == "model-b"  # adaptive choice ran
    after = ledger.cell_stats("p", "model-b", "planning", version="v-b")
    assert after["n"] == before["n"] + 1
    outcomes = [o for o in ledger.outcomes() if o["job_id"] == done.id]
    assert len(outcomes) == 1 and outcomes[0]["model"] == "model-b"
    assert outcomes[0]["version"] == "v-b"
    assert outcomes[0]["decision_id"] == ledger.decisions()[0]["id"]
    store.close()
    ledger.close()


def test_active_not_opted_in_task_type_stays_shadow(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger)
    loop, store, backend, repo = make_job_env(
        tmp_path, ledger=ledger,
        config=mature_config(mode="active",
                             active_task_types=frozenset({"coding"})))
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    assert backend.calls[0]["model"] == "model-a"  # planning not opted in
    assert ledger.decisions()[0]["detail"]["mode"] == "shadow"
    store.close()
    ledger.close()


def test_config_pin_beats_active_selection(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger)
    loop, store, backend, repo = make_job_env(
        tmp_path, ledger=ledger,
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"}),
                             pins={"planning": "model-a"}))
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    assert backend.calls[0]["model"] == "model-a"
    assert ledger.decisions()[0]["detail"]["mode"] == "pinned"
    store.close()
    ledger.close()


class FlakyChosenBackend:
    """model-b fails at the provider; model-a serves the plan."""

    def __init__(self):
        self.calls = []

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kw):
        self.calls.append({"role": role, "model": model})
        if model == "model-b":
            raise InferenceUnavailable("provider down for model-b")
        return {"content": PLAN_FIX, "model": model,
                "usage": {"total_tokens": 10}, "cost_usd": 0.001}


def test_provider_error_fallback_recorded_and_outcome_on_executed(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger)
    backend = FlakyChosenBackend()
    loop, store, _b, repo = make_job_env(
        tmp_path, backend=backend, ledger=ledger,
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"})))
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    assert [c["model"] for c in backend.calls] == ["model-b", "model-a"]
    events = store.events(done.id)
    fallback = [e for e in events if e["kind"] == "routing_fallback"]
    assert len(fallback) == 1
    detail = fallback[0]["detail"]
    if isinstance(detail, str):
        detail = json.loads(detail)
    assert detail["from_model"] == "model-b"
    assert detail["to_model"] == "model-a"
    outcomes = [o for o in ledger.outcomes() if o["job_id"] == done.id]
    assert len(outcomes) == 1 and outcomes[0]["model"] == "model-a"
    assert outcomes[0]["decision_id"] == ledger.decisions()[0]["id"]
    store.close()
    ledger.close()


def test_privacy_hard_constraint_shadow_proceeds_active_fails_closed(
        tmp_path):
    # Shadow: no candidate may see local_only payloads; the routing
    # refusal is logged and the configured model still executes.
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    loop, store, backend, repo = make_job_env(
        tmp_path, ledger=ledger, config=mature_config(mode="shadow"))
    done = run_job(loop, repo, privacy_class="local_only")
    assert done.state == "done", done.error
    assert backend.calls[0]["model"] == "model-a"
    assert "routing_error" in [e["kind"] for e in store.events(done.id)]
    store.close()
    ledger.close()

    # Active: same refusal fails closed before any model call.
    tmp2 = tmp_path / "active"
    tmp2.mkdir()
    ledger2 = PerformanceLedger(tmp2 / "ledger.db")
    loop2, store2, backend2, repo2 = make_job_env(
        tmp2, ledger=ledger2,
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"})))
    done2 = run_job(loop2, repo2, privacy_class="local_only")
    assert done2.state in ("failed", "escalated")
    assert "routing refused" in (done2.error or "")
    assert backend2.calls == []
    store2.close()
    ledger2.close()


def test_budget_envelope_hard_constraint_active_fails_closed(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    loop, store, backend, repo = make_job_env(
        tmp_path, ledger=ledger,
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"}),
                             max_cost_per_job_usd=0.0005))
    done = run_job(loop, repo)
    assert done.state in ("failed", "escalated")
    assert "routing refused" in (done.error or "")
    assert backend.calls == []  # est. cost exceeds envelope: no call
    store.close()
    ledger.close()


def test_active_override_through_inference_router_and_restore(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger, provider="fake")
    backend = FakeInferenceBackend(replies=[PLAN_FIX], default_reply=None)
    inference = InferenceRouter()
    inference.add_backend(backend)
    for role in ("planning", "debugging"):
        inference.assign(ModelAssignment(role=role, provider="fake",
                                         model="model-a"))
    client = StructuredModelClient(inference, budget=JobBudget())
    loop, store, _b, repo = make_job_env(
        tmp_path, backend=backend, client=client, ledger=ledger,
        cands=candidates(provider="fake"),
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"})))
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    assert backend.calls[0]["model"] == "model-b"
    # Assignment restored after the override call.
    assert inference.route("planning").model == "model-a"
    outcomes = [o for o in ledger.outcomes() if o["job_id"] == done.id]
    assert outcomes[0]["provider"] == "fake"
    assert outcomes[0]["model"] == "model-b"
    store.close()
    ledger.close()


def test_inference_router_pin_beats_active_selection(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed_mature_better_b(ledger, provider="fake")
    backend = FakeInferenceBackend(replies=[PLAN_FIX], default_reply=None)
    inference = InferenceRouter()
    inference.add_backend(backend)
    for role in ("planning", "debugging"):
        inference.assign(ModelAssignment(role=role, provider="fake",
                                         model="model-a"))
    inference.pin("planning", "fake", "model-a")
    client = StructuredModelClient(inference, budget=JobBudget())
    loop, store, _b, repo = make_job_env(
        tmp_path, backend=backend, client=client, ledger=ledger,
        cands=candidates(provider="fake"),
        config=mature_config(mode="active",
                             active_task_types=frozenset({"planning"})))
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    assert backend.calls[0]["model"] == "model-a"  # human pin executed
    assert ledger.decisions()[0]["detail"]["mode"] == "pinned"
    store.close()
    ledger.close()


def test_ledger_without_router_records_executed_model_outcome(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    backend = FakeInferenceBackend(replies=[PLAN_FIX], default_reply=None)
    client = StructuredModelClient(backend, budget=JobBudget())
    loop, store, _b, repo = make_job_env(
        tmp_path, backend=backend, client=client, ledger=ledger)
    done = run_job(loop, repo)
    assert done.state == "done", done.error
    outcomes = [o for o in ledger.outcomes() if o["job_id"] == done.id]
    assert len(outcomes) == 1
    assert outcomes[0]["model"] == "DeepSeek-V4.1-Flash"
    assert outcomes[0]["version"] == "tokenlab-2026-12"
    assert outcomes[0]["decision_id"] == ""
    assert ledger.decisions() == []  # no router: no decisions logged
    store.close()
    ledger.close()


def test_version_change_resets_trust_on_loop_wiring(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed(ledger, "model-a", "v-old", successes=10, failures=0)
    ledger.set_model_version("p", "model-a", "v-old")
    router = AdaptiveRouter(ledger, candidates(), mature_config())
    loop, store, _b, _repo = make_job_env(tmp_path, router=router,
                                          ledger=ledger)
    assert loop.adaptive_router is router
    state = ledger.model_state("p", "model-a")
    assert state["current_version"] == "v-a"  # reset to candidate version
    assert ledger.cell_stats("p", "model-a", "planning",
                             version="v-a")["n"] == 0
    assert len(ledger.outcomes()) == 10  # prior rows remain queryable
    store.close()
    ledger.close()


def test_stats_report_includes_ledger_only_cells(tmp_path):
    ledger = PerformanceLedger(tmp_path / "ledger.db")
    seed(ledger, "model-x", "v-x", successes=3, failures=1)
    router = AdaptiveRouter(ledger, candidates(), mature_config())
    cells = router.stats_report()["cells"]
    ledger_only = [c for c in cells if c["model"] == "model-x"]
    assert len(ledger_only) == 1
    assert ledger_only[0]["n"] == 4
    assert ledger_only[0]["candidate"] is False
    ledger.close()


def test_routing_config_without_ledger_fails_closed(tmp_path):
    backend = FakeInferenceBackend(replies=[PLAN_FIX], default_reply=None)
    client = StructuredModelClient(backend, budget=JobBudget())
    with pytest.raises(ValueError):
        CodingLoop(JobStore(tmp_path / "jobs.db"), client,
                   state_root=tmp_path / "state",
                   routing_config=mature_config())
