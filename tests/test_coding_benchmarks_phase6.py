"""Phase 6 benchmarks: held-out benefit + calibration (scripted truth)."""
from __future__ import annotations

import pytest

from nova.coding.benchmarks_phase6 import run_routing_benchmark
from nova.coding.routing import (
    AdaptiveRouter, ModelCandidate, Outcome, PerformanceLedger,
    RoutingConfig, calibration, evaluate_routing_benefit)


def test_held_out_benefit_over_fixed():
    result = run_routing_benchmark()
    benefit = result["benefit"]
    assert benefit["n"] == 180
    # Ground truth favours adaptive choices strongly; require a real
    # margin, not a coin flip, on this seeded world.
    assert benefit["adaptive_success_rate"] > \
        benefit["fixed_success_rate"] + 0.10
    assert benefit["benefit_or_neutral"] is True
    assert benefit["regret_vs_oracle"] < 0.15
    assert result["chain_ok"] is True


def test_calibration_reported_honestly():
    result = run_routing_benchmark()
    cal = result["calibration"]
    assert cal["n"] == 180
    assert 0.0 <= cal["brier"] <= 1.0
    assert cal["calibration_error"] is not None
    assert cal["calibration_error"] < 0.25


def test_evaluate_benefit_math():
    records = [
        {"task_type": "coding",
         "outcomes": {"a": (True, 0.001), "b": (False, 0.004)},
         "adaptive_choice": "a", "fixed_choice": "b"},
        {"task_type": "coding",
         "outcomes": {"a": (True, 0.001), "b": (True, 0.004)},
         "adaptive_choice": "a", "fixed_choice": "b"},
    ]
    benefit = evaluate_routing_benefit(records)
    assert benefit["adaptive_success_rate"] == 1.0
    assert benefit["fixed_success_rate"] == 0.5
    assert benefit["regret_vs_oracle"] == 0.0
    with pytest.raises(Exception):
        evaluate_routing_benefit([])


def test_calibration_empty_ledger(tmp_path):
    ledger = PerformanceLedger(tmp_path / "l.db")
    assert calibration(ledger)["n"] == 0
    ledger.close()


def test_shadow_divergence_visible(tmp_path):
    """Shadow decisions record divergence for calibration review."""
    ledger = PerformanceLedger(tmp_path / "l.db")
    for model, successes in (("model-a", 15), ("model-b", 29)):
        for i in range(30):
            ledger.record_outcome(Outcome(
                provider="bench", model=model, version="v1",
                task_type="coding", success=i < successes,
                grader="benchmark", evidence_ref=f"ev:{model}:{i}",
                cost_usd=0.001))
    candidates = [ModelCandidate(provider="bench", model=m, version="v1",
                                 structured_reliable=True,
                                 est_cost_per_call_usd=0.001)
                  for m in ("model-a", "model-b")]
    router = AdaptiveRouter(ledger, candidates, RoutingConfig(
        mode="shadow", objective="success",
        cold_start={"coding": "model-a"}))
    decision = router.decide(task_type="coding", job_id="shadow-1")
    assert decision.chosen.model == "model-a"
    assert decision.would_choose.model == "model-b"
    rows = ledger.decisions()
    assert rows[-1]["detail"]["would_choose"]["model"] == "model-b"
    ledger.close()
