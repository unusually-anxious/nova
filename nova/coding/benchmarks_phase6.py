"""Phase 6 routing benchmarks: held-out calibration + benefit evidence.

Scripted outcome worlds with known ground truth (model A genuinely
better at structured, model B at planning, etc.) exercise the real
ledger + router.  Training outcomes populate cells; held-out records
evaluate adaptive vs fixed routing.  The router never tunes on the
held-out set (ledger stats exclude held_out rows by default), and
every number returned comes from actually running the code.
"""
from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import Any

from nova.coding.routing import (
    AdaptiveRouter, ModelCandidate, Outcome, PerformanceLedger,
    RoutingConfig, calibration, evaluate_routing_benefit)

# Ground truth success probabilities per (model, task_type).
TRUTH = {
    ("model-a", "structured"): 0.95, ("model-b", "structured"): 0.60,
    ("model-a", "planning"): 0.65, ("model-b", "planning"): 0.92,
    ("model-a", "coding"): 0.85, ("model-b", "coding"): 0.80,
}
COSTS = {"model-a": 0.001, "model-b": 0.004}
FIXED = {"structured": "model-b", "planning": "model-a",
         "coding": "model-b"}  # deliberately mediocre fixed routing


def _candidates() -> list:
    return [
        ModelCandidate(provider="bench", model="model-a", version="v1",
                       structured_reliable=True,
                       est_cost_per_call_usd=COSTS["model-a"]),
        ModelCandidate(provider="bench", model="model-b", version="v1",
                       structured_reliable=True,
                       est_cost_per_call_usd=COSTS["model-b"]),
    ]


def run_routing_benchmark(*, seed: int = 20261225,
                          train_per_cell: int = 40,
                          held_out_per_type: int = 60) -> dict:
    """Train cells, then compare adaptive vs fixed on held-out tasks."""
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        ledger = PerformanceLedger(Path(tmp) / "ledger.db")
        try:
            for (model, task_type), p in sorted(TRUTH.items()):
                for i in range(train_per_cell):
                    ledger.record_outcome(Outcome(
                        provider="bench", model=model, version="v1",
                        task_type=task_type, success=rng.random() < p,
                        grader="benchmark",
                        evidence_ref=f"bench-train:{model}:{task_type}:{i}",
                        cost_usd=COSTS[model], tokens=500,
                        latency_seconds=2.0,
                        difficulty=round(rng.random(), 3)))
            config = RoutingConfig(
                mode="active",
                active_task_types=frozenset(TRUTH_TYPES),
                min_samples=20, exploration_cap=0.0,
                objective="success")
            router = AdaptiveRouter(ledger, _candidates(), config)
            records = []
            for task_type in TRUTH_TYPES:
                for i in range(held_out_per_type):
                    decision = router.decide(
                        task_type=task_type,
                        job_id=f"bench-{task_type}-{i}")
                    outcomes = {}
                    for model in ("model-a", "model-b"):
                        p = TRUTH[(model, task_type)]
                        outcomes[model] = (rng.random() < p, COSTS[model])
                    records.append({
                        "task_type": task_type, "outcomes": outcomes,
                        "adaptive_choice": decision.chosen.model,
                        "fixed_choice": FIXED[task_type]})
                    # Held-out outcome for the adaptive choice, graded
                    # by benchmark, linked to the decision for
                    # calibration -- excluded from router stats.
                    ok, spent = outcomes[decision.chosen.model]
                    ledger.record_outcome(Outcome(
                        provider="bench", model=decision.chosen.model,
                        version="v1", task_type=task_type, success=ok,
                        grader="benchmark", evidence_ref="bench-held-out",
                        cost_usd=spent, held_out=True,
                        decision_id=decision.decision_id))
            benefit = evaluate_routing_benefit(records)
            return {"seed": seed, "train_per_cell": train_per_cell,
                    "held_out_per_type": held_out_per_type,
                    "benefit": benefit,
                    "calibration": calibration(ledger),
                    "chain_ok": ledger.verify_chain()["ok"],
                    "truth": {f"{m}/{t}": p for (m, t), p in
                              sorted(TRUTH.items())},
                    "fixed_routing": dict(FIXED)}
        finally:
            ledger.close()


TRUTH_TYPES = ("structured", "planning", "coding")

__all__ = ["TRUTH", "COSTS", "FIXED", "run_routing_benchmark"]
