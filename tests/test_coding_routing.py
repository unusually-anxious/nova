"""Phase 6: performance ledger + adaptive router (blueprint 7.1)."""
from __future__ import annotations

import sqlite3

import pytest

from nova.coding.routing import (
    AdaptiveRouter, ModelCandidate, Outcome, PerformanceLedger,
    RoutingConfig, RoutingError, classify_task, default_candidates,
    wilson_lower_bound)


def _ledger(tmp_path):
    return PerformanceLedger(tmp_path / "routing.db")


def _cand(model, cost=0.001, **kw):
    return ModelCandidate(provider="bench", model=model, version="v1",
                          structured_reliable=True,
                          est_cost_per_call_usd=cost, **kw)


def _fill(ledger, model, task_type, successes, n, cost=0.001,
          version="v1", held_out=False):
    for i in range(n):
        ledger.record_outcome(Outcome(
            provider="bench", model=model, version=version,
            task_type=task_type, success=i < successes,
            grader="benchmark", evidence_ref=f"ev:{model}:{task_type}:{i}",
            cost_usd=cost, tokens=100, latency_seconds=1.0,
            held_out=held_out))


class TestClassificationAndConfig:
    def test_classify(self):
        assert classify_task("fix the bug, failing test") == "debugging"
        assert classify_task("design the architecture") == "planning"
        assert classify_task("return JSON schema") == "structured"
        assert classify_task("anything", hint="review") == "review"
        assert classify_task("", role="reasoning") == "planning"
        with pytest.raises(RoutingError):
            classify_task("x", hint="nope")

    def test_config_validation(self):
        assert RoutingConfig().mode == "shadow"
        with pytest.raises(RoutingError):
            RoutingConfig(mode="yolo")
        with pytest.raises(RoutingError):
            RoutingConfig(exploration_cap=0.9)
        with pytest.raises(RoutingError):
            RoutingConfig.from_dict({"bogus": 1})
        cfg = RoutingConfig.from_dict(
            {"mode": "active", "active_task_types": ["coding"]})
        assert cfg.active_task_types == frozenset({"coding"})

    def test_wilson(self):
        assert wilson_lower_bound(0, 0) == 0.0
        assert wilson_lower_bound(9, 10) < 0.9
        assert wilson_lower_bound(90, 100) > wilson_lower_bound(9, 10)


class TestLedger:
    def test_self_grading_refused(self, tmp_path):
        ledger = _ledger(tmp_path)
        for grader in ("model", "agent", "self", "nova"):
            with pytest.raises(RoutingError):
                Outcome(provider="b", model="m", version="v1",
                        task_type="coding", success=True, grader=grader,
                        evidence_ref="ev")
        ledger.close()

    def test_append_only_and_chain(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 3, 4)
        assert ledger.verify_chain()["ok"]
        with pytest.raises(sqlite3.Error):
            ledger._conn.execute(
                "UPDATE routing_outcomes SET success=1")
        with pytest.raises(sqlite3.Error):
            ledger._conn.execute("DELETE FROM routing_outcomes")
        ledger._conn.rollback()
        assert ledger.verify_chain()["ok"]
        ledger.close()

    def test_tamper_breaks_chain(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 3, 4)
        ledger._conn.execute("DROP TRIGGER routing_outcomes_no_update")
        ledger._conn.execute(
            "UPDATE routing_outcomes SET success=0, cost_usd=9.99 "
            "WHERE seq=1")
        ledger._conn.commit()
        assert not ledger.verify_chain()["ok"]
        ledger.close()

    def test_shrinkage_and_held_out_exclusion(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 2, 2)          # tiny perfect cell
        _fill(ledger, "model-a", "planning", 10, 40)      # weak overall
        _fill(ledger, "model-a", "coding", 0, 30, held_out=True)
        stats = ledger.cell_stats("bench", "model-a", "coding",
                                  version="v1")
        assert stats["n"] == 2                      # held-out excluded
        assert stats["raw_rate"] == 1.0
        assert stats["shrunk_rate"] < 0.6           # shrunk to overall
        assert stats["wilson_lb"] < 0.6
        ledger.close()

    def test_version_reset(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 25, 25)
        ledger.set_model_version("bench", "model-a", "v2")
        stats = ledger.cell_stats("bench", "model-a", "coding")
        assert stats["n"] == 0 and stats["version"] == "v2"
        old = ledger.cell_stats("bench", "model-a", "coding", version="v1")
        assert old["n"] == 25                       # retained, versioned
        ledger.close()

    def test_drift_quarantine(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 20, 20)
        _fill(ledger, "model-a", "coding", 0, 10)
        result = ledger.check_drift("bench", "model-a", window=10)
        assert result["drift"] is True
        assert ledger.model_state("bench", "model-a")["quarantined"]
        ledger.close()


class TestRouter:
    def test_cold_start_shadow_default(self, tmp_path):
        ledger = _ledger(tmp_path)
        router = AdaptiveRouter(ledger, default_candidates())
        decision = router.decide(task_type="structured", job_id="j1")
        assert decision.mode == "shadow"
        assert decision.chosen.model == "DeepSeek-V4.1-Flash"
        assert "cold start" in decision.reason
        assert "shadow" in router.explain(decision.decision_id)
        ledger.close()

    def test_threshold_gating(self, tmp_path):
        ledger = _ledger(tmp_path)
        # model-b better but only 19 outcomes: below min_samples=20.
        _fill(ledger, "model-a", "coding", 10, 30, cost=0.001)
        _fill(ledger, "model-b", "coding", 19, 19, cost=0.001)
        cfg = RoutingConfig(mode="active",
                            active_task_types=frozenset({"coding"}),
                            cold_start={"coding": "model-a"},
                            objective="success", exploration_cap=0.0)
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b")], cfg)
        decision = router.decide(task_type="coding", job_id="j")
        assert decision.chosen.model == "model-a"   # only mature cell
        ledger.close()

    def test_adaptive_active_choice(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 15, 30)
        _fill(ledger, "model-b", "coding", 29, 30)
        cfg = RoutingConfig(mode="active",
                            active_task_types=frozenset({"coding"}),
                            cold_start={"coding": "model-a"},
                            objective="success", exploration_cap=0.0)
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b")], cfg)
        decision = router.decide(task_type="coding", job_id="j")
        assert decision.mode == "active"
        assert decision.chosen.model == "model-b"
        assert decision.predicted_success > 0.8
        ledger.close()

    def test_shadow_logs_would_choose(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 15, 30)
        _fill(ledger, "model-b", "coding", 29, 30)
        cfg = RoutingConfig(mode="shadow", objective="success",
                            cold_start={"coding": "model-a"})
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b")], cfg)
        decision = router.decide(task_type="coding", job_id="j")
        assert decision.chosen.model == "model-a"        # fixed executes
        assert decision.would_choose.model == "model-b"  # adaptive logged
        assert "would-choose" in router.explain(decision.decision_id)
        ledger.close()

    def test_pin_beats_policy_but_not_privacy(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 15, 30)
        _fill(ledger, "model-b", "coding", 29, 30)
        cfg = RoutingConfig(mode="active",
                            active_task_types=frozenset({"coding"}),
                            objective="success", exploration_cap=0.0,
                            pins={"coding": "model-a"})
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b")], cfg)
        decision = router.decide(task_type="coding", job_id="j")
        assert decision.pinned and decision.chosen.model == "model-a"
        with pytest.raises(RoutingError, match="hard constraint"):
            router.decide(task_type="coding", job_id="j2",
                          privacy_class="local_only")
        ledger.close()

    def test_budget_refusal(self, tmp_path):
        ledger = _ledger(tmp_path)
        cfg = RoutingConfig(max_cost_per_job_usd=0.0005)
        router = AdaptiveRouter(
            ledger, [_cand("pricey", cost=0.01)], cfg)
        with pytest.raises(RoutingError, match="no eligible"):
            router.decide(task_type="coding", job_id="j")
        ledger.close()

    def test_forbidden_and_quarantine_eliminated(self, tmp_path):
        ledger = _ledger(tmp_path)
        ledger.quarantine("bench", "model-b", "drift", version="v1")
        cfg = RoutingConfig(forbidden=frozenset({"model-a"}))
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b"),
                                         _cand("model-c")], cfg)
        decision = router.decide(task_type="coding", job_id="j")
        eliminated = dict(decision.eliminated)
        assert "forbidden" in eliminated["bench/model-a@v1"]
        assert "quarantined" in eliminated["bench/model-b@v1"]
        assert decision.chosen.model == "model-c"
        ledger.close()

    def test_exploration_cap_enforced(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "coding", 29, 30)
        _fill(ledger, "model-b", "coding", 15, 30)
        cfg = RoutingConfig(mode="active",
                            active_task_types=frozenset({"coding"}),
                            objective="success", exploration_cap=0.10)
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b")], cfg)
        explored = 0
        for i in range(60):
            decision = router.decide(task_type="coding",
                                     job_id=f"job-{i}", risk="low")
            explored += 1 if decision.exploration else 0
            if decision.exploration:
                assert decision.chosen.model == "model-b"
        share = ledger.exploration_share(window=1000)
        assert share["share"] <= 0.10 + 1e-9
        assert explored == share["explored"]
        ledger.close()

    def test_never_explore_sensitive_and_review(self, tmp_path):
        ledger = _ledger(tmp_path)
        _fill(ledger, "model-a", "review", 29, 30)
        _fill(ledger, "model-b", "review", 15, 30)
        _fill(ledger, "model-a", "coding", 29, 30)
        _fill(ledger, "model-b", "coding", 15, 30)
        cfg = RoutingConfig(
            mode="active",
            active_task_types=frozenset({"coding", "review"}),
            objective="success", exploration_cap=0.5)
        router = AdaptiveRouter(ledger, [_cand("model-a"),
                                         _cand("model-b")], cfg)
        for i in range(20):
            assert not router.decide(
                task_type="review", job_id=f"r{i}").exploration
            assert not router.decide(
                task_type="coding", job_id=f"s{i}",
                risk="sensitive").exploration
        ledger.close()

    def test_structured_requirement(self, tmp_path):
        ledger = _ledger(tmp_path)
        router = AdaptiveRouter(ledger, default_candidates())
        decision = router.decide(task_type="structured",
                                 require_structured=True, job_id="j")
        assert decision.chosen.structured_reliable
        eliminated = dict(decision.eliminated)
        assert any("structured" in why for why in eliminated.values())
        ledger.close()
