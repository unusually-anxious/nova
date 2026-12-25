"""Phase 8 evaluation harness: catalogue, split, grading, CI math,
routing probes, multi-agent simulation, findings characterization.

Scripted models only; no live calls.  The findings-probe tests assert
the *current* (buggy) behaviour so a fix flips them loudly and the
evaluation report must be updated -- they are characterization tests,
not endorsements.
"""
from __future__ import annotations

import pytest

from nova.coding.eval_benchmarks import (
    CATEGORIES, EVAL_TASKS, aggregate, findings_probes, is_held_out,
    run_benchmarks, run_eval_task, run_multi_agent_evaluation,
    run_routing_evaluation, split_of, wilson_interval)

EXPECTED_HELD_OUT = {
    "bug-leap-year", "feat-parse-duration", "refactor-format-name",
    "debug-paging", "review-empty-boundary", "review-clean-control",
    "memory-clamp-boundary", "routing-hard-constraints",
}


# ---------------------------------------------------------------------------
# Catalogue + split
# ---------------------------------------------------------------------------

def test_catalogue_shape():
    assert len(EVAL_TASKS) >= 24
    assert len({t.id for t in EVAL_TASKS}) == len(EVAL_TASKS)
    assert {t.category for t in EVAL_TASKS} == set(CATEGORIES)
    assert {t.difficulty for t in EVAL_TASKS} == {
        "easy", "medium", "hard"}
    for category in CATEGORIES:
        assert sum(1 for t in EVAL_TASKS
                   if t.category == category) >= 3


def test_held_out_split_is_stable_stratified_and_about_a_third():
    held = {t.id for t in EVAL_TASKS if is_held_out(t.id)}
    assert held == EXPECTED_HELD_OUT
    # Deterministic: recomputation agrees, split labels agree.
    assert held == {t.id for t in EVAL_TASKS
                    if split_of(t.id) == "held_out"}
    assert 0.2 <= len(held) / len(EVAL_TASKS) <= 0.45
    for category in CATEGORIES:
        assert any(t.category == category and is_held_out(t.id)
                   for t in EVAL_TASKS), category
    with pytest.raises(KeyError):
        is_held_out("no-such-task")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def test_wilson_interval_math():
    assert wilson_interval(0, 0) == (None, None)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.75
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    assert abs((lo + hi) / 2 - 0.5) < 0.01
    # More data at the same rate -> narrower interval.
    lo1, hi1 = wilson_interval(50, 100)
    assert (hi1 - lo1) < (hi - lo)


def test_aggregate_math():
    records = [
        {"success": True, "simulated_cost_usd": 0.01, "latency_s": 1.0,
         "model_calls": 2, "defect_escape": 0.0},
        {"success": False, "simulated_cost_usd": 0.03, "latency_s": 3.0,
         "model_calls": 4, "defect_escape": 1.0},
        {"success": True, "simulated_cost_usd": 0.02, "latency_s": 2.0,
         "model_calls": 1, "defect_escape": None},
    ]
    agg = aggregate(records)
    assert agg["n"] == 3 and agg["successes"] == 2
    assert agg["success_rate"] == pytest.approx(2 / 3)
    assert agg["wilson_95_ci"][0] < 2 / 3 < agg["wilson_95_ci"][1]
    assert agg["simulated_cost_usd_total"] == pytest.approx(0.06)
    assert agg["latency_s_mean"] == pytest.approx(2.0)
    assert agg["model_calls_total"] == 7
    assert agg["defect_escape_rate"] == pytest.approx(0.5)
    assert aggregate([])["success_rate"] is None


# ---------------------------------------------------------------------------
# Grading through the real loop / challenge reviewer (scripted models)
# ---------------------------------------------------------------------------

def test_loop_grading_strong_passes_weak_fails(tmp_path):
    strong = run_eval_task("bug-leap-year", "strong", base=tmp_path)
    weak = run_eval_task("bug-leap-year", "weak", base=tmp_path)
    assert strong["success"] is True
    assert strong["detail"]["job_state"] == "done"
    assert strong["defect_escape"] == 0.0
    assert weak["success"] is False
    assert weak["detail"]["job_state"] != "done"
    # Weak variant is cheaper per token but fails: cost/quality data.
    assert weak["simulated_cost_usd"] < strong["simulated_cost_usd"]


def test_weak_variant_passes_easy_task(tmp_path):
    # Difficulty gradient: the weak scripted model is not 0% either.
    record = run_eval_task("bug-clamp", "weak", base=tmp_path)
    assert record["success"] is True


def test_review_grading_and_false_positive(tmp_path):
    strong = run_eval_task("review-mutable-default", "strong",
                           base=tmp_path)
    assert strong["success"] is True
    assert strong["defect_escape"] == 0.0
    weak_clean = run_eval_task("review-clean-control", "weak",
                               base=tmp_path)
    # Wrong-expectation generated test is counted as a reproduced
    # defect on clean code: grading must mark the task failed.
    assert weak_clean["success"] is False
    assert weak_clean["detail"]["false_reproduced_defects"] == 1


def test_memory_treatment_vs_control(tmp_path):
    treatment = run_eval_task("memory-last-n", "strong", base=tmp_path)
    control = run_eval_task("memory-last-n", "weak", base=tmp_path)
    assert treatment["success"] is True
    assert treatment["detail"]["saw_lesson"] is True
    assert control["success"] is False
    assert control["detail"]["saw_lesson"] is False


def test_harness_determinism_routing_and_memory(tmp_path):
    for task_id in ("routing-active-choice",
                    "memory-retrieval-precision"):
        first = run_eval_task(task_id, "strong", base=tmp_path / "a")
        second = run_eval_task(task_id, "strong", base=tmp_path / "b")
        assert first["success"] == second["success"] is True
        assert first["detail"] == second["detail"]
        weak = run_eval_task(task_id, "weak", base=tmp_path / "c")
        assert weak["success"] is False


def test_run_benchmarks_subset_summary(tmp_path):
    result = run_benchmarks(
        task_ids=["routing-cold-start", "memory-retrieval-precision"],
        base=tmp_path)
    assert result["scripted"] is True
    assert result["n_tasks"] == 2
    assert len(result["records"]) == 4
    assert result["summary"]["strong"]["overall"]["success_rate"] == 1.0
    assert result["summary"]["weak"]["overall"]["success_rate"] == 0.0
    assert set(result["summary"]["strong"]["by_split"]) == {
        "tuning", "held_out"}


# ---------------------------------------------------------------------------
# Routing evaluation probes
# ---------------------------------------------------------------------------

def test_routing_evaluation_probes(tmp_path):
    result = run_routing_evaluation(base=tmp_path,
                                    exploration_decisions=150)
    shadow = result["shadow_calibration"]
    assert shadow["calibration_of_would_choose"]["n"] == 180
    assert 0.0 <= shadow["calibration_of_would_choose"]["brier"] <= 1.0
    # Coding cell (truth 0.85 vs 0.80) flips on train-sample noise at
    # n=40/cell with this seed -- measured, not assumed away.
    assert shadow["would_choose_truth_best_rate"] >= 2 / 3
    # Adaptive choice beats the deliberately mediocre fixed routing in
    # the simulated counterfactual.
    assert (shadow["simulated_would_choose_success_rate"]
            > shadow["executed_success_rate"])
    active = result["active_calibration"]
    assert active["executed_success_rate"] == pytest.approx(
        active["simulated_would_choose_success_rate"], abs=0.1)

    audit = result["exploration_cap_audit"]
    assert audit["decisions_driven"] == 150
    assert audit["cap_respected_overall"] is True
    assert audit["exploration_share"] <= 0.10
    assert audit["explored"] > 0

    assert result["pin_vs_hard_constraints"]["all_pass"] is True
    drift = result["drift_and_version_reset"]
    assert drift["version_reset"]["pass"] is True
    assert drift["drift_quarantine"]["pass"] is True


# ---------------------------------------------------------------------------
# Multi-agent simulation
# ---------------------------------------------------------------------------

def test_multi_agent_simulation(tmp_path):
    result = run_multi_agent_evaluation(
        base=tmp_path, n_subtasks=3, trials=1, model_delay_s=0.15)
    assert result["simulation"] is True
    assert result["single_agent"]["successes"] == 3
    assert result["simulated_parallel"]["successes"] == 3
    assert result["speedup"] > 1.0
    # Coordination + merge verification make parallel costlier.
    assert result["cost_multiplier"] > 1.0
    assert result["conflicts"]["conflict_rate_overlapping"] == 1.0
    assert result["conflicts"]["conflict_rate_disjoint"] == 0.0
    assert result["verdict"]["justified_for_overlapping_work"] is False


# ---------------------------------------------------------------------------
# Findings characterization (current behaviour; fixes flip these)
# ---------------------------------------------------------------------------

def test_findings_probes_reproduce(tmp_path):
    probes = findings_probes(base=tmp_path)
    # Fixed in Phase 8 fix pass: raw diff reaches review, exploration
    # budget uses exploration spend, shadow prediction binds the
    # would-choose model, untracked files appear in the diff.
    assert probes["diff_json_wrap_blinds_review"]["reproduced"] is False
    assert probes["diff_json_wrap_blinds_review"][
        "loop_path_findings"] > 0
    assert probes["exploration_budget_uses_total_spend"][
        "reproduced"] is False
    assert probes["exploration_budget_uses_total_spend"][
        "explorations_in_60_decisions"] > 0
    assert probes["shadow_prediction_binds_to_fixed_choice"][
        "reproduced"] is False
    assert probes["shadow_prediction_binds_to_fixed_choice"][
        "predicted_binds_would_choose"] is True
    untracked = probes["untracked_files_absent_from_git_diff"]
    assert untracked["reproduced"] in (False, None)  # None: no git
    # Not in the fix list: still characterized as current behaviour.
    assert probes["cell_stats_unversioned_mixes_versions"][
        "reproduced"] is True
    assert probes["pinned_irrelevant_lesson_retrieved"][
        "reproduced"] is True
