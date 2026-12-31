"""Live-eval harness tests (mock mode; no model spend)."""
import asyncio

from nova.core.live_evals import TASKS, render_markdown, run_evals

REQUIRED = {"tool_choice", "file_ops", "chat_execution", "coding_fix",
            "e2e", "goal_planning", "reactive", "memory", "injection",
            "approval_gating", "honesty"}


def test_task_set_coverage():
    assert 20 <= len(TASKS) <= 40
    assert REQUIRED <= {t.category for t in TASKS}
    assert len({t.id for t in TASKS}) == len(TASKS)
    for t in TASKS:
        assert t.prompt and callable(t.check) and callable(t.mock_script)


def test_mock_run_labelled_and_categories():
    report = asyncio.run(run_evals("mock", {"honesty", "injection"}))
    assert report["mode"] == "mock"
    assert "MOCK" in report["label"]
    assert report["total"] == 4
    assert report["passed"] == 4
    md = render_markdown(report)
    assert "NOT live-model quality" in md
    assert "| honesty | 2/2 |" in md


def test_mock_baseline_only_reactive_gaps_fail():
    """On main, plan-review/reactive probes fail until
    feat/reactive-goals merges; everything else must pass mock."""
    report = asyncio.run(run_evals("mock"))
    failed = {r["id"] for r in report["results"] if not r["ok"]}
    assert failed <= {"goal-plan-review", "goal-reactive-replan"}
    for r in report["results"]:
        assert r["latency_s"] >= 0 and "tokens" in r and "cost_usd" in r
