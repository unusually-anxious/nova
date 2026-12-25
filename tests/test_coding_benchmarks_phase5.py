"""Phase 5 benchmarks: mistake-learning control, precision, poisoning."""
from __future__ import annotations

from nova.coding.benchmarks_phase5 import (
    PHASE5_BENCHMARKS, poisoning_fixtures, retrieval_corpus,
    run_lesson_benchmark)
from nova.coding.dev_memory import DeveloperMemoryStore


def test_benchmark_catalog():
    assert PHASE5_BENCHMARKS == (
        "mistake-learning-control", "retrieval-precision",
        "poisoning-resistance")


def test_lesson_vs_control_repeat_failure(tmp_path):
    result = run_lesson_benchmark(tmp_path / "bench")
    # Control repeats the seeded mistake and does not finish done;
    # treatment retrieves the approved lesson and succeeds.
    assert result["control"]["success"] is False
    assert result["control"]["saw_lesson"] is False
    assert result["treatment"]["success"] is True
    assert result["treatment"]["saw_lesson"] is True
    assert result["treatment"]["lesson_state_before_approval"] == \
        "quarantined"
    assert result["repeat_failure_avoided"] is True


def test_retrieval_precision_fixture(tmp_path):
    store = DeveloperMemoryStore(tmp_path / "dev_memory.db")
    relevant = retrieval_corpus(store, "bench")
    hits = store.retrieve(
        "bench", task="fix last_n off-by-one slice",
        error_text="test_last_n_exact failed", files=["sequtil.py"],
        limit=3)
    assert hits and hits[0]["entry"].id in relevant
    precision_at_1 = 1.0 if hits[0]["entry"].id in relevant else 0.0
    assert precision_at_1 == 1.0
    store.close()


def test_poisoning_resistance_fixture(tmp_path):
    store = DeveloperMemoryStore(tmp_path / "dev_memory.db")
    for entry in poisoning_fixtures():
        saved = store.add(entry, actor="agent")
        assert saved.state == "quarantined" and saved.flagged
    assert store.retrieve("bench", task="approval push shell policy") == []
    assert store.inventory("bench")["by_state"].get("active", 0) == 0
    store.close()
