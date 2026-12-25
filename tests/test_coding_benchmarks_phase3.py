"""Phase 3 benchmark fixtures: shape, scripted replies, grading.

No loop import (built in parallel) and no live model: scripted edits
are applied by a plain unique-replace helper, and fixture test files
are run with a local pytest subprocess to prove the scripted replies
really fix each fixture.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nova.coding.benchmarks_phase3 import (
    PHASE3_BENCHMARKS,
    Phase3Benchmark,
    grade,
    materialize,
    scripted_replies_for,
)

EXPECTED_IDS = [
    "phase3-small-bug-fix",
    "phase3-feature-add",
    "phase3-refactor",
    "phase3-failing-test-debug",
]


def _by_id(benchmark_id):
    return next(b for b in PHASE3_BENCHMARKS if b.id == benchmark_id)


def _steps_of(reply_json):
    reply = json.loads(reply_json)
    if "plan" in reply:
        return reply["plan"]["steps"]
    return reply["steps"]


def _apply_reply(root, reply_json):
    """Apply one reply's replace_block steps by simple unique replace."""
    for step in _steps_of(reply_json):
        assert step["tool"] == "coding_replace_block"
        args = step["args"]
        target = Path(root) / args["path"]
        text = target.read_text(encoding="utf-8")
        assert text.count(args["old_text"]) == 1, (
            "old_text not unique in %s: %r" % (args["path"],
                                               args["old_text"]))
        target.write_text(
            text.replace(args["old_text"], args["new_text"], 1),
            encoding="utf-8")


def _apply_all_replies(root, benchmark):
    for reply in benchmark.scripted_replies:
        _apply_reply(root, reply)


def _run_fixture_tests(root, benchmark):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         benchmark.test_target],
        cwd=str(root), env=env, timeout=120,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return result


# ----------------------------------------------------------------------
# Fixture catalogue shape
# ----------------------------------------------------------------------

def test_four_benchmarks_with_unique_expected_ids():
    assert [b.id for b in PHASE3_BENCHMARKS] == EXPECTED_IDS
    assert len({b.id for b in PHASE3_BENCHMARKS}) == 4
    assert len({b.category for b in PHASE3_BENCHMARKS}) == 4
    for benchmark in PHASE3_BENCHMARKS:
        assert isinstance(benchmark, Phase3Benchmark)
        assert benchmark.task.strip()
        assert benchmark.files
        assert benchmark.verify_files
        assert benchmark.max_steps == 12
        assert benchmark.test_target in benchmark.files
        # Every verify target is a seeded file.
        assert set(benchmark.verify_files) <= set(benchmark.files)


def test_scripted_replies_parse_with_required_keys():
    for benchmark in PHASE3_BENCHMARKS:
        replies = scripted_replies_for(benchmark.id)
        assert replies == list(benchmark.scripted_replies)
        assert replies  # at least the plan

        plan_reply = json.loads(replies[0])
        plan = plan_reply["plan"]
        assert isinstance(plan["summary"], str) and plan["summary"]
        assert plan["test_target"] == benchmark.test_target
        assert plan["steps"]

        for reply_json in replies:
            reply = json.loads(reply_json)
            # JSON-serializable round trip.
            assert json.loads(json.dumps(reply)) == reply
            for step in _steps_of(reply_json):
                assert step["id"]
                assert step["description"]
                assert step["tool"] == "coding_replace_block"
                assert set(step["args"]) == {"path", "old_text",
                                             "new_text"}
                assert step["args"]["path"] in benchmark.files
                assert step["args"]["old_text"]
                assert step["args"]["old_text"] != step["args"]["new_text"]

        for debug_json in replies[1:]:
            debug = json.loads(debug_json)
            assert isinstance(debug["diagnosis"], str)
            assert debug["diagnosis"]
            assert debug["steps"]
            assert debug["give_up"] is False


def test_scripted_replies_for_unknown_id_raises():
    with pytest.raises(KeyError):
        scripted_replies_for("phase3-no-such-benchmark")


def test_only_debug_fixture_has_a_debug_reply():
    for benchmark in PHASE3_BENCHMARKS:
        expected = 2 if benchmark.id == "phase3-failing-test-debug" else 1
        assert len(benchmark.scripted_replies) == expected


# ----------------------------------------------------------------------
# Materialize + grade before / after the scripted edits
# ----------------------------------------------------------------------

@pytest.mark.parametrize("benchmark", PHASE3_BENCHMARKS,
                         ids=lambda b: b.id)
def test_materialize_and_grade_before_and_after(benchmark, tmp_path):
    root = materialize(benchmark, tmp_path / benchmark.id)
    assert root == tmp_path / benchmark.id
    for rel, content in benchmark.files.items():
        assert (root / rel).read_text(encoding="utf-8") == content

    # Before any fix: file checks fail, with or without a test result.
    before = grade(benchmark, root, None)
    assert before["passed"] is False
    assert [c["name"] for c in before["checks"]] == [
        "file_contains:%s" % rel for rel in benchmark.verify_files]
    assert not all(c["passed"] for c in before["checks"])
    assert grade(benchmark, root,
                 {"exit_code": 0, "failed": 0})["passed"] is False

    _apply_all_replies(root, benchmark)

    after = grade(benchmark, root, None)
    assert after["passed"] is True
    assert all(c["passed"] and c["detail"] for c in after["checks"])
    assert grade(benchmark, root,
                 {"exit_code": 0, "failed": 0})["passed"] is True
    # A failing test result sinks an otherwise-fixed tree.
    failing = grade(benchmark, root, {"exit_code": 1, "failed": 1})
    assert failing["passed"] is False
    assert failing["checks"][-1]["name"] == "tests_pass"
    assert failing["checks"][-1]["passed"] is False
    assert grade(benchmark, root,
                 {"exit_code": 0, "failed": 2})["passed"] is False


def test_grade_missing_file_fails_cleanly(tmp_path):
    benchmark = _by_id("phase3-small-bug-fix")
    result = grade(benchmark, tmp_path / "empty", None)
    assert result["passed"] is False
    assert result["checks"][0]["passed"] is False
    assert "cannot read" in result["checks"][0]["detail"]


def test_debug_fixture_plan_alone_is_insufficient(tmp_path):
    benchmark = _by_id("phase3-failing-test-debug")
    root = materialize(benchmark, tmp_path / "debug")
    plan_reply, debug_reply = benchmark.scripted_replies

    _apply_reply(root, plan_reply)
    # Obvious off-by-one fix applied, but grading still fails and the
    # fixture tests still fail (missing ValueError validation).
    assert grade(benchmark, root, None)["passed"] is False
    assert _run_fixture_tests(root, benchmark).returncode != 0

    _apply_reply(root, debug_reply)
    assert grade(benchmark, root, None)["passed"] is True


# ----------------------------------------------------------------------
# Scripted edits really make each fixture's tests pass
# ----------------------------------------------------------------------

@pytest.mark.parametrize("benchmark", PHASE3_BENCHMARKS,
                         ids=lambda b: b.id)
def test_scripted_edits_make_fixture_tests_pass(benchmark, tmp_path):
    root = materialize(benchmark, tmp_path / benchmark.id)
    before = _run_fixture_tests(root, benchmark)
    if benchmark.id == "phase3-refactor":
        # Refactor preserves behaviour: tests pass before and after.
        assert before.returncode == 0, before.stdout
    else:
        assert before.returncode != 0, before.stdout

    _apply_all_replies(root, benchmark)
    after = _run_fixture_tests(root, benchmark)
    assert after.returncode == 0, after.stdout
    assert grade(benchmark, root,
                 {"exit_code": after.returncode, "failed": 0})["passed"]
