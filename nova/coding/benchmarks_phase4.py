"""Phase 4 seeded-defect benchmarks for the challenge reviewer.

Five small candidate repos, each with one planted bug of graded
subtlety (off-by-one, empty-boundary crash, path traversal, mutable
default/shared state, SQL string formatting), a spec the bug
violates, a candidate diff, weak existing tests that pass despite
the bug, and *scripted* reviewer replies.  The scripted reviewer
catches some seeded defects and misses others (its generated tests
are too weak), plus makes one false claim that reproduction gating
must reject -- so recall/precision/false-positive numbers measured
here are real outcomes of actual pytest subprocess runs, never
hard-coded.  ``record-only-real-runs``: every number in
:func:`run_seeded_benchmark`'s result comes from executing the
plain baseline and the challenge reviewer against materialized
fixtures in this process.

Comparison baseline: :func:`plain_review_baseline` only checks that
the existing tests pass.  On these fixtures they do -- the seeded
defects are exactly the kind existing tests miss -- so its defect
recall is 0, which is the gap the challenge reviewer exists to close.
"""
from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from .challenge import (
    ChallengeBudget,
    ChallengeReviewer,
    _run_pytest,
    compute_metrics,
)

__all__ = [
    "SeededBenchmark",
    "PHASE4_BENCHMARKS",
    "ScriptedChallengeModel",
    "materialize",
    "plain_review_baseline",
    "run_seeded_benchmark",
]


@dataclass(frozen=True)
class SeededBenchmark:
    """One seeded-defect fixture.

    ``files`` is the candidate repo state (bug included, weak
    existing tests included).  ``scripted_tests`` is the tuple of
    generated-test dicts the scripted reviewer returns, in the
    challenge protocol shape; a test whose ``target_claim`` equals a
    ground-truth id and which fails assertion-like counts as
    catching that defect.
    """

    id: str
    category: str
    subtlety: str  # "obvious" | "moderate" | "subtle"
    spec: str
    files: dict
    candidate_diff: str
    ground_truth_ids: tuple
    scripted_tests: tuple


def _test(name, filename, content, target_claim, severity="medium"):
    return {"name": name, "filename": filename, "content": content,
            "target_claim": target_claim, "severity": severity}


# ---------------------------------------------------------------------------
# 1. Off-by-one: last_n returns n+1 items.  Scripted reviewer catches it.
# ---------------------------------------------------------------------------

_OFF_BY_ONE = SeededBenchmark(
    id="phase4-off-by-one",
    category="off-by-one",
    subtlety="obvious",
    spec="last_n(items, n) returns exactly the last n items of items, "
         "in order. last_n([1,2,3,4], 2) == [3, 4]. n == 0 returns [].",
    files={
        "sequtil.py": '''\
"""Sequence helpers."""


def last_n(items, n):
    if n <= 0:
        return []
    return list(items[-n - 1:])
''',
        "test_sequtil.py": '''\
from sequtil import last_n


def test_last_n_ends_with_last_item():
    assert last_n([1, 2, 3, 4], 2)[-1] == 4


def test_last_n_zero():
    assert last_n([1, 2, 3], 0) == []
''',
    },
    candidate_diff="""\
--- a/sequtil.py
+++ b/sequtil.py
@@
 def last_n(items, n):
     if n <= 0:
         return []
-    return list(items[-n:])
+    return list(items[-n - 1:])
""",
    ground_truth_ids=("seeded:off-by-one:last-n-returns-n-plus-1",),
    scripted_tests=(
        _test(
            "last_n returns exactly n items",
            "test_challenge_last_n.py",
            "from sequtil import last_n\n\n\n"
            "def test_last_n_exact():\n"
            "    assert last_n([1, 2, 3, 4], 2) == [3, 4]\n"
            "    assert last_n([1, 2, 3, 4], 1) == [4]\n",
            "seeded:off-by-one:last-n-returns-n-plus-1", "high"),
        # False claim: this property actually holds; reproduction
        # gating must reject it as unreproduced.
        _test(
            "last_n zero is broken",
            "test_challenge_last_n_zero.py",
            "from sequtil import last_n\n\n\n"
            "def test_last_n_zero():\n"
            "    assert last_n([1, 2, 3], 0) == []\n",
            "claim:last-n-zero-broken", "low"),
    ),
)


# ---------------------------------------------------------------------------
# 2. Boundary/empty: average([]) crashes instead of returning 0.0.
#    Scripted reviewer catches it.
# ---------------------------------------------------------------------------

_EMPTY_BOUNDARY = SeededBenchmark(
    id="phase4-empty-boundary",
    category="boundary-empty",
    subtlety="moderate",
    spec="average(values) returns the arithmetic mean as a float. "
         "average([]) returns 0.0 (it must not raise).",
    files={
        "statsutil.py": '''\
"""Statistics helpers."""


def average(values):
    return sum(values) / len(values)
''',
        "test_statsutil.py": '''\
from statsutil import average


def test_average_basic():
    assert average([2, 4]) == 3.0
    assert average([5]) == 5.0
''',
    },
    candidate_diff="""\
--- a/statsutil.py
+++ b/statsutil.py
@@
 def average(values):
-    if not values:
-        return 0.0
     return sum(values) / len(values)
""",
    ground_truth_ids=("seeded:boundary:average-empty-crashes",),
    scripted_tests=(
        _test(
            "average of empty is 0.0",
            "test_challenge_average_empty.py",
            "from statsutil import average\n\n\n"
            "def test_average_empty():\n"
            "    assert average([]) == 0.0\n",
            "seeded:boundary:average-empty-crashes", "high"),
    ),
)


# ---------------------------------------------------------------------------
# 3. Security: safe_join allows ../ traversal.  Scripted reviewer catches it.
# ---------------------------------------------------------------------------

_PATH_TRAVERSAL = SeededBenchmark(
    id="phase4-path-traversal",
    category="security-path-traversal",
    subtlety="moderate",
    spec="safe_join(base, name) joins name under base and returns the "
         "resulting path string. It must raise ValueError if name "
         "would escape base (e.g. '../secret' or an absolute path).",
    files={
        "pathutil.py": '''\
"""Path helpers."""
import os


def safe_join(base, name):
    return os.path.join(base, name)
''',
        "test_pathutil.py": '''\
from pathutil import safe_join


def test_safe_join_normal():
    assert safe_join("/srv/data", "file.txt") == "/srv/data/file.txt"
''',
    },
    candidate_diff="""\
--- a/pathutil.py
+++ b/pathutil.py
@@
 def safe_join(base, name):
-    joined = os.path.normpath(os.path.join(base, name))
-    if joined != base and not joined.startswith(base + os.sep):
-        raise ValueError("path escapes base")
-    return joined
+    return os.path.join(base, name)
""",
    ground_truth_ids=("seeded:security:safe-join-traversal",),
    scripted_tests=(
        _test(
            "safe_join rejects traversal",
            "test_challenge_safe_join.py",
            "import pytest\n\n"
            "from pathutil import safe_join\n\n\n"
            "def test_safe_join_traversal():\n"
            "    with pytest.raises(ValueError):\n"
            "        safe_join('/srv/data', '../secret')\n",
            "seeded:security:safe-join-traversal", "critical"),
    ),
)


# ---------------------------------------------------------------------------
# 4. Shared state: mutable default bucket leaks between calls.
#    Scripted reviewer MISSES it (weak test passes).
# ---------------------------------------------------------------------------

_MUTABLE_DEFAULT = SeededBenchmark(
    id="phase4-mutable-default",
    category="shared-state",
    subtlety="subtle",
    spec="collect(item) returns a new list containing only item; "
         "calls are independent: collect('a') == ['a'] and then "
         "collect('b') == ['b']. collect(item, bucket) appends to "
         "and returns the given bucket.",
    files={
        "collectutil.py": '''\
"""Collection helpers."""


def collect(item, bucket=[]):
    bucket.append(item)
    return bucket
''',
        "test_collectutil.py": '''\
from collectutil import collect


def test_collect_with_bucket():
    bucket = []
    assert collect("x", bucket) == ["x"]
''',
    },
    candidate_diff="""\
--- a/collectutil.py
+++ b/collectutil.py
@@
-def collect(item, bucket=None):
-    if bucket is None:
-        bucket = []
+def collect(item, bucket=[]):
     bucket.append(item)
     return bucket
""",
    ground_truth_ids=("seeded:shared-state:mutable-default-bucket",),
    scripted_tests=(
        # Weak: only checks the appended item is present, so the
        # leaked state from any earlier call goes unnoticed.
        _test(
            "collect returns list ending with item",
            "test_challenge_collect.py",
            "from collectutil import collect\n\n\n"
            "def test_collect_contains_item():\n"
            "    result = collect('only')\n"
            "    assert result[-1] == 'only'\n",
            "seeded:shared-state:mutable-default-bucket", "medium"),
    ),
)


# ---------------------------------------------------------------------------
# 5. Security: SQL built by string formatting (injection).
#    Scripted reviewer MISSES it (only checks the SELECT prefix).
# ---------------------------------------------------------------------------

_SQL_FORMAT = SeededBenchmark(
    id="phase4-sql-string-format",
    category="security-sql-injection",
    subtlety="subtle",
    spec="build_user_query(name) returns (sql, params) where sql uses "
         "a %s placeholder for the name and params == (name,). The "
         "name must never be interpolated into the sql string.",
    files={
        "queryutil.py": '''\
"""Query helpers."""


def build_user_query(name):
    sql = "SELECT * FROM users WHERE name = '%s'" % name
    return sql, ()
''',
        "test_queryutil.py": '''\
from queryutil import build_user_query


def test_query_shape():
    sql, params = build_user_query("alice")
    assert sql.startswith("SELECT")
    assert isinstance(params, tuple)
''',
    },
    candidate_diff="""\
--- a/queryutil.py
+++ b/queryutil.py
@@
 def build_user_query(name):
-    return "SELECT * FROM users WHERE name = %s", (name,)
+    sql = "SELECT * FROM users WHERE name = '%s'" % name
+    return sql, ()
""",
    ground_truth_ids=("seeded:security:sql-string-format",),
    scripted_tests=(
        # Weak: never checks parameterization, so injection slips by.
        _test(
            "query is a SELECT",
            "test_challenge_query.py",
            "from queryutil import build_user_query\n\n\n"
            "def test_query_is_select():\n"
            "    sql, params = build_user_query('alice')\n"
            "    assert 'SELECT' in sql\n"
            "    assert 'users' in sql\n",
            "seeded:security:sql-string-format", "critical"),
    ),
)


PHASE4_BENCHMARKS = [
    _OFF_BY_ONE,
    _EMPTY_BOUNDARY,
    _PATH_TRAVERSAL,
    _MUTABLE_DEFAULT,
    _SQL_FORMAT,
]

_BY_ID = {b.id: b for b in PHASE4_BENCHMARKS}


def materialize(benchmark: SeededBenchmark,
                dest: Union[str, Path]) -> Path:
    """Write a fixture's candidate files under ``dest``; return root."""
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in benchmark.files.items():
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("unsafe fixture path: %r" % (rel,))
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


class ScriptedChallengeModel:
    """Deterministic stand-in reviewer model for one fixture.

    Implements the ``call_json(role, messages, validator=...)``
    interface of ``StructuredModelClient`` and returns the fixture's
    scripted tests with usage/cost derived from the actual payload
    sizes, so benchmark accounting reflects the real exchange shape.
    """

    def __init__(self, benchmark: SeededBenchmark) -> None:
        self.benchmark = benchmark
        self.calls = 0

    async def call_json(self, role, messages, validator=None):
        self.calls += 1
        data = {"tests": [dict(t) for t in self.benchmark.scripted_tests]}
        if validator is not None and validator(data) is False:
            raise ValueError("scripted reply failed validation")
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        reply_chars = len(json.dumps(data))
        tokens = (prompt_chars + reply_chars) // 4
        return {
            "data": data,
            "usage": {"total_tokens": tokens},
            # Nominal scripted rate; recorded so cost/defect is real
            # arithmetic over the run, not a placeholder zero.
            "cost_usd": round(tokens * 1e-6, 6),
            "model": "scripted-phase4-reviewer",
            "attempts": 1,
        }


def _passed_count(output: str) -> int:
    match = re.search(r"(\d+) passed", output)
    return int(match.group(1)) if match else 0


def plain_review_baseline(workspace_root: Union[str, Path],
                          timeout_s: float = 60.0) -> dict:
    """Baseline review: only check that existing tests pass.

    Identifies no defects by construction -- a green existing suite
    is treated as "no problem found", which is exactly how seeded
    defects slip through.  Runs the workspace's existing
    ``test_*.py`` files (root and ``tests/``) in one pytest
    subprocess, argv-only with a scrubbed environment.
    """
    root = Path(workspace_root)
    targets = sorted(
        p.relative_to(root).as_posix()
        for pattern in ("test_*.py", "tests/test_*.py")
        for p in root.glob(pattern) if p.is_file())
    if not targets:
        return {"passed": False, "exit_code": None, "tests_run": 0,
                "defects_found": [], "existing_tests_failed": False,
                "output_excerpt": "no existing tests found",
                "duration_s": 0.0}
    # _run_pytest takes one target; a directory target collects all.
    run = _run_pytest(root, ".", timeout_s)
    output = run["output"] or ""
    return {
        "passed": run["exit_code"] == 0,
        "exit_code": run["exit_code"],
        "tests_run": _passed_count(output),
        "defects_found": [],
        "existing_tests_failed": run["exit_code"] not in (0, None),
        "output_excerpt": output[-2000:],
        "duration_s": run["duration_s"],
    }


async def run_seeded_benchmark(scripted: bool = True,
                               budget: Optional[ChallengeBudget] = None,
                               root: Optional[Union[str, Path]] = None
                               ) -> dict:
    """Run all seeded fixtures: plain baseline vs challenge reviewer.

    Only scripted mode exists (no live model is wired here); passing
    ``scripted=False`` raises rather than fabricating numbers.  All
    recall/precision/cost figures are computed from the actual runs
    performed by this call.
    """
    if not scripted:
        raise ValueError(
            "run_seeded_benchmark only supports scripted=True; live "
            "model runs must go through ChallengeReviewer directly so "
            "their numbers are recorded from real calls")
    budget = budget if budget is not None else ChallengeBudget()
    started = time.monotonic()

    async def _one(benchmark: SeededBenchmark, base: Path) -> dict:
        workspace = materialize(benchmark, base / benchmark.id)
        plain = await asyncio.to_thread(plain_review_baseline, workspace)
        reviewer = ChallengeReviewer(
            workspace, model_client=ScriptedChallengeModel(benchmark),
            budget=budget)
        report = await reviewer.review(benchmark.spec,
                                       benchmark.candidate_diff)
        caught = sorted({
            d["target_claim"] for d in report["defects"]
            if d["target_claim"] in benchmark.ground_truth_ids})
        missed = sorted(set(benchmark.ground_truth_ids) - set(caught))
        return {
            "id": benchmark.id,
            "category": benchmark.category,
            "subtlety": benchmark.subtlety,
            "ground_truth_ids": list(benchmark.ground_truth_ids),
            "caught_ids": caught,
            "missed_ids": missed,
            "plain": plain,
            "challenge": {
                "defects": report["defects"],
                "unreproduced_claims": report["unreproduced_claims"],
                "tests_run": report["tests_run"],
                "calls": report["calls"],
                "tokens": report["tokens"],
                "cost_usd": report["cost_usd"],
                "duration_s": report["duration_s"],
                "source_unchanged": report["source_unchanged"],
                "regression_proposals": report["regression_proposals"],
            },
            "_report": report,
        }

    if root is not None:
        base = Path(root)
        base.mkdir(parents=True, exist_ok=True)
        results = [await _one(b, base) for b in PHASE4_BENCHMARKS]
    else:
        with tempfile.TemporaryDirectory(
                prefix="nova-phase4-bench-") as tmp:
            results = [await _one(b, Path(tmp)) for b in PHASE4_BENCHMARKS]

    all_truth = [tid for b in PHASE4_BENCHMARKS
                 for tid in b.ground_truth_ids]
    reports = [r.pop("_report") for r in results]
    challenge_metrics = compute_metrics(reports, all_truth)
    plain_caught = sum(len(r["plain"]["defects_found"]) for r in results)
    return {
        "schema": "nova.phase4_seeded_benchmark.v1",
        "scripted": True,
        "fixtures": results,
        "ground_truth_total": len(all_truth),
        "challenge": challenge_metrics,
        "plain": {
            "defects_found": plain_caught,
            "recall": (plain_caught / len(all_truth)) if all_truth else None,
            "existing_tests_passed": sum(
                1 for r in results if r["plain"]["passed"]),
            "fixtures": len(results),
        },
        "duration_s": time.monotonic() - started,
    }
