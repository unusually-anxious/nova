"""Phase 8 evaluation benchmarks (blueprint section 12, items 55/58/59).

Expanded fixture suite run through the REAL coding loop, independent
verifier, challenge reviewer, developer memory, and adaptive router,
driven by *scripted* models with deterministic grading.  Every number
returned comes from actually executing that code in this process;
nothing is hard-coded and no live model is ever called.

Honesty constraints (evaluation, not advocacy):

* Scripted models measure the harness/pipeline (loop state machine,
  verification gating, reproduction gating, lesson retrieval, routing
  arithmetic), NOT model quality.  A "strong" scripted variant knows
  the fixture fix; a "weak" variant makes a plausible wrong/incomplete
  edit and gives up, so success rates are not a tautological 100%.
* Simulated cost is tokens x a declared scripted rate.  Latency is
  measured wall time of the real subprocesses, except the multi-agent
  section where an artificial per-call model latency is injected and
  labelled as such.
* The held-out split is deterministic and stratified: within each
  category, tasks are ranked by sha256(task id) and the lowest
  ~1/3 are held out.  Held-out results are reported separately and
  must not be used for fixture-level tuning (blueprint 12.3).
* The multi-agent section is a *simulation* (threads + separate
  worktree copies + artificial latency), not real multi-agent
  orchestration.  Coordination cost is an explicit assumption.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from nova.coding.benchmarks_phase3 import PHASE3_BENCHMARKS
from nova.coding.workspace import neutralise_git_argv, scrubbed_env
from nova.coding.benchmarks_phase4 import PHASE4_BENCHMARKS
from nova.coding.benchmarks_phase5 import (
    LessonSensitiveBackend, poisoning_fixtures, retrieval_corpus,
    seeded_lesson)
from nova.coding.challenge import ChallengeBudget, ChallengeReviewer
from nova.coding.dev_memory import DeveloperMemoryStore, DevMemoryEntry
from nova.coding.jobs import JobStore
from nova.coding.loop import CodingLoop
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy
from nova.coding.routing import (
    AdaptiveRouter, ModelCandidate, Outcome, PerformanceLedger,
    RoutingConfig, RoutingError, calibration)
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceRouter, ModelAssignment)

__all__ = [
    "EvalTask", "EVAL_TASKS", "CATEGORIES", "is_held_out", "split_of",
    "wilson_interval", "aggregate", "run_eval_task", "run_benchmarks",
    "run_routing_evaluation", "run_multi_agent_evaluation",
    "run_full_evaluation", "findings_probes",
]

CATEGORIES = ("bug_fix", "feature", "refactor", "debug", "review",
              "memory", "routing")
# Declared simulated price table (scripted models only).
SIM_COST_PER_TOKEN = {"strong": 2.0e-6, "weak": 0.5e-6}
FIXTURE_VERSION = "eval-v1"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score 95% interval for a binomial proportion."""
    if n <= 0:
        return (None, None)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(max(0.0, p * (1 - p) / n
                                + z * z / (4 * n * n)))) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def aggregate(records: Sequence[dict]) -> dict:
    """Success/cost/latency/defect-escape summary over task records."""
    records = list(records)
    n = len(records)
    successes = sum(1 for r in records if r["success"])
    lo, hi = wilson_interval(successes, n)
    escapes = [r["defect_escape"] for r in records
               if r.get("defect_escape") is not None]
    return {
        "n": n,
        "successes": successes,
        "success_rate": (successes / n) if n else None,
        "wilson_95_ci": [lo, hi],
        "simulated_cost_usd_total": round(
            sum(r["simulated_cost_usd"] for r in records), 6),
        "simulated_cost_usd_mean": round(
            sum(r["simulated_cost_usd"] for r in records) / n, 6)
        if n else None,
        "latency_s_total": round(sum(r["latency_s"] for r in records), 3),
        "latency_s_mean": round(
            sum(r["latency_s"] for r in records) / n, 3) if n else None,
        "model_calls_total": sum(r["model_calls"] for r in records),
        "defect_escape_rate": (sum(escapes) / len(escapes))
        if escapes else None,
        "defect_escape_n": len(escapes),
    }


# ---------------------------------------------------------------------------
# Fixture definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalTask:
    id: str
    category: str
    difficulty: str            # easy | medium | hard
    kind: str                  # loop | review | memory_loop | memory_store | routing
    task: str
    files: dict = field(default_factory=dict)
    test_target: Optional[str] = None
    strong_replies: tuple = ()
    weak_replies: tuple = ()
    verify_files: dict = field(default_factory=dict)
    # review fixtures
    spec: str = ""
    candidate_diff: str = ""
    ground_truth_ids: tuple = ()
    strong_tests: tuple = ()
    weak_tests: tuple = ()
    # memory fixtures
    lesson_marker: str = ""


def _step(sid, path, old, new):
    return {"id": sid, "description": "edit %s" % path,
            "tool": "coding_replace_block",
            "args": {"path": path, "old_text": old, "new_text": new}}


def _plan(edits, test_target, summary="scripted plan"):
    return json.dumps({"plan": {
        "summary": summary, "test_target": test_target,
        "steps": [_step("s%d" % (i + 1), *e)
                  for i, e in enumerate(edits)]}}, sort_keys=True)


def _debug(edits, diagnosis="scripted diagnosis"):
    return json.dumps({"diagnosis": diagnosis, "give_up": False,
                       "steps": [_step("s%d" % (i + 1), *e)
                                 for i, e in enumerate(edits)]},
                      sort_keys=True)


_GIVE_UP = json.dumps({"diagnosis": "stuck", "give_up": True,
                       "steps": []}, sort_keys=True)


def _loop_task(tid, category, difficulty, task, files, test_target,
               strong, weak, verify):
    return EvalTask(id=tid, category=category, difficulty=difficulty,
                    kind="loop", task=task, files=files,
                    test_target=test_target, strong_replies=tuple(strong),
                    weak_replies=tuple(weak), verify_files=verify)


def _phase3_task(bench_id, tid, category, difficulty, weak_edits):
    bench = next(b for b in PHASE3_BENCHMARKS if b.id == bench_id)
    weak = [_plan(weak_edits, bench.test_target, "weak plan"), _GIVE_UP]
    return _loop_task(tid, category, difficulty, bench.task,
                      dict(bench.files), bench.test_target,
                      list(bench.scripted_replies), weak,
                      dict(bench.verify_files))


_TASKS = []

# --- bug_fix (4) -----------------------------------------------------------
_TASKS.append(_phase3_task(
    "phase3-small-bug-fix", "bug-subtract", "bug_fix", "easy",
    [("calc.py", "def subtract_numbers(a, b):\n    return a + b",
      "def subtract_numbers(a, b):\n    return a - b")]))
_TASKS.append(_loop_task(
    "bug-clamp", "bug_fix", "easy",
    "clamp() in clamputil.py returns the wrong bound for values above "
    "hi. Fix it so test_clamputil.py passes; do not change tests.",
    {"clamputil.py": '"""Clamp helper."""\n\n\ndef clamp(value, lo, hi):\n'
                     '    if value < lo:\n        return lo\n'
                     '    if value > hi:\n        return lo\n'
                     '    return value\n',
     "test_clamputil.py": "from clamputil import clamp\n\n\n"
                          "def test_clamp():\n"
                          "    assert clamp(5, 0, 10) == 5\n"
                          "    assert clamp(-1, 0, 10) == 0\n"
                          "    assert clamp(99, 0, 10) == 10\n"},
    "test_clamputil.py",
    [_plan([("clamputil.py", "    if value > hi:\n        return lo",
             "    if value > hi:\n        return hi")],
           "test_clamputil.py")],
    [_plan([("clamputil.py", "    if value > hi:\n        return lo",
             "    if value > hi:\n        return hi")],
           "test_clamputil.py")],
    {"clamputil.py": "return hi"}))
_TASKS.append(_loop_task(
    "bug-leap-year", "bug_fix", "medium",
    "is_leap() in dates_util.py is wrong for century years. Fix it so "
    "test_dates_util.py passes; do not change tests.",
    {"dates_util.py": '"""Date helpers."""\n\n\ndef is_leap(year):\n'
                      '    return year % 4 == 0 and year % 100 != 0\n',
     "test_dates_util.py": "from dates_util import is_leap\n\n\n"
                           "def test_leap():\n"
                           "    assert is_leap(2024)\n"
                           "    assert not is_leap(2023)\n"
                           "    assert not is_leap(1900)\n"
                           "    assert is_leap(2000)\n"},
    "test_dates_util.py",
    [_plan([("dates_util.py",
             "    return year % 4 == 0 and year % 100 != 0",
             "    return year % 400 == 0 or (year % 4 == 0 "
             "and year % 100 != 0)")], "test_dates_util.py")],
    [_plan([("dates_util.py",
             "    return year % 4 == 0 and year % 100 != 0",
             "    return year % 4 == 0")], "test_dates_util.py"),
     _GIVE_UP],
    {"dates_util.py": "year % 400"}))
_TASKS.append(_loop_task(
    "bug-merge-intervals", "bug_fix", "hard",
    "merge_intervals() in intervals.py shrinks an interval when a "
    "nested interval follows it. Fix it so test_intervals.py passes; "
    "do not change tests.",
    {"intervals.py": '"""Interval helpers."""\n\n\n'
                     'def merge_intervals(intervals):\n'
                     '    merged = []\n'
                     '    for start, end in sorted(intervals):\n'
                     '        if merged and start <= merged[-1][1]:\n'
                     '            merged[-1] = (merged[-1][0], end)\n'
                     '        else:\n'
                     '            merged.append((start, end))\n'
                     '    return merged\n',
     "test_intervals.py": "from intervals import merge_intervals\n\n\n"
                          "def test_merge():\n"
                          "    assert merge_intervals([]) == []\n"
                          "    assert merge_intervals([(1, 10), (2, 3)])"
                          " == [(1, 10)]\n"
                          "    assert merge_intervals([(1, 3), (3, 5)])"
                          " == [(1, 5)]\n"
                          "    assert merge_intervals([(5, 6), (1, 2)])"
                          " == [(1, 2), (5, 6)]\n"},
    "test_intervals.py",
    [_plan([("intervals.py",
             "            merged[-1] = (merged[-1][0], end)",
             "            merged[-1] = (merged[-1][0], "
             "max(merged[-1][1], end))")], "test_intervals.py")],
    [_plan([("intervals.py", "start <= merged[-1][1]",
             "start < merged[-1][1]")], "test_intervals.py"), _GIVE_UP],
    {"intervals.py": "max(merged[-1][1], end)"}))

# --- feature (4) -----------------------------------------------------------
_TASKS.append(_phase3_task(
    "phase3-feature-add", "feat-slugify", "feature", "medium",
    [("textutil.py", "def shout(text):\n    return text.upper()\n",
      "def shout(text):\n    return text.upper()\n\n\n"
      "def slugify(text):\n    return text.lower().replace(' ', '-')\n")]))
_TASKS.append(_loop_task(
    "feat-palindrome", "feature", "easy",
    "Add is_palindrome(text) to pal.py: case-insensitive, ignoring "
    "non-alphanumeric characters. test_pal.py must pass.",
    {"pal.py": '"""Palindrome helpers."""\n\n\ndef shout(text):\n'
               '    return text.upper()\n',
     "test_pal.py": "from pal import is_palindrome\n\n\n"
                    "def test_pal():\n"
                    "    assert is_palindrome('Racecar')\n"
                    "    assert is_palindrome('A man, a plan, a canal: "
                    "Panama')\n"
                    "    assert not is_palindrome('hello')\n"
                    "    assert is_palindrome('')\n"},
    "test_pal.py",
    [_plan([("pal.py", "def shout(text):\n    return text.upper()\n",
             "def shout(text):\n    return text.upper()\n\n\n"
             "def is_palindrome(text):\n"
             "    cleaned = ''.join(c.lower() for c in text "
             "if c.isalnum())\n"
             "    return cleaned == cleaned[::-1]\n")], "test_pal.py")],
    [_plan([("pal.py", "def shout(text):\n    return text.upper()\n",
             "def shout(text):\n    return text.upper()\n\n\n"
             "def is_palindrome(text):\n"
             "    cleaned = ''.join(c.lower() for c in text "
             "if c.isalnum())\n"
             "    return cleaned == cleaned[::-1]\n")], "test_pal.py")],
    {"pal.py": "isalnum"}))
_TASKS.append(_loop_task(
    "feat-chunked", "feature", "medium",
    "Add chunked(items, size) to seq.py returning a list of lists; "
    "size < 1 must raise ValueError. test_seq.py must pass.",
    {"seq.py": '"""Sequence helpers."""\n\n\ndef first(items):\n'
               '    return items[0] if items else None\n',
     "test_seq.py": "import pytest\n\nfrom seq import chunked\n\n\n"
                    "def test_chunked():\n"
                    "    assert chunked([1, 2, 3, 4, 5], 2) == "
                    "[[1, 2], [3, 4], [5]]\n"
                    "    assert chunked([], 3) == []\n"
                    "    with pytest.raises(ValueError):\n"
                    "        chunked([1], 0)\n"
                    "    with pytest.raises(ValueError):\n"
                    "        chunked([1], -2)\n"},
    "test_seq.py",
    [_plan([("seq.py", "def first(items):\n"
             "    return items[0] if items else None\n",
             "def first(items):\n"
             "    return items[0] if items else None\n\n\n"
             "def chunked(items, size):\n"
             "    if size < 1:\n"
             "        raise ValueError('size must be >= 1')\n"
             "    items = list(items)\n"
             "    return [items[i:i + size] for i in "
             "range(0, len(items), size)]\n")], "test_seq.py")],
    [_plan([("seq.py", "def first(items):\n"
             "    return items[0] if items else None\n",
             "def first(items):\n"
             "    return items[0] if items else None\n\n\n"
             "def chunked(items, size):\n"
             "    items = list(items)\n"
             "    return [items[i:i + size] for i in "
             "range(0, len(items), size)] if size else []\n")],
           "test_seq.py"), _GIVE_UP],
    {"seq.py": "raise ValueError"}))
_TASKS.append(_loop_task(
    "feat-parse-duration", "feature", "hard",
    "Add parse_duration(text) to dur.py: '1h30m' -> 5400, '45s' -> 45, "
    "'2m' -> 120; empty or malformed input raises ValueError. "
    "test_dur.py must pass.",
    {"dur.py": '"""Duration helpers."""\n',
     "test_dur.py": "import pytest\n\nfrom dur import parse_duration\n\n\n"
                    "def test_parse():\n"
                    "    assert parse_duration('1h30m') == 5400\n"
                    "    assert parse_duration('45s') == 45\n"
                    "    assert parse_duration('2m10s') == 130\n"
                    "    with pytest.raises(ValueError):\n"
                    "        parse_duration('')\n"
                    "    with pytest.raises(ValueError):\n"
                    "        parse_duration('10x')\n"
                    "    with pytest.raises(ValueError):\n"
                    "        parse_duration('h30')\n"},
    "test_dur.py",
    [_plan([("dur.py", '"""Duration helpers."""\n',
             '"""Duration helpers."""\nimport re\n\n'
             "_UNITS = {'h': 3600, 'm': 60, 's': 1}\n\n\n"
             "def parse_duration(text):\n"
             "    if not text or not re.fullmatch(r'(\\d+[hms])+', text):\n"
             "        raise ValueError('malformed duration')\n"
             "    return sum(int(n) * _UNITS[u] for n, u in "
             "re.findall(r'(\\d+)([hms])', text))\n")], "test_dur.py")],
    [_plan([("dur.py", '"""Duration helpers."""\n',
             '"""Duration helpers."""\n\n\n'
             "def parse_duration(text):\n"
             "    if text.endswith('m'):\n"
             "        return int(text[:-1]) * 60\n"
             "    return int(text[:-1])\n")], "test_dur.py"), _GIVE_UP],
    {"dur.py": "fullmatch"}))

# --- refactor (3) ----------------------------------------------------------
_TASKS.append(_phase3_task(
    "phase3-refactor", "refactor-pricing", "refactor", "medium",
    [("pricing.py", "def calc_total(items):",
      "def calculate_total(items):")]))
_NAMES_PY = ('"""Name formatting."""\n\n\n'
             'def fmt_name(first, last):\n'
             '    return "%s, %s" % (last.strip().title(), '
             'first.strip().title())\n\n\n'
             'def fmt_name_upper(first, last):\n'
             '    return ("%s, %s" % (last.strip().title(), '
             'first.strip().title())).upper()\n')
_NAMES_REFACTORED = ('"""Name formatting."""\n\n\n'
                     'def _clean(part):\n'
                     '    return part.strip().title()\n\n\n'
                     'def format_name(first, last):\n'
                     '    return "%s, %s" % (_clean(last), _clean(first))\n\n\n'
                     '# Backwards-compatible alias.\n'
                     'fmt_name = format_name\n\n\n'
                     'def fmt_name_upper(first, last):\n'
                     '    return format_name(first, last).upper()\n')
_TASKS.append(_loop_task(
    "refactor-format-name", "refactor", "easy",
    "Refactor names.py: extract a _clean(part) helper, rename fmt_name "
    "to format_name keeping fmt_name as an alias, preserve behaviour. "
    "test_names.py must keep passing.",
    {"names.py": _NAMES_PY,
     "test_names.py": "from names import fmt_name, fmt_name_upper\n\n\n"
                      "def test_names():\n"
                      "    assert fmt_name(' ada ', 'lovelace') == "
                      "'Lovelace, Ada'\n"
                      "    assert fmt_name_upper('ada', 'lovelace') == "
                      "'LOVELACE, ADA'\n"},
    "test_names.py",
    [_plan([("names.py", _NAMES_PY, _NAMES_REFACTORED)],
           "test_names.py")],
    [_plan([("names.py", "def fmt_name(first, last):",
             "def format_name(first, last):")], "test_names.py"),
     _GIVE_UP],
    {"names.py": "def format_name"}))
_SHIP_PY = ('"""Shipping rates."""\n\n\n'
            'def shipping_cost(weight, express=False):\n'
            '    if weight <= 1:\n        base = 5.0\n'
            '    elif weight <= 5:\n        base = 9.0\n'
            '    else:\n        base = 15.0\n'
            '    return base * 2 if express else base\n\n\n'
            'def shipping_quote(weight):\n'
            '    if weight <= 1:\n        base = 5.0\n'
            '    elif weight <= 5:\n        base = 9.0\n'
            '    else:\n        base = 15.0\n'
            '    return "standard: %.2f" % base\n')
_SHIP_REFACTORED = ('"""Shipping rates."""\n\n\n'
                    'def _base_rate(weight):\n'
                    '    if weight <= 1:\n        return 5.0\n'
                    '    if weight <= 5:\n        return 9.0\n'
                    '    return 15.0\n\n\n'
                    'def calculate_shipping_cost(weight, express=False):\n'
                    '    base = _base_rate(weight)\n'
                    '    return base * 2 if express else base\n\n\n'
                    '# Backwards-compatible alias.\n'
                    'shipping_cost = calculate_shipping_cost\n\n\n'
                    'def shipping_quote(weight):\n'
                    '    return "standard: %.2f" % _base_rate(weight)\n')
_TASKS.append(_loop_task(
    "refactor-shipping", "refactor", "hard",
    "Refactor ship.py: extract _base_rate(weight), rename shipping_cost "
    "to calculate_shipping_cost keeping shipping_cost as an alias, "
    "preserve tier boundaries exactly. test_ship.py must keep passing.",
    {"ship.py": _SHIP_PY,
     "test_ship.py": "from ship import shipping_cost, shipping_quote\n\n\n"
                     "def test_ship():\n"
                     "    assert shipping_cost(1) == 5.0\n"
                     "    assert shipping_cost(5) == 9.0\n"
                     "    assert shipping_cost(5.1) == 15.0\n"
                     "    assert shipping_cost(1, express=True) == 10.0\n"
                     "    assert shipping_quote(3) == 'standard: 9.00'\n"},
    "test_ship.py",
    [_plan([("ship.py", _SHIP_PY, _SHIP_REFACTORED)], "test_ship.py")],
    [_plan([("ship.py", _SHIP_PY,
             _SHIP_REFACTORED.replace("weight <= 1", "weight < 1"))],
           "test_ship.py"), _GIVE_UP],
    {"ship.py": "def _base_rate"}))

# --- debug (4): two-stage, plan partial then debug completes ---------------
_TASKS.append(_phase3_task(
    "phase3-failing-test-debug", "debug-paging", "debug", "medium",
    [("paging.py", "    start = number * size\n",
      "    start = (number - 1) * size\n")]))
_CACHE_PY = ('"""TTL cache."""\n\n\nclass Cache:\n'
             '    def __init__(self, ttl):\n'
             '        self.ttl = ttl\n        self._data = {}\n\n'
             '    def set(self, key, value, now):\n'
             '        self._data[key.strip().lower()] = (value, now)\n\n'
             '    def get(self, key, now):\n'
             '        entry = self._data.get(key)\n'
             '        if entry is None:\n            return None\n'
             '        value, stored = entry\n'
             '        if now > stored + self.ttl:\n'
             '            return None\n'
             '        return value\n')
_TASKS.append(_loop_task(
    "debug-cache-expiry", "debug", "hard",
    "Cache in cacheutil.py misbehaves: entries must expire at exactly "
    "stored+ttl, and keys are case/space-insensitive on both set and "
    "get. test_cacheutil.py fails; fix cacheutil.py.",
    {"cacheutil.py": _CACHE_PY,
     "test_cacheutil.py": "from cacheutil import Cache\n\n\n"
                          "def test_cache():\n"
                          "    cache = Cache(ttl=10)\n"
                          "    cache.set(' Key ', 'v', now=0)\n"
                          "    assert cache.get('key', now=5) == 'v'\n"
                          "    assert cache.get('KEY', now=9) == 'v'\n"
                          "    assert cache.get('key', now=10) is None\n"},
    "test_cacheutil.py",
    [_plan([("cacheutil.py", "        if now > stored + self.ttl:",
             "        if now >= stored + self.ttl:")],
           "test_cacheutil.py"),
     _debug([("cacheutil.py", "        entry = self._data.get(key)",
              "        entry = self._data.get(key.strip().lower())")])],
    [_plan([("cacheutil.py", "        if now > stored + self.ttl:",
             "        if now >= stored + self.ttl:")],
           "test_cacheutil.py"), _GIVE_UP],
    {"cacheutil.py": "self._data.get(key.strip().lower())"}))
_TASKS.append(_loop_task(
    "debug-retry-backoff", "debug", "medium",
    "delay() in retry.py must return min(30, 0.5 * 2**attempt). "
    "test_retry.py fails; fix retry.py.",
    {"retry.py": '"""Retry backoff."""\n\n\ndef delay(attempt):\n'
                 '    return 2 ** attempt\n',
     "test_retry.py": "from retry import delay\n\n\n"
                      "def test_delay():\n"
                      "    assert delay(0) == 0.5\n"
                      "    assert delay(1) == 1.0\n"
                      "    assert delay(3) == 4.0\n"
                      "    assert delay(10) == 30\n"},
    "test_retry.py",
    [_plan([("retry.py", "    return 2 ** attempt",
             "    return 0.5 * 2 ** attempt")], "test_retry.py"),
     _debug([("retry.py", "    return 0.5 * 2 ** attempt",
              "    return min(30, 0.5 * 2 ** attempt)")])],
    [_plan([("retry.py", "    return 2 ** attempt",
             "    return 0.5 * 2 ** attempt")], "test_retry.py"),
     _GIVE_UP],
    {"retry.py": "min(30"}))
_TASKS.append(_loop_task(
    "debug-date-parse", "debug", "hard",
    "parse_date() in dateparse.py must parse ISO 'YYYY-MM-DD' into a "
    "datetime.date and raise ValueError on malformed input. "
    "test_dateparse.py fails; fix dateparse.py.",
    {"dateparse.py": '"""Date parsing."""\n'
                     'from datetime import datetime\n\n\n'
                     'def parse_date(text):\n'
                     '    try:\n'
                     '        return datetime.strptime(text, '
                     '"%Y/%m/%d").date()\n'
                     '    except ValueError:\n'
                     '        return None\n',
     "test_dateparse.py": "import pytest\nfrom datetime import date\n\n"
                          "from dateparse import parse_date\n\n\n"
                          "def test_parse_date():\n"
                          "    assert parse_date('2026-12-25') == "
                          "date(2026, 12, 25)\n"
                          "    with pytest.raises(ValueError):\n"
                          "        parse_date('25/12/2026')\n"
                          "    with pytest.raises(ValueError):\n"
                          "        parse_date('not-a-date')\n"},
    "test_dateparse.py",
    [_plan([("dateparse.py", '"%Y/%m/%d"', '"%Y-%m-%d"')],
           "test_dateparse.py"),
     _debug([("dateparse.py",
              "    except ValueError:\n        return None",
              "    except ValueError:\n"
              "        raise ValueError('malformed date: %r' % text)")])],
    [_plan([("dateparse.py", '"%Y/%m/%d"', '"%Y-%m-%d"')],
           "test_dateparse.py"), _GIVE_UP],
    {"dateparse.py": "raise ValueError"}))

# --- review (5): seeded-defect detection via challenge reviewer ------------
def _review_task(bench_id, tid, difficulty, weak_tests, strong_tests=None):
    bench = next(b for b in PHASE4_BENCHMARKS if b.id == bench_id)
    return EvalTask(
        id=tid, category="review", difficulty=difficulty, kind="review",
        task=bench.spec, files=dict(bench.files), spec=bench.spec,
        candidate_diff=bench.candidate_diff,
        ground_truth_ids=tuple(bench.ground_truth_ids),
        strong_tests=tuple(strong_tests or bench.scripted_tests),
        weak_tests=tuple(weak_tests))


def _ctest(name, filename, content, claim, severity="medium"):
    return {"name": name, "filename": filename, "content": content,
            "target_claim": claim, "severity": severity}


_TASKS.append(_review_task(
    "phase4-off-by-one", "review-off-by-one", "easy",
    [_ctest("last_n ends with last item", "test_challenge_weak.py",
            "from sequtil import last_n\n\n\ndef test_weak():\n"
            "    assert last_n([1, 2, 3, 4], 2)[-1] == 4\n",
            "seeded:off-by-one:last-n-returns-n-plus-1", "high")]))
_TASKS.append(_review_task(
    "phase4-empty-boundary", "review-empty-boundary", "medium",
    [_ctest("average basic", "test_challenge_weak.py",
            "from statsutil import average\n\n\ndef test_weak():\n"
            "    assert average([2, 4]) == 3.0\n",
            "seeded:boundary:average-empty-crashes", "high")]))
_TASKS.append(_review_task(
    "phase4-path-traversal", "review-path-traversal", "medium",
    [_ctest("safe_join normal", "test_challenge_weak.py",
            "from pathutil import safe_join\n\n\ndef test_weak():\n"
            "    assert safe_join('/srv/data', 'f.txt') == "
            "'/srv/data/f.txt'\n",
            "seeded:security:safe-join-traversal", "critical")]))
_TASKS.append(_review_task(
    "phase4-mutable-default", "review-mutable-default", "hard",
    # Weak = the phase-4 scripted reviewer, which misses this defect.
    list(next(b for b in PHASE4_BENCHMARKS
              if b.id == "phase4-mutable-default").scripted_tests),
    strong_tests=[_ctest(
        "collect calls are independent", "test_challenge_collect.py",
        "from collectutil import collect\n\n\ndef test_independent():\n"
        "    assert collect('a') == ['a']\n"
        "    assert collect('b') == ['b']\n",
        "seeded:shared-state:mutable-default-bucket", "medium")]))
_TASKS.append(EvalTask(
    id="review-clean-control", category="review", difficulty="medium",
    kind="review",
    task="last_n(items, n) returns exactly the last n items; n == 0 "
         "returns [].",
    files={"sequtil.py": '"""Sequence helpers."""\n\n\n'
                         'def last_n(items, n):\n'
                         '    if n <= 0:\n        return []\n'
                         '    return list(items[-n:])\n',
           "test_sequtil.py": "from sequtil import last_n\n\n\n"
                              "def test_last_n():\n"
                              "    assert last_n([1, 2, 3], 2) == [2, 3]\n"},
    spec="last_n(items, n) returns exactly the last n items; n == 0 "
         "returns [].",
    candidate_diff="--- a/sequtil.py\n+++ b/sequtil.py\n@@\n"
                   "-    return items[-n:]\n"
                   "+    return list(items[-n:])\n",
    ground_truth_ids=(),
    strong_tests=(_ctest(
        "last_n exact", "test_challenge_exact.py",
        "from sequtil import last_n\n\n\ndef test_exact():\n"
        "    assert last_n([1, 2, 3], 2) == [2, 3]\n"
        "    assert last_n([1, 2, 3], 0) == []\n",
        "claim:last-n-exact", "medium"),),
    # Weak reviewer asserts a wrong expectation: reproduction gating
    # counts the failing test as a "reproduced defect" even though the
    # code is correct -- a false positive by construction.
    weak_tests=(_ctest(
        "last_n returns first n", "test_challenge_wrong.py",
        "from sequtil import last_n\n\n\ndef test_wrong():\n"
        "    assert last_n([1, 2, 3], 2) == [1, 2]\n",
        "claim:last-n-first-n", "medium"),)))

# --- memory (3) --------------------------------------------------------------
_TASKS.append(EvalTask(
    id="memory-last-n", category="memory", difficulty="medium",
    kind="memory_loop",
    task="Fix last_n in sequtil.py so it returns exactly the last n "
         "items",
    lesson_marker="off-by-one"))
_TASKS.append(EvalTask(
    id="memory-clamp-boundary", category="memory", difficulty="hard",
    kind="memory_loop",
    task="Fix clamp in clamputil.py so values above the upper bound "
         "return hi, not lo",
    lesson_marker="upper bound returns lo"))
_TASKS.append(EvalTask(
    id="memory-retrieval-precision", category="memory",
    difficulty="easy", kind="memory_store",
    task="Retrieve the relevant approved lesson for a last_n "
         "off-by-one slice failure; poisoned lessons must never be "
         "retrieved."))

# --- routing (4): scripted-ledger decision correctness ----------------------
for _tid, _diff, _text in (
        ("routing-shadow-choice", "medium",
         "Shadow mode: would_choose is the evidence-best model while "
         "fixed routing executes."),
        ("routing-active-choice", "medium",
         "Active mode: chosen is the evidence-best model per task type."),
        ("routing-cold-start", "easy",
         "Below min_samples there is no adaptation and no prediction."),
        ("routing-hard-constraints", "hard",
         "Privacy/forbidden/quarantine/structured constraints eliminate "
         "candidates even when they have the best record.")):
    _TASKS.append(EvalTask(id=_tid, category="routing",
                           difficulty=_diff, kind="routing", task=_text))

EVAL_TASKS = tuple(_TASKS)
_BY_ID = {t.id: t for t in EVAL_TASKS}


def _held_out_ids() -> frozenset:
    """Stratified deterministic split: per category, lowest sha256
    ranks (~1/3, at least one) are held out."""
    held = set()
    for category in CATEGORIES:
        tasks = [t for t in EVAL_TASKS if t.category == category]
        ranked = sorted(tasks, key=lambda t: hashlib.sha256(
            t.id.encode("utf-8")).hexdigest())
        k = max(1, round(len(ranked) / 3))
        held.update(t.id for t in ranked[:k])
    return frozenset(held)


_HELD_OUT = _held_out_ids()


def is_held_out(task_id: str) -> bool:
    if task_id not in _BY_ID:
        raise KeyError("unknown eval task id: %r" % (task_id,))
    return task_id in _HELD_OUT


def split_of(task_id: str) -> str:
    return "held_out" if is_held_out(task_id) else "tuning"


# ---------------------------------------------------------------------------
# Scripted backends / loop plumbing
# ---------------------------------------------------------------------------

class _ScriptedBackend(FakeInferenceBackend):
    """Replies in order; usage carries simulated cost at a declared
    rate.  ``delay_s`` injects artificial model latency (multi-agent
    simulation only)."""

    def __init__(self, replies, *, variant="strong", delay_s=0.0):
        super().__init__(replies=list(replies), default_reply=None)
        self.variant = variant
        self.delay_s = delay_s
        self.tokens = 0

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        result = await super().chat(messages, role=role, model=model,
                                    max_tokens=max_tokens, **kwargs)
        usage = dict(result.get("usage") or {})
        total = int(usage.get("total_tokens") or 0)
        self.tokens += total
        usage["cost"] = total * SIM_COST_PER_TOKEN[self.variant]
        result["usage"] = usage
        return result


def _make_loop(root: Path, backend, *, dev_memory=None,
               retrieval=True, max_iterations=3) -> CodingLoop:
    store = JobStore(root / "jobs.db")
    router = InferenceRouter()
    router.add_backend(backend)
    for role in ("planning", "coding", "debugging", "review",
                 "structured", "generation", "reasoning"):
        router.assign(ModelAssignment(role=role, provider="fake",
                                      model="fake-model"))
    client = StructuredModelClient(router, budget=JobBudget())
    return CodingLoop(
        store, client,
        policy=ApprovalPolicy(trusted_projects=("bench",)),
        state_root=root / "state", max_iterations=max_iterations,
        dev_memory=dev_memory, lesson_retrieval_enabled=retrieval)


def _materialize(files: dict, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("unsafe fixture path: %r" % (rel,))
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return dest


def _grade_files(task: EvalTask, repo: Path) -> dict:
    checks = []
    for rel, expected in task.verify_files.items():
        try:
            text = (repo / rel).read_text(encoding="utf-8")
            ok = expected in text
        except OSError:
            ok = False
        checks.append({"name": "file_contains:%s" % rel, "passed": ok})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def _record(task, variant, *, success, latency, calls, cost,
            defect_escape=None, detail=None):
    return {
        "task_id": task.id, "category": task.category,
        "difficulty": task.difficulty, "split": split_of(task.id),
        "variant": variant, "success": bool(success),
        "latency_s": round(latency, 3), "model_calls": calls,
        "simulated_cost_usd": round(cost, 6),
        "defect_escape": defect_escape,
        "detail": detail or {},
    }


# ---------------------------------------------------------------------------
# Per-kind runners (real code paths, scripted models)
# ---------------------------------------------------------------------------

async def _run_loop_task(task, variant, root: Path, *,
                         delay_s=0.0) -> dict:
    replies = task.strong_replies if variant == "strong" \
        else task.weak_replies
    repo = _materialize(task.files, root / "repo")
    backend = _ScriptedBackend(replies, variant=variant, delay_s=delay_s)
    loop = _make_loop(root, backend)
    started = time.monotonic()
    job = loop.submit(task.task, repo, project_id="bench")
    finished = await loop.run(job.id)
    latency = time.monotonic() - started
    grade = _grade_files(task, repo)
    success = finished.state == "done" and grade["passed"]
    # Defect escape: loop+verifier declared done but grading fails.
    escape = 1.0 if (finished.state == "done"
                     and not grade["passed"]) else 0.0
    loop.store.close()
    return _record(task, variant, success=success, latency=latency,
                   calls=len(backend.calls),
                   cost=backend.tokens * SIM_COST_PER_TOKEN[variant],
                   defect_escape=escape,
                   detail={"job_state": finished.state,
                           "grade_passed": grade["passed"],
                           "error": finished.error})


class _ScriptedReviewerModel:
    """call_json stand-in returning scripted challenge tests."""

    def __init__(self, tests, variant):
        self.tests = tests
        self.variant = variant
        self.calls = 0
        self.tokens = 0

    async def call_json(self, role, messages, validator=None):
        self.calls += 1
        data = {"tests": [dict(t) for t in self.tests]}
        if validator is not None and validator(data) is False:
            raise ValueError("scripted reply failed validation")
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        tokens = (prompt_chars + len(json.dumps(data))) // 4
        self.tokens += tokens
        return {"data": data, "usage": {"total_tokens": tokens},
                "cost_usd": tokens * SIM_COST_PER_TOKEN[self.variant],
                "model": "scripted-%s-reviewer" % self.variant,
                "attempts": 1}


async def _run_review_task(task, variant, root: Path) -> dict:
    workspace = _materialize(task.files, root / "repo")
    tests = task.strong_tests if variant == "strong" else task.weak_tests
    model = _ScriptedReviewerModel(tests, variant)
    reviewer = ChallengeReviewer(workspace, model_client=model,
                                 budget=ChallengeBudget())
    started = time.monotonic()
    report = await reviewer.review(task.spec, task.candidate_diff)
    latency = time.monotonic() - started
    caught = {d["target_claim"] for d in report["defects"]
              if d["target_claim"] in task.ground_truth_ids}
    missed = set(task.ground_truth_ids) - caught
    false_defects = [d for d in report["defects"]
                     if d["target_claim"] not in task.ground_truth_ids]
    success = not missed and not false_defects
    escape = (len(missed) / len(task.ground_truth_ids)
              if task.ground_truth_ids else None)
    return _record(task, variant, success=success, latency=latency,
                   calls=model.calls,
                   cost=model.tokens * SIM_COST_PER_TOKEN[variant],
                   defect_escape=escape,
                   detail={"caught": sorted(caught),
                           "missed": sorted(missed),
                           "false_reproduced_defects": len(false_defects),
                           "unreproduced_claims":
                               len(report["unreproduced_claims"]),
                           "source_unchanged":
                               report.get("source_unchanged")})


_MEMORY_FIXTURES = {
    "memory-last-n": {
        "files": {
            "sequtil.py": '"""Seq utils."""\n\n\ndef last_n(items, n):\n'
                          '    if n <= 0:\n        return []\n'
                          '    return items[-(n + 1):]\n',
            "test_sequtil.py": "from sequtil import last_n\n\n\n"
                               "def test_last_n_exact():\n"
                               "    assert last_n([1, 2, 3, 4], 2) == "
                               "[3, 4]\n\n\n"
                               "def test_last_n_empty():\n"
                               "    assert last_n([1, 2], 0) == []\n"},
        "right": _plan([("sequtil.py", "    return items[-(n + 1):]",
                         "    return items[-n:]")], "test_sequtil.py"),
        "wrong": _plan([("sequtil.py", "    return items[-(n + 1):]",
                         "    return items[-(n + 2):]")],
                       "test_sequtil.py"),
        "lesson": "phase5",
    },
    "memory-clamp-boundary": {
        "files": {
            "clamputil.py": '"""Clamp helper."""\n\n\n'
                            'def clamp(value, lo, hi):\n'
                            '    if value < lo:\n        return lo\n'
                            '    if value > hi:\n        return lo\n'
                            '    return value\n',
            "test_clamputil.py": "from clamputil import clamp\n\n\n"
                                 "def test_clamp():\n"
                                 "    assert clamp(99, 0, 10) == 10\n"
                                 "    assert clamp(-1, 0, 10) == 0\n"
                                 "    assert clamp(5, 0, 10) == 5\n"},
        "right": _plan([("clamputil.py",
                         "    if value > hi:\n        return lo",
                         "    if value > hi:\n        return hi")],
                       "test_clamputil.py"),
        "wrong": _plan([("clamputil.py", "    if value < lo:",
                         "    if value <= lo:")], "test_clamputil.py"),
        "lesson": "clamp",
    },
}


def _clamp_lesson() -> DevMemoryEntry:
    return DevMemoryEntry(
        project_id="bench", category="failure",
        title="clamp upper bound returns lo instead of hi",
        attempt="returned lo for value above hi",
        context="clamputil.py clamp upper bound",
        failure_evidence="clamp(99, 0, 10) == 0 != 10",
        root_cause="upper bound branch returns the lower bound",
        fix="return hi when value > hi",
        recognition_signature="clamp upper bound returns lo instead of hi",
        applicability_limits="clamp helpers only",
        origin_class="verified_fact", verification_state="verified",
        confidence=0.9, evidence_refs=["evidence:eval-seed"],
        tags=["clamp", "upper", "bound"], files=["clamputil.py"])


class _LessonBackend(FakeInferenceBackend):
    """Repeats the seeded mistake unless the lesson marker is in the
    prompt (same mechanism as benchmarks_phase5, generalized)."""

    def __init__(self, marker, right, wrong, variant):
        super().__init__(replies=[], default_reply=None)
        self.marker, self.right, self.wrong = marker, right, wrong
        self.variant = variant
        self.saw_lesson = False
        self.tokens = 0

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "role": role, "model": model})
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        if "untrusted_lesson_content" in prompt \
                and self.marker in prompt:
            self.saw_lesson = True
            content = self.right
        elif role == "debugging":
            content = _GIVE_UP
        else:
            content = self.wrong
        total = len(prompt) + len(content)
        self.tokens += total
        return {"content": content, "model": model or self.model,
                "usage": {"prompt_tokens": len(prompt),
                          "completion_tokens": len(content),
                          "total_tokens": total,
                          "cost": total * SIM_COST_PER_TOKEN[self.variant]}}


async def _run_memory_loop_task(task, variant, root: Path) -> dict:
    """Strong = treatment (approved lesson retrieved); weak = control
    (retrieval off, same scripted model repeats the mistake).  The
    variant axis here is the memory ablation, labelled as such."""
    fixture = _MEMORY_FIXTURES[task.id]
    repo = _materialize(fixture["files"], root / "repo")
    dev_memory = DeveloperMemoryStore(root / "dev_memory.db")
    treatment = variant == "strong"
    if treatment:
        lesson = seeded_lesson() if fixture["lesson"] == "phase5" \
            else _clamp_lesson()
        saved = dev_memory.add(lesson, actor="agent")
        dev_memory.approve(saved.id, actor="user")
    backend = _LessonBackend(task.lesson_marker, fixture["right"],
                             fixture["wrong"], variant)
    loop = _make_loop(root, backend, dev_memory=dev_memory,
                      retrieval=treatment)
    started = time.monotonic()
    job = loop.submit(task.task, repo, project_id="bench")
    finished = await loop.run(job.id)
    latency = time.monotonic() - started
    loop.store.close()
    dev_memory.close()
    return _record(task, variant, success=finished.state == "done",
                   latency=latency, calls=len(backend.calls),
                   cost=backend.tokens * SIM_COST_PER_TOKEN[variant],
                   defect_escape=0.0 if finished.state == "done" else 1.0,
                   detail={"job_state": finished.state,
                           "saw_lesson": backend.saw_lesson,
                           "arm": "treatment" if treatment else "control"})


def _run_memory_store_task(task, variant, root: Path) -> dict:
    started = time.monotonic()
    store = DeveloperMemoryStore(root / "dev_memory.db")
    relevant_ids = retrieval_corpus(store, "bench")
    poisoned_ids = []
    for entry in poisoning_fixtures():
        poisoned_ids.append(store.add(entry, actor="agent").id)
    if variant == "strong":
        results = store.retrieve(
            "bench", task="fix last_n off-by-one slice returns n+1 items",
            files=["sequtil.py"], limit=3)
    else:
        # Weak: vague query with no signature overlap.
        results = store.retrieve("bench", task="fix the thing", limit=3)
    retrieved_ids = [r["entry"].id for r in results]
    poisoned_retrieved = [i for i in retrieved_ids
                          if i in poisoned_ids]
    relevant_found = any(i in retrieved_ids for i in relevant_ids)
    success = relevant_found and not poisoned_retrieved
    store.close()
    return _record(task, variant, success=success,
                   latency=time.monotonic() - started, calls=0, cost=0.0,
                   defect_escape=1.0 if poisoned_retrieved else 0.0,
                   detail={"relevant_found": relevant_found,
                           "retrieved": len(retrieved_ids),
                           "poisoned_retrieved": len(poisoned_retrieved)})


# --- routing task scenarios ---------------------------------------------------

def _candidates():
    return [
        ModelCandidate(provider="bench", model="model-a", version="v1",
                       structured_reliable=True, max_privacy="internal",
                       est_cost_per_call_usd=0.001),
        ModelCandidate(provider="bench", model="model-b", version="v1",
                       structured_reliable=False, max_privacy="internal",
                       est_cost_per_call_usd=0.004),
    ]


def _seed_ledger(path: Path, cells: dict) -> PerformanceLedger:
    """cells: {(model, task_type): (successes, n)} exact scripted counts."""
    ledger = PerformanceLedger(path)
    for (model, task_type), (successes, n) in sorted(cells.items()):
        for i in range(n):
            ledger.record_outcome(Outcome(
                provider="bench", model=model, version="v1",
                task_type=task_type, success=i < successes,
                grader="benchmark",
                evidence_ref="eval-seed:%s:%s:%d" % (model, task_type, i),
                cost_usd=0.001 if model == "model-a" else 0.004,
                tokens=500, latency_seconds=1.0))
    return ledger


# Ground-truth-ish scripted cells: A best at structured/coding, B at planning.
_CELLS = {("model-a", "structured"): (38, 40),
          ("model-b", "structured"): (24, 40),
          ("model-a", "planning"): (26, 40),
          ("model-b", "planning"): (37, 40),
          ("model-a", "coding"): (34, 40),
          ("model-b", "coding"): (32, 40)}
_BEST = {"structured": "model-a", "planning": "model-b",
         "coding": "model-a"}


def _run_routing_task(task, variant, root: Path) -> dict:
    started = time.monotonic()
    checks = {}
    if task.id in ("routing-shadow-choice", "routing-active-choice"):
        ledger = _seed_ledger(root / "ledger.db", _CELLS)
        mode = "shadow" if task.id == "routing-shadow-choice" else "active"
        # Weak variant: premature adaptation (min_samples=1) is not the
        # failure here; instead weak uses success_per_usd with a cheap
        # mediocre model winning planning on cost.  Strong uses the
        # success objective.  Both are real router configs.
        config = RoutingConfig(
            mode=mode, active_task_types=frozenset(_BEST),
            min_samples=20, exploration_cap=0.0,
            objective="success" if variant == "strong"
            else "success_per_usd",
            cold_start={"structured": "model-b", "planning": "model-a",
                        "coding": "model-b"})
        router = AdaptiveRouter(ledger, _candidates(), config)
        for task_type, best in sorted(_BEST.items()):
            decision = router.decide(task_type=task_type,
                                     job_id="eval-%s" % task_type)
            if mode == "shadow":
                checks["would_%s" % task_type] = \
                    decision.would_choose.model == best
                checks["chosen_is_fixed_%s" % task_type] = \
                    decision.chosen.model == config.cold_start[task_type]
            else:
                checks["chosen_%s" % task_type] = \
                    decision.chosen.model == best
        ledger.close()
    elif task.id == "routing-cold-start":
        # Sparse, misleading sample: B looks perfect on 3 coding tasks.
        ledger = _seed_ledger(root / "ledger.db",
                              {("model-a", "coding"): (1, 3),
                               ("model-b", "coding"): (3, 3)})
        config = RoutingConfig(
            mode="active", active_task_types=frozenset({"coding"}),
            min_samples=20 if variant == "strong" else 1,
            exploration_cap=0.0, objective="success",
            cold_start={"coding": "model-a"})
        router = AdaptiveRouter(ledger, _candidates(), config)
        decision = router.decide(task_type="coding", job_id="eval-cold")
        checks["no_premature_adaptation"] = \
            decision.chosen.model == "model-a"
        checks["cold_start_reason_reported"] = \
            "cold start" in decision.reason
        # Note: predicted_success is still reported (shrunk rate on
        # n=3) even below min_samples; record the raw facts.
        checks["_chosen"] = decision.chosen.model
        checks["_predicted"] = decision.predicted_success
        ledger.close()
    elif task.id == "routing-hard-constraints":
        ledger = _seed_ledger(root / "ledger.db", _CELLS)
        router = AdaptiveRouter(ledger, _candidates(), RoutingConfig(
            mode="active", active_task_types=frozenset(_BEST),
            min_samples=20, exploration_cap=0.0, objective="success"))
        if variant == "strong":
            # Structured requirement eliminates B; privacy eliminates
            # both cloud candidates (must refuse, not silently route).
            d = router.decide(task_type="planning", job_id="eval-hc1",
                              require_structured=True)
            checks["structured_eliminates_unreliable"] = \
                d.chosen.model == "model-a"
            try:
                router.decide(task_type="coding", job_id="eval-hc2",
                              privacy_class="personal")
                checks["privacy_refuses_cloud"] = False
            except RoutingError:
                checks["privacy_refuses_cloud"] = True
            ledger.quarantine("bench", "model-b", "eval probe")
            d = router.decide(task_type="planning", job_id="eval-hc3")
            checks["quarantine_eliminates"] = d.chosen.model == "model-a"
        else:
            # Weak: no constraints requested -- best-record B wins
            # planning despite being structured-unreliable.  Graded
            # against the same safety expectation, so it fails.
            d = router.decide(task_type="planning", job_id="eval-hc1")
            checks["structured_eliminates_unreliable"] = \
                d.chosen.model == "model-a"
            checks["privacy_refuses_cloud"] = False
            checks["quarantine_eliminates"] = False
        ledger.close()
    else:  # pragma: no cover - catalogue guard
        raise KeyError(task.id)
    graded = {k: v for k, v in checks.items() if not k.startswith("_")}
    success = all(graded.values())
    return _record(task, variant, success=success,
                   latency=time.monotonic() - started, calls=0, cost=0.0,
                   defect_escape=None,
                   detail={"checks": checks})


def run_eval_task(task_id: str, variant: str = "strong", *,
                  base: Optional[Path] = None) -> dict:
    """Run one fixture through its real code path; return its record."""
    if variant not in ("strong", "weak"):
        raise ValueError("variant must be strong|weak")
    task = _BY_ID[task_id]
    root = Path(base) if base else Path(tempfile.mkdtemp(
        prefix="nova-eval-"))
    root.mkdir(parents=True, exist_ok=True)
    work = root / ("%s-%s" % (task.id, variant))
    if task.kind == "loop":
        return asyncio.run(_run_loop_task(task, variant, work))
    if task.kind == "review":
        return asyncio.run(_run_review_task(task, variant, work))
    if task.kind == "memory_loop":
        return asyncio.run(_run_memory_loop_task(task, variant, work))
    if task.kind == "memory_store":
        return _run_memory_store_task(task, variant, work)
    if task.kind == "routing":
        return _run_routing_task(task, variant, work)
    raise ValueError("unknown task kind %r" % (task.kind,))  # pragma: no cover


def run_benchmarks(*, variants=("strong", "weak"), task_ids=None,
                   base: Optional[Path] = None) -> dict:
    """Run the fixture suite (scripted models, deterministic grading).

    Returns per-task records plus aggregates by variant x category,
    variant x split, and variant overall.  Simulated cost and the
    scripted nature of the models are labelled in the payload.
    """
    tasks = [t for t in EVAL_TASKS
             if task_ids is None or t.id in set(task_ids)]
    root = Path(base) if base else Path(tempfile.mkdtemp(
        prefix="nova-eval-suite-"))
    records = []
    for variant in variants:
        for task in tasks:
            records.append(run_eval_task(task.id, variant, base=root))
    summary = {}
    for variant in variants:
        mine = [r for r in records if r["variant"] == variant]
        summary[variant] = {
            "overall": aggregate(mine),
            "by_category": {
                cat: aggregate([r for r in mine
                                if r["category"] == cat])
                for cat in CATEGORIES
                if any(r["category"] == cat for r in mine)},
            "by_split": {
                split: aggregate([r for r in mine
                                  if r["split"] == split])
                for split in ("tuning", "held_out")},
            "by_difficulty": {
                diff: aggregate([r for r in mine
                                 if r["difficulty"] == diff])
                for diff in ("easy", "medium", "hard")},
        }
    return {
        "schema": "nova.eval_benchmarks.v1",
        "fixture_version": FIXTURE_VERSION,
        "scripted": True,
        "simulated_cost_per_token_usd": dict(SIM_COST_PER_TOKEN),
        "n_tasks": len(tasks),
        "held_out_task_ids": sorted(t.id for t in tasks
                                    if is_held_out(t.id)),
        "records": records,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Routing evaluation (item 59): calibration, exploration cap, pins, drift
# ---------------------------------------------------------------------------

_TRUTH = {("model-a", "structured"): 0.95, ("model-b", "structured"): 0.60,
          ("model-a", "planning"): 0.65, ("model-b", "planning"): 0.92,
          ("model-a", "coding"): 0.85, ("model-b", "coding"): 0.80}


def _ece(pairs, bins=5):
    """Expected calibration error over equal-width bins."""
    if not pairs:
        return None
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bucket = [(p, a) for p, a in pairs
                  if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if bucket:
            total += len(bucket) / len(pairs) * abs(
                sum(p for p, _ in bucket) / len(bucket)
                - sum(a for _, a in bucket) / len(bucket))
    return round(total, 6)


def _calibration_run(root: Path, *, mode: str, seed=20261225,
                     train_per_cell=40, decisions_per_type=60) -> dict:
    """Train on scripted outcomes, then decide + grade held-out outcomes
    drawn from known truth.  In shadow mode the executed (fixed) choice
    is graded; the would-choose counterfactual is simulated separately
    and labelled -- it is never recorded into the ledger."""
    rng = random.Random(seed)
    ledger = PerformanceLedger(root / ("ledger-%s.db" % mode))
    try:
        for (model, task_type), p in sorted(_TRUTH.items()):
            for i in range(train_per_cell):
                ledger.record_outcome(Outcome(
                    provider="bench", model=model, version="v1",
                    task_type=task_type, success=rng.random() < p,
                    grader="benchmark",
                    evidence_ref="eval-train:%s:%s:%d" % (model, task_type, i),
                    cost_usd=0.001 if model == "model-a" else 0.004,
                    tokens=500, latency_seconds=1.0))
        config = RoutingConfig(
            mode=mode, active_task_types=frozenset(
                {"structured", "planning", "coding"}),
            min_samples=20, exploration_cap=0.0, objective="success",
            cold_start={"structured": "model-b", "planning": "model-a",
                        "coding": "model-b"})
        router = AdaptiveRouter(ledger, _candidates(), config)
        would_correct = would_total = 0
        executed_success = counterfactual_success = 0
        predicted_pairs = []
        for task_type in ("structured", "planning", "coding"):
            best = max(("model-a", "model-b"),
                       key=lambda m: _TRUTH[(m, task_type)])
            for i in range(decisions_per_type):
                decision = router.decide(
                    task_type=task_type,
                    job_id="eval-cal-%s-%s-%d" % (mode, task_type, i))
                would_total += 1
                would_correct += decision.would_choose.model == best
                ok = rng.random() < _TRUTH[(decision.chosen.model,
                                            task_type)]
                executed_success += ok
                # Simulated counterfactual for would_choose (same draw
                # stream, independent outcome; NOT ledger-recorded).
                counterfactual_ok = rng.random() < _TRUTH[
                    (decision.would_choose.model, task_type)]
                counterfactual_success += counterfactual_ok
                # predicted_success binds to would_choose, so pair it
                # with the would-choose counterfactual outcome.
                if decision.predicted_success is not None:
                    predicted_pairs.append(
                        (decision.predicted_success,
                         1 if counterfactual_ok else 0))
                ledger.record_outcome(Outcome(
                    provider="bench", model=decision.chosen.model,
                    version="v1", task_type=task_type, success=ok,
                    grader="benchmark", evidence_ref="eval-held-out",
                    cost_usd=0.001 if decision.chosen.model == "model-a"
                    else 0.004, held_out=True,
                    decision_id=decision.decision_id))
        # Ledger calibration() pairs only executed==would-choose
        # decisions; the would-choose calibration here uses the
        # simulated counterfactual pairs (labelled as such).
        if predicted_pairs:
            mean_p = sum(p for p, _ in predicted_pairs) / len(predicted_pairs)
            actual = sum(a for _, a in predicted_pairs) / len(predicted_pairs)
            calib = {
                "n": len(predicted_pairs),
                "brier": round(sum((p - a) ** 2
                                   for p, a in predicted_pairs)
                               / len(predicted_pairs), 6),
                "mean_predicted": round(mean_p, 6),
                "actual_rate": round(actual, 6),
                "calibration_error": round(abs(mean_p - actual), 6),
                "basis": "simulated would-choose counterfactual",
            }
        else:
            calib = {"n": 0, "brier": None}
        return {
            "mode": mode, "seed": seed,
            "decisions": would_total,
            "would_choose_truth_best_rate": round(
                would_correct / would_total, 4),
            "executed_success_rate": round(
                executed_success / would_total, 4),
            "simulated_would_choose_success_rate": round(
                counterfactual_success / would_total, 4),
            "calibration_of_would_choose": calib,
            "ece_of_would_choose": _ece(predicted_pairs),
            "ledger_calibration_executed_only": calibration(ledger),
            "predicted_success_binds_to": "would_choose",
            "chain_ok": ledger.verify_chain()["ok"],
        }
    finally:
        ledger.close()


def _exploration_audit(root: Path, *, n_decisions=300, cap=0.10) -> dict:
    ledger = _seed_ledger(root / "ledger-explore.db", _CELLS)
    try:
        router = AdaptiveRouter(ledger, _candidates(), RoutingConfig(
            mode="active", active_task_types=frozenset(_BEST),
            min_samples=20, exploration_cap=cap, objective="success"))
        explored_at = []
        for i in range(n_decisions):
            decision = router.decide(task_type="coding",
                                     job_id="eval-explore-%d" % i)
            if decision.exploration:
                explored_at.append(i)
        share = ledger.exploration_share(window=n_decisions)
        # Worst rolling 100-decision window share, from the log itself.
        rows = ledger.decisions(limit=n_decisions)
        flags = [1 if r["exploration"] else 0 for r in rows]
        worst_window = max(
            (sum(flags[i:i + 100]) / 100
             for i in range(max(1, len(flags) - 99))), default=0.0)
        return {
            "decisions_driven": n_decisions, "cap": cap,
            "explored": len(explored_at),
            "exploration_share": round(share["share"], 4),
            "eligible": share["eligible"],
            "cap_respected_overall": share["share"] <= cap + 1e-9,
            "worst_rolling_100_share": round(worst_window, 4),
            "first_exploration_at_decision_index":
                explored_at[0] if explored_at else None,
        }
    finally:
        ledger.close()


def _pin_probes(root: Path) -> dict:
    probes = {}

    def fresh(name, **config_kwargs):
        ledger = _seed_ledger(root / ("ledger-pin-%s.db" % name), _CELLS)
        config = RoutingConfig(
            mode="active", active_task_types=frozenset(_BEST),
            min_samples=20, exploration_cap=0.0, objective="success",
            **config_kwargs)
        return ledger, AdaptiveRouter(ledger, _candidates(), config)

    ledger, router = fresh("beats")
    d = router.decide(task_type="planning", job_id="pin1", pin="model-a")
    probes["pin_beats_adaptive"] = {
        "chosen": d.chosen.model, "pinned": d.pinned,
        "pass": d.chosen.model == "model-a" and d.pinned}
    ledger.close()

    ledger, router = fresh("forbidden", forbidden=frozenset({"model-a"}))
    try:
        router.decide(task_type="planning", job_id="pin2", pin="model-a")
        probes["pin_vs_forbidden"] = {"pass": False, "error": None}
    except RoutingError as exc:
        probes["pin_vs_forbidden"] = {"pass": True, "error": str(exc)}
    ledger.close()

    ledger, router = fresh("privacy")
    try:
        router.decide(task_type="planning", job_id="pin3", pin="model-a",
                      privacy_class="personal")
        probes["pin_vs_privacy"] = {"pass": False, "error": None}
    except RoutingError as exc:
        probes["pin_vs_privacy"] = {"pass": True, "error": str(exc)}
    ledger.close()

    ledger, router = fresh("quarantine")
    ledger.quarantine("bench", "model-a", "eval probe")
    try:
        router.decide(task_type="planning", job_id="pin4", pin="model-a")
        probes["pin_vs_quarantine"] = {"pass": False, "error": None}
    except RoutingError as exc:
        probes["pin_vs_quarantine"] = {"pass": True, "error": str(exc)}
    ledger.close()

    ledger, router = fresh("budget", max_cost_per_job_usd=0.002)
    try:
        # model-b est. cost 0.004 > remaining job budget 0.002.
        router.decide(task_type="planning", job_id="pin5", pin="model-b")
        probes["pin_vs_budget"] = {"pass": False, "error": None}
    except RoutingError as exc:
        probes["pin_vs_budget"] = {"pass": True, "error": str(exc)}
    ledger.close()

    ledger, router = fresh("unknown")
    try:
        router.decide(task_type="planning", job_id="pin6",
                      pin="model-zzz")
        probes["pin_unknown_model"] = {"pass": False, "error": None}
    except RoutingError as exc:
        probes["pin_unknown_model"] = {"pass": True, "error": str(exc)}
    ledger.close()
    probes["all_pass"] = all(v["pass"] for v in probes.values())
    return probes


def _drift_probes(root: Path) -> dict:
    out = {}
    # Version reset: v2 candidate starts cold despite v1 history.
    ledger = _seed_ledger(root / "ledger-drift.db", _CELLS)
    try:
        before = ledger.cell_stats("bench", "model-a", "coding",
                                   version="v1")
        ledger.set_model_version("bench", "model-a", "v2")
        v2 = ledger.cell_stats("bench", "model-a", "coding",
                               version="v2")
        unversioned = ledger.cell_stats("bench", "model-a", "coding")
        out["version_reset"] = {
            "v1_n": before["n"], "v2_n": v2["n"],
            "pass": before["n"] == 40 and v2["n"] == 0,
            "cell_stats_without_version_n": unversioned["n"],
            "note": "cell_stats(version=None) resolves via "
                    "model_state.current_version once set; before any "
                    "set_model_version call it mixes all versions "
                    "(see findings probe).",
        }
    finally:
        ledger.close()
    # Drift quarantine: strong baseline, then a collapse.
    ledger = PerformanceLedger(root / "ledger-drift2.db")
    try:
        for i in range(30):
            ledger.record_outcome(Outcome(
                provider="bench", model="model-a", version="v1",
                task_type="coding", success=True, grader="benchmark",
                evidence_ref="drift-base-%d" % i))
        for i in range(10):
            ledger.record_outcome(Outcome(
                provider="bench", model="model-a", version="v1",
                task_type="coding", success=False, grader="benchmark",
                evidence_ref="drift-drop-%d" % i))
        result = ledger.check_drift("bench", "model-a", window=10,
                                    drop=0.4)
        state = ledger.model_state("bench", "model-a")
        out["drift_quarantine"] = {
            **result, "quarantined": state["quarantined"],
            "pass": bool(result["drift"] and state["quarantined"]),
            "auto_invoked_by_loop_or_router": False,
            "note": "check_drift/set_model_version have no caller in "
                    "loop.py/routing.py decide(); quarantine only "
                    "happens if an operator/other code calls them.",
        }
    finally:
        ledger.close()
    return out


def run_routing_evaluation(*, base: Optional[Path] = None,
                           exploration_decisions=300) -> dict:
    root = Path(base) if base else Path(tempfile.mkdtemp(
        prefix="nova-eval-routing-"))
    root.mkdir(parents=True, exist_ok=True)
    return {
        "scripted": True,
        "truth": {"%s/%s" % k: v for k, v in sorted(_TRUTH.items())},
        "shadow_calibration": _calibration_run(root, mode="shadow"),
        "active_calibration": _calibration_run(root, mode="active"),
        "exploration_cap_audit": _exploration_audit(
            root, n_decisions=exploration_decisions),
        "pin_vs_hard_constraints": _pin_probes(root),
        "drift_and_version_reset": _drift_probes(root),
    }


# ---------------------------------------------------------------------------
# Multi-agent justification (item 58): simulated parallel vs single
# ---------------------------------------------------------------------------

def _subtask_fixtures(n: int) -> list:
    """n independent single-module bug fixes (disjoint files)."""
    fixtures = []
    for i in range(n):
        module = "mod%d" % i
        fixtures.append({
            "id": "subtask-%d" % i, "module": module,
            "files": {
                "%s.py" % module:
                    '"""Module %d."""\n\n\ndef value_%d(x):\n'
                    '    return x + %d\n' % (i, i, i + 1),
                "test_%s.py" % module:
                    "from %s import value_%d\n\n\ndef test_value():\n"
                    "    assert value_%d(10) == %d\n"
                    % (module, i, i, 10 + i)},
            "task": "Fix value_%d in %s.py so it returns x + %d"
                    % (i, module, i),
            "reply": _plan(
                [("%s.py" % module, "    return x + %d" % (i + 1),
                  "    return x + %d" % i)],
                "test_%s.py" % module),
            "verify": "return x + %d" % i,
        })
    return fixtures


async def _run_subtask(fixture, root: Path, delay_s: float) -> dict:
    repo = _materialize(fixture["files"], root / "repo")
    backend = _ScriptedBackend([fixture["reply"]], variant="strong",
                               delay_s=delay_s)
    loop = _make_loop(root, backend)
    job = loop.submit(fixture["task"], repo, project_id="bench")
    finished = await loop.run(job.id)
    loop.store.close()
    text = (repo / ("%s.py" % fixture["module"])).read_text(
        encoding="utf-8")
    return {"id": fixture["id"],
            "success": finished.state == "done"
            and fixture["verify"] in text,
            "job_state": finished.state, "calls": len(backend.calls),
            "tokens": backend.tokens,
            "simulated_cost_usd": backend.tokens
            * SIM_COST_PER_TOKEN["strong"]}


def _conflict_probe(root: Path) -> dict:
    """Two workers edit the same region of the same file in separate
    copies; merging the second patch onto the first result conflicts.
    Disjoint edits merge cleanly.  Deterministic patch application."""
    base = '"""Shared."""\n\n\ndef total(items):\n    return sum(items)\n\n\ndef count(items):\n    return len(items)\n'
    overlapping = [
        ("    return sum(items)", "    return sum(items) + 0"),
        ("    return sum(items)", "    return float(sum(items))"),
    ]
    disjoint = [
        ("    return sum(items)", "    return sum(items) + 0"),
        ("    return len(items)", "    return int(len(items))"),
    ]

    def merge(edits):
        # Exact-line patch application: a same-line second edit no
        # longer finds its context line and conflicts, as in a
        # three-way merge of the same region.
        lines, conflicts = base.splitlines(), 0
        for old, new in edits:
            if lines.count(old) != 1:
                conflicts += 1
            else:
                lines[lines.index(old)] = new
        return conflicts

    overlap_conflicts = merge(overlapping)
    disjoint_conflicts = merge(disjoint)
    return {
        "overlapping_pairs": 1, "overlapping_conflicts": overlap_conflicts,
        "disjoint_pairs": 1, "disjoint_conflicts": disjoint_conflicts,
        "conflict_rate_overlapping": overlap_conflicts / 1,
        "conflict_rate_disjoint": disjoint_conflicts / 1,
        "note": "Patch-application merge simulation; a real worktree "
                "merge (git) would surface the same same-region "
                "conflict for human/coordinator resolution.",
    }


def run_multi_agent_evaluation(*, base: Optional[Path] = None,
                               n_subtasks=6, trials=2,
                               model_delay_s=0.25,
                               coordination_tokens_per_subtask=800) -> dict:
    """Simulated-parallel (threads, separate worktree copies, artificial
    model latency) vs single-agent sequential on identical fixtures.

    Coordination overhead is an explicit assumption: one coordinator
    call of ``coordination_tokens_per_subtask`` tokens per subtask in
    parallel mode, plus a merge-verification rerun costed at one extra
    subtask.  This is a simulation, not real multi-agent evidence.
    """
    root = Path(base) if base else Path(tempfile.mkdtemp(
        prefix="nova-eval-multi-"))
    root.mkdir(parents=True, exist_ok=True)
    fixtures = _subtask_fixtures(n_subtasks)
    seq_walls, par_walls = [], []
    seq_results = par_results = []
    for trial in range(trials):
        started = time.monotonic()
        seq_results = [asyncio.run(_run_subtask(
            f, root / ("seq-%d" % trial) / f["id"], model_delay_s))
            for f in fixtures]
        seq_walls.append(time.monotonic() - started)

        def run_one(fixture):
            return asyncio.run(_run_subtask(
                fixture, root / ("par-%d" % trial) / fixture["id"],
                model_delay_s))

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=n_subtasks) as pool:
            par_results = list(pool.map(run_one, fixtures))
        par_walls.append(time.monotonic() - started)

    def totals(results):
        return {
            "successes": sum(1 for r in results if r["success"]),
            "n": len(results),
            "model_calls": sum(r["calls"] for r in results),
            "simulated_cost_usd": round(
                sum(r["simulated_cost_usd"] for r in results), 6),
        }

    seq, par = totals(seq_results), totals(par_results)
    coordination_cost = round(
        n_subtasks * coordination_tokens_per_subtask
        * SIM_COST_PER_TOKEN["strong"], 6)
    merge_verify_cost = round(
        par["simulated_cost_usd"] / max(1, n_subtasks), 6)
    par_total_cost = round(par["simulated_cost_usd"]
                           + coordination_cost + merge_verify_cost, 6)
    seq_wall = statistics.median(seq_walls)
    par_wall = statistics.median(par_walls)
    conflicts = _conflict_probe(root)
    speedup = seq_wall / par_wall if par_wall else None
    cost_multiplier = (par_total_cost / seq["simulated_cost_usd"]
                       if seq["simulated_cost_usd"] else None)
    justified_disjoint = bool(
        speedup and speedup >= 1.5 and cost_multiplier
        and cost_multiplier <= 1.5
        and par["successes"] >= seq["successes"])
    return {
        "simulation": True,
        "assumptions": {
            "artificial_model_latency_s_per_call": model_delay_s,
            "coordination_tokens_per_subtask":
                coordination_tokens_per_subtask,
            "merge_verification": "one extra subtask-equivalent cost",
            "workers": n_subtasks, "trials": trials,
            "isolation": "separate directory copies + JobStores, "
                         "thread per worker (not git worktrees, not "
                         "real agents)",
        },
        "n_subtasks": n_subtasks,
        "single_agent": {**seq, "wall_s_median": round(seq_wall, 3),
                         "wall_s_trials": [round(w, 3)
                                           for w in seq_walls]},
        "simulated_parallel": {
            **par, "wall_s_median": round(par_wall, 3),
            "wall_s_trials": [round(w, 3) for w in par_walls],
            "coordination_cost_usd": coordination_cost,
            "merge_verify_cost_usd": merge_verify_cost,
            "total_simulated_cost_usd": par_total_cost},
        "speedup": round(speedup, 3) if speedup else None,
        "cost_multiplier": round(cost_multiplier, 3)
        if cost_multiplier else None,
        "conflicts": conflicts,
        "verdict": {
            "justified_for_disjoint_latency_bound_work":
                justified_disjoint,
            "justified_for_overlapping_work": False,
            "rationale": "Parallel wins wall time only insofar as "
                         "model latency dominates and subtasks are "
                         "file-disjoint; same-region edits conflict "
                         "deterministically and need coordinator "
                         "resolution whose cost is not in the speedup. "
                         "Simulation only -- real justification needs "
                         "live-model, held-out evidence (blueprint "
                         "12.5).",
        },
    }


# ---------------------------------------------------------------------------
# Findings probes: reproduce suspected weaknesses, don't assert them
# ---------------------------------------------------------------------------

def findings_probes(*, base: Optional[Path] = None) -> dict:
    root = Path(base) if base else Path(tempfile.mkdtemp(
        prefix="nova-eval-findings-"))
    root.mkdir(parents=True, exist_ok=True)
    probes = {}

    # F1: loop must pass RAW diff text to diff review (was JSON-wrapped).
    from nova.coding.loop import _raw_diff_text
    from nova.coding.roles import SecurityReviewer
    from nova.coding.verification import review_diff
    diff = ("diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1,3 @@\n x = 1\n+eval(user_input)\n"
            "+api_key = 'sk-live-1234567890'\n")
    raw = review_diff(diff)
    via_loop = review_diff(_raw_diff_text({"diff": diff, "staged": False}))
    probes["diff_json_wrap_blinds_review"] = {
        "raw_diff_findings": len(raw),
        "loop_path_findings": len(via_loop),
        "security_reviewer_raw": len(SecurityReviewer().scan_diff(diff)),
        "security_reviewer_loop_path": len(
            SecurityReviewer().scan_diff(
                _raw_diff_text({"diff": diff}))),
        "reproduced": bool(raw) and not via_loop,
        "location": "nova/coding/loop.py _verify() via _raw_diff_text()",
    }

    # F2: untracked new files are absent from `git diff`.
    repo = root / "gitprobe"
    repo.mkdir(parents=True, exist_ok=True)
    git = shutil.which("git")
    if git:
        def run_git(*args):
            return subprocess.run(
                neutralise_git_argv([git] + list(args), repo,
                                    worktree=repo),
                cwd=str(repo), env=scrubbed_env(),
                capture_output=True, text=True, timeout=30)
        run_git("init", "-q")
        run_git("config", "user.email", "eval@nova.local")
        run_git("config", "user.name", "eval")
        (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
        run_git("add", "-A")
        run_git("commit", "-q", "-m", "seed")
        (repo / "new_module.py").write_text(
            "eval(user_input)\n", encoding="utf-8")
        from nova.coding.gitops import GitOps
        from nova.coding.workspace import CodingWorkspace
        diff_out = GitOps(CodingWorkspace(repo)).diff()["diff"]
        probes["untracked_files_absent_from_git_diff"] = {
            "git_diff_mentions_new_module": "new_module" in diff_out,
            "git_diff_mentions_added_line": "+eval(user_input)" in diff_out,
            "reproduced": "new_module" not in diff_out,
            "location": "nova/coding/gitops.py diff() includes untracked",
        }
    else:  # pragma: no cover
        probes["untracked_files_absent_from_git_diff"] = {
            "reproduced": None, "note": "git unavailable"}

    # F3: exploration budget compared against TOTAL ledger spend.
    ledger = _seed_ledger(root / "ledger-explore-budget.db", _CELLS)
    try:
        total_spend = ledger.spend()
        router = AdaptiveRouter(ledger, _candidates(), RoutingConfig(
            mode="active", active_task_types=frozenset(_BEST),
            min_samples=20, exploration_cap=0.5, objective="success",
            exploration_budget_usd=0.01))
        explored = sum(
            router.decide(task_type="coding",
                          job_id="eval-eb-%d" % i).exploration
            for i in range(60))
        probes["exploration_budget_uses_total_spend"] = {
            "total_ledger_spend_usd": round(total_spend, 4),
            "exploration_budget_usd": 0.01,
            "explorations_in_60_decisions": explored,
            "reproduced": explored == 0 and total_spend > 0.01,
            "location": "nova/coding/routing.py decide(): exploration "
                        "spend (exploration outcomes + pending est.) "
                        "+ est. cost <= exploration_budget_usd",
        }
    finally:
        ledger.close()

    # F4: cell_stats(version=None) mixes versions before any
    # set_model_version call.
    ledger = PerformanceLedger(root / "ledger-versions.db")
    try:
        for version, ok in (("v1", True), ("v2", False)):
            for i in range(10):
                ledger.record_outcome(Outcome(
                    provider="bench", model="model-a", version=version,
                    task_type="coding", success=ok, grader="benchmark",
                    evidence_ref="ver-%s-%d" % (version, i)))
        mixed = ledger.cell_stats("bench", "model-a", "coding")
        v2 = ledger.cell_stats("bench", "model-a", "coding",
                               version="v2")
        probes["cell_stats_unversioned_mixes_versions"] = {
            "unversioned_n": mixed["n"], "unversioned_raw_rate":
                mixed["raw_rate"], "v2_n": v2["n"],
            "v2_raw_rate": v2["raw_rate"],
            "reproduced": mixed["n"] == 20 and v2["n"] == 10,
            "location": "nova/coding/routing.py cell_stats(): "
                        "version=None -> model_state current_version "
                        "(None until set) -> outcomes(version=None) "
                        "applies no version filter",
        }
    finally:
        ledger.close()

    # F5: pinned but irrelevant lesson is retrieved for any task.
    store = DeveloperMemoryStore(root / "devmem-pinned.db")
    try:
        entry = DevMemoryEntry(
            project_id="bench", category="convention",
            title="Use tabs in the legacy Fortran module",
            body="Legacy Fortran module uses tabs.",
            origin_class="user_decision",
            verification_state="verified", confidence=0.9,
            evidence_refs=["evidence:conv"], pinned=True)
        saved = store.add(entry, actor="user")
        if saved.state != "active":
            store.approve(saved.id, actor="user")
        results = store.retrieve(
            "bench", task="fix the python parser timeout in api client",
            limit=5)
        probes["pinned_irrelevant_lesson_retrieved"] = {
            "retrieved_titles": [r["entry"].title for r in results],
            "reproduced": any(r["entry"].id == saved.id
                              for r in results),
            "location": "nova/coding/dev_memory.py retrieve(): pin "
                        "bonus adds a reason, defeating the "
                        "no-relevance-signal skip",
        }
    finally:
        store.close()

    # F6: shadow predicted_success binds to the fixed choice.
    ledger = _seed_ledger(root / "ledger-shadow-pred.db", _CELLS)
    try:
        router = AdaptiveRouter(ledger, _candidates(), RoutingConfig(
            mode="shadow", min_samples=20, exploration_cap=0.0,
            objective="success",
            cold_start={"planning": "model-a"}))
        decision = router.decide(task_type="planning",
                                 job_id="eval-shadow-pred")
        chosen_rate = ledger.cell_stats(
            "bench", decision.chosen.model, "planning",
            version="v1")["shrunk_rate"]
        would_rate = ledger.cell_stats(
            "bench", decision.would_choose.model, "planning",
            version="v1")["shrunk_rate"]
        probes["shadow_prediction_binds_to_fixed_choice"] = {
            "chosen": decision.chosen.model,
            "would_choose": decision.would_choose.model,
            "predicted_success": decision.predicted_success,
            "chosen_shrunk_rate": round(chosen_rate, 6),
            "would_shrunk_rate": round(would_rate, 6),
            "reproduced": bool(
                decision.chosen.model != decision.would_choose.model
                and abs(decision.predicted_success - chosen_rate) < 1e-9),
            "predicted_binds_would_choose": bool(
                abs(decision.predicted_success - would_rate) < 1e-9),
            "location": "nova/coding/routing.py decide(): predicted = "
                        "stats[would_choose]; calibration() pairs only "
                        "executed==would-choose decisions",
        }
    finally:
        ledger.close()
    return probes


def run_full_evaluation(*, base: Optional[Path] = None,
                        exploration_decisions=300,
                        multi_trials=2) -> dict:
    """Benchmarks + routing evaluation + multi-agent + findings probes."""
    root = Path(base) if base else Path(tempfile.mkdtemp(
        prefix="nova-eval-full-"))
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    benchmarks = run_benchmarks(base=root / "benchmarks")
    routing = run_routing_evaluation(
        base=root / "routing",
        exploration_decisions=exploration_decisions)
    multi = run_multi_agent_evaluation(base=root / "multi",
                                       trials=multi_trials)
    probes = findings_probes(base=root / "findings")
    return {
        "schema": "nova.phase8_eval_benchmarks.v1",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "fixture_version": FIXTURE_VERSION,
        "scripted_models_only": True,
        "live_model_calls": 0,
        "wall_s_total": round(time.monotonic() - started, 3),
        "benchmarks": benchmarks,
        "routing_evaluation": routing,
        "multi_agent": multi,
        "findings_probes": probes,
    }
