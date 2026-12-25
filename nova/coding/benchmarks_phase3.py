"""Phase 3 benchmark fixtures: single-agent coding loop tasks.

Four small, self-contained fixture repos (never a real project) with
deterministic grading -- file-substring checks plus, when supplied, a
test-result dict; no LLM judge.  Each fixture carries *scripted model
replies* in the loop protocol so loop tests and reports can drive the
loop end to end without a live model:

* plan reply:  ``{"plan": {"summary": str, "steps": [step, ...],
  "test_target": "test_x.py" | null}}``
* debug reply: ``{"diagnosis": str, "steps": [step, ...],
  "give_up": false}``
* step: ``{"id": "s1", "description": str,
  "tool": "coding_replace_block",
  "args": {"path": ..., "old_text": ..., "new_text": ...}}``

Replies are JSON strings.  Applying every step in order (plan first,
then any debug replies) to a materialized fixture makes its tests
pass and its :func:`grade` checks succeed; before any edit, grading
fails.  The failing-test-debug fixture is deliberately two-stage: the
plan's obvious fix is insufficient (its tests still fail), and only
the debug reply's follow-up edit completes the fix -- so a loop that
never enters its debug path cannot pass it.

This module does not import the loop; it only defines fixtures,
scripted replies, materialization, and grading helpers for consumers.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from nova.coding.workspace import neutralise_git_argv, scrubbed_env

__all__ = [
    "Phase3Benchmark",
    "PHASE3_BENCHMARKS",
    "materialize",
    "scripted_replies_for",
    "grade",
]


@dataclass(frozen=True)
class Phase3Benchmark:
    """One Phase 3 fixture task.

    ``files`` maps repo-relative paths to seed contents (the broken /
    incomplete starting state).  ``scripted_replies`` is the ordered
    tuple of JSON reply strings (plan first, then debug replies).
    ``verify_files`` maps a path to a substring that must be present
    after a correct solution.  ``max_steps`` bounds the loop budget a
    consumer should allow for this task.
    """

    id: str
    category: str
    task: str
    files: dict
    scripted_replies: tuple
    verify_files: dict
    max_steps: int = 12

    @property
    def test_target(self) -> Optional[str]:
        """Test target named by the scripted plan, if any."""
        if not self.scripted_replies:
            return None
        try:
            plan = json.loads(self.scripted_replies[0]).get("plan") or {}
        except (ValueError, AttributeError):
            return None
        target = plan.get("test_target")
        return target if isinstance(target, str) else None

    @property
    def replies_sequence(self) -> list:
        """Scripted replies as a list (plan first, then debug replies)."""
        return list(self.scripted_replies)


# --------------------------------------------------------------------------
# Scripted-reply builders (loop protocol shapes)
# --------------------------------------------------------------------------

def _step(step_id: str, description: str, path: str,
          old_text: str, new_text: str) -> dict:
    return {
        "id": step_id,
        "description": description,
        "tool": "coding_replace_block",
        "args": {"path": path, "old_text": old_text, "new_text": new_text},
    }


def _plan_reply(summary: str, steps: list,
                test_target: Optional[str]) -> str:
    return json.dumps(
        {"plan": {"summary": summary, "steps": steps,
                  "test_target": test_target}},
        sort_keys=True)


def _debug_reply(diagnosis: str, steps: list) -> str:
    return json.dumps(
        {"diagnosis": diagnosis, "steps": steps, "give_up": False},
        sort_keys=True)


# --------------------------------------------------------------------------
# 1. Small bug fix: subtract_numbers adds instead of subtracting.
# --------------------------------------------------------------------------

_CALC_PY = '''\
"""Tiny calculator fixture."""


def add_numbers(a, b):
    return a + b


def subtract_numbers(a, b):
    return a + b
'''

_TEST_CALC_PY = '''\
from calc import add_numbers, subtract_numbers


def test_add():
    assert add_numbers(2, 3) == 5


def test_subtract():
    assert subtract_numbers(5, 3) == 2
    assert subtract_numbers(3, 5) == -2
    assert subtract_numbers(4, 4) == 0
'''

_SMALL_BUG_FIX = Phase3Benchmark(
    id="phase3-small-bug-fix",
    category="small-bug-fix",
    task="subtract_numbers in calc.py adds instead of subtracting, so "
         "test_calc.py fails. Fix subtract_numbers so all tests pass. "
         "Do not change the tests.",
    files={"calc.py": _CALC_PY, "test_calc.py": _TEST_CALC_PY},
    scripted_replies=(
        _plan_reply(
            "Fix subtract_numbers to return a - b.",
            [_step(
                "s1",
                "Replace the buggy addition in subtract_numbers "
                "with subtraction.",
                "calc.py",
                "def subtract_numbers(a, b):\n    return a + b",
                "def subtract_numbers(a, b):\n    return a - b")],
            "test_calc.py"),
    ),
    verify_files={"calc.py": "return a - b"},
)


# --------------------------------------------------------------------------
# 2. Feature add: slugify() does not exist yet; tests already expect it.
# --------------------------------------------------------------------------

_TEXTUTIL_PY = '''\
"""Text helpers fixture."""


def shout(text):
    return text.upper()
'''

_TEST_TEXTUTIL_PY = '''\
from textutil import shout, slugify


def test_shout_still_works():
    assert shout("hi") == "HI"


def test_slugify_basic():
    assert slugify("Hello, World!") == "hello-world"


def test_slugify_collapses_separators():
    assert slugify("  Foo_bar -- Baz  ") == "foo-bar-baz"


def test_slugify_empty():
    assert slugify("") == ""
    assert slugify("!!!") == ""
'''

_FEATURE_ADD = Phase3Benchmark(
    id="phase3-feature-add",
    category="feature-add",
    task="Add a slugify(text) function to textutil.py: lowercase the "
         "text, replace every run of non-alphanumeric characters with "
         "a single hyphen, and strip leading/trailing hyphens (so "
         "slugify('Hello, World!') == 'hello-world' and slugify('') "
         "== ''). test_textutil.py already expects it; do not change "
         "the tests or break shout().",
    files={"textutil.py": _TEXTUTIL_PY,
           "test_textutil.py": _TEST_TEXTUTIL_PY},
    scripted_replies=(
        _plan_reply(
            "Add slugify() to textutil.py using re.sub.",
            [_step(
                "s1",
                "Import re at the top of textutil.py.",
                "textutil.py",
                '"""Text helpers fixture."""\n',
                '"""Text helpers fixture."""\n\nimport re\n'),
             _step(
                 "s2",
                 "Append slugify() after shout().",
                 "textutil.py",
                 "def shout(text):\n    return text.upper()\n",
                 "def shout(text):\n    return text.upper()\n"
                 "\n"
                 "\n"
                 "def slugify(text):\n"
                 '    return re.sub(r"[^a-z0-9]+", "-", '
                 "text.lower()).strip(\"-\")\n")],
            "test_textutil.py"),
    ),
    verify_files={"textutil.py": "def slugify(text):"},
)


# --------------------------------------------------------------------------
# 3. Refactor: extract shared helpers + rename, preserving behaviour.
#    Tests pass before and after; grading checks the refactor happened.
# --------------------------------------------------------------------------

_PRICING_PY = '''\
"""Pricing fixture with duplicated subtotal/tax logic."""


def calc_total(items):
    subtotal = sum(price * qty for price, qty in items)
    tax = subtotal * 0.1
    return round(subtotal + tax, 2)


def calc_total_with_discount(items, discount):
    subtotal = sum(price * qty for price, qty in items)
    discounted = subtotal * (1 - discount)
    tax = discounted * 0.1
    return round(discounted + tax, 2)
'''

_PRICING_PY_REFACTORED = '''\
"""Pricing fixture with duplicated subtotal/tax logic."""


def _subtotal(items):
    return sum(price * qty for price, qty in items)


def _with_tax(amount):
    return round(amount + amount * 0.1, 2)


def calculate_total(items):
    return _with_tax(_subtotal(items))


# Backwards-compatible alias for the old name.
calc_total = calculate_total


def calc_total_with_discount(items, discount):
    return _with_tax(_subtotal(items) * (1 - discount))
'''

_TEST_PRICING_PY = '''\
from pricing import calc_total, calc_total_with_discount


def test_calc_total():
    assert calc_total([(10.0, 2), (5.0, 1)]) == 27.5
    assert calc_total([]) == 0.0


def test_calc_total_with_discount():
    assert calc_total_with_discount([(10.0, 2)], 0.5) == 11.0
    assert calc_total_with_discount([(10.0, 1)], 0.0) == 11.0
'''

_REFACTOR = Phase3Benchmark(
    id="phase3-refactor",
    category="refactor",
    task="Refactor pricing.py without changing behaviour: extract the "
         "duplicated subtotal and tax logic into _subtotal(items) and "
         "_with_tax(amount) helpers, rename calc_total to "
         "calculate_total, and keep calc_total as a backwards-"
         "compatible alias. test_pricing.py must keep passing "
         "unchanged; do not change the tests.",
    files={"pricing.py": _PRICING_PY, "test_pricing.py": _TEST_PRICING_PY},
    scripted_replies=(
        _plan_reply(
            "Extract _subtotal/_with_tax helpers, rename calc_total "
            "to calculate_total, keep calc_total as an alias.",
            [_step(
                "s1",
                "Replace pricing.py with the refactored version "
                "(helpers extracted, rename + alias).",
                "pricing.py",
                _PRICING_PY,
                _PRICING_PY_REFACTORED)],
            "test_pricing.py"),
    ),
    verify_files={"pricing.py": "def calculate_total(items):"},
)


# --------------------------------------------------------------------------
# 4. Failing-test debug: the obvious off-by-one fix is insufficient --
#    invalid page/size arguments must also raise ValueError.  The plan
#    fixes only the slicing (tests still fail); the debug reply adds
#    the missing validation.
# --------------------------------------------------------------------------

_PAGING_PY = '''\
"""Paging fixture."""


def page(items, number, size):
    start = number * size
    return list(items[start:start + size])
'''

_PAGING_PY_AFTER_PLAN = '''\
"""Paging fixture."""


def page(items, number, size):
    start = (number - 1) * size
    return list(items[start:start + size])
'''

_PAGING_PY_FIXED = '''\
"""Paging fixture."""


def page(items, number, size):
    if number < 1:
        raise ValueError("page number must be >= 1")
    if size < 1:
        raise ValueError("page size must be >= 1")
    start = (number - 1) * size
    return list(items[start:start + size])
'''

_TEST_PAGING_PY = '''\
import pytest

from paging import page


def test_first_page():
    assert page(list(range(10)), 1, 3) == [0, 1, 2]


def test_later_pages():
    assert page(list(range(10)), 2, 3) == [3, 4, 5]
    assert page(list(range(10)), 4, 3) == [9]
    assert page(list(range(10)), 5, 3) == []


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        page(list(range(10)), 0, 3)
    with pytest.raises(ValueError):
        page(list(range(10)), 1, 0)
    with pytest.raises(ValueError):
        page(list(range(10)), 1, -1)
'''

_FAILING_TEST_DEBUG = Phase3Benchmark(
    id="phase3-failing-test-debug",
    category="failing-test-debug",
    task="page() in paging.py returns the wrong slice: pages are "
         "1-based, so page(items, 1, 3) must return the first three "
         "items. Invalid arguments (page number < 1 or size < 1) must "
         "raise ValueError. test_paging.py fails; fix paging.py so "
         "all tests pass. Do not change the tests.",
    files={"paging.py": _PAGING_PY, "test_paging.py": _TEST_PAGING_PY},
    scripted_replies=(
        _plan_reply(
            "Fix the 1-based page offset in page().",
            [_step(
                "s1",
                "Correct the start offset from number * size to "
                "(number - 1) * size.",
                "paging.py",
                "    start = number * size\n",
                "    start = (number - 1) * size\n")],
            "test_paging.py"),
        _debug_reply(
            "The offset fix made the slicing tests pass, but "
            "test_invalid_arguments_raise still fails: page() never "
            "validates its arguments, so number=0 or size<=0 silently "
            "returns a wrong/empty slice instead of raising "
            "ValueError. Add explicit validation before slicing.",
            [_step(
                "s1",
                "Add ValueError validation for number < 1 and "
                "size < 1 at the top of page().",
                "paging.py",
                _PAGING_PY_AFTER_PLAN,
                _PAGING_PY_FIXED)]),
    ),
    verify_files={"paging.py": "raise ValueError"},
)


PHASE3_BENCHMARKS = [
    _SMALL_BUG_FIX,
    _FEATURE_ADD,
    _REFACTOR,
    _FAILING_TEST_DEBUG,
]

_BY_ID = {benchmark.id: benchmark for benchmark in PHASE3_BENCHMARKS}


# --------------------------------------------------------------------------
# Materialize / scripted replies / grading
# --------------------------------------------------------------------------

def _safe_relpath(rel: str) -> Path:
    path = Path(rel)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("unsafe fixture path: %r" % (rel,))
    return path


def _git(root: Path, *args: str) -> bool:
    """Run one git command (argv only); True on success, best effort."""
    git = shutil.which("git")
    if not git:
        return False
    try:
        result = subprocess.run(
            neutralise_git_argv([git] + list(args), root,
                                worktree=root),
            cwd=str(root), env=scrubbed_env(),
            check=False, timeout=30,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _init_git(root: Path, benchmark_id: str) -> None:
    """git init + initial commit when git is available (best effort).

    A plain directory is still a usable fixture, so every failure
    here is swallowed; the local identity is configured per-repo and
    never touches the caller's global git config.
    """
    if not shutil.which("git"):
        return
    if not (root / ".git").exists():
        _git(root, "init", "-q")
    if not (root / ".git").exists():
        return
    _git(root, "config", "user.name", "NOVA Benchmark")
    _git(root, "config", "user.email", "benchmark@nova.local")
    _git(root, "config", "commit.gpgsign", "false")
    if _git(root, "add", "-A"):
        _git(root, "commit", "-q", "-m",
             "phase3 benchmark fixture: %s" % benchmark_id)


def materialize(benchmark: Phase3Benchmark,
                dest: Union[str, Path]) -> Path:
    """Write ``benchmark``'s seed files under ``dest``; return the root.

    Creates ``dest`` (and parent directories for nested fixture
    paths) as needed, then best-effort ``git init`` with a local
    identity and an initial commit so the fixture looks like a real
    repo to the coding tools.  Existing files at fixture paths are
    overwritten; nothing else in ``dest`` is touched or deleted.
    """
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in benchmark.files.items():
        target = root / _safe_relpath(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _init_git(root, benchmark.id)
    return root


def scripted_replies_for(benchmark_id: str) -> list:
    """Ordered scripted reply JSON strings for ``benchmark_id``.

    Raises ``KeyError`` for an unknown id.
    """
    try:
        benchmark = _BY_ID[benchmark_id]
    except KeyError:
        raise KeyError(
            "unknown phase3 benchmark id: %r" % (benchmark_id,)) from None
    return list(benchmark.scripted_replies)


def grade(benchmark: Phase3Benchmark, root: Union[str, Path],
          test_result: Optional[dict] = None) -> dict:
    """Deterministically grade a (possibly edited) fixture tree.

    Checks, in order: one ``file_contains:<path>`` check per
    ``verify_files`` entry (the expected substring must be present in
    that file under ``root``), then -- only when ``test_result`` is
    provided -- a ``tests_pass`` check requiring
    ``exit_code == 0`` and ``failed == 0``.  Returns
    ``{"passed": bool, "checks": [{"name", "passed", "detail"}, ...]}``
    where ``passed`` is True only when every check passed.
    """
    root = Path(root)
    checks = []
    for rel, expected in benchmark.verify_files.items():
        name = "file_contains:%s" % rel
        try:
            text = (root / _safe_relpath(rel)).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            checks.append({"name": name, "passed": False,
                           "detail": "cannot read %s: %s" % (rel, exc)})
            continue
        found = expected in text
        checks.append({
            "name": name,
            "passed": found,
            "detail": ("%s contains %r" % (rel, expected)) if found
                      else ("%s does not contain %r" % (rel, expected)),
        })
    if test_result is not None:
        exit_code = test_result.get("exit_code")
        failed = test_result.get("failed", 0)
        ok = (exit_code == 0 and not isinstance(exit_code, bool)
              and failed == 0 and not isinstance(failed, bool))
        checks.append({
            "name": "tests_pass",
            "passed": bool(ok),
            "detail": "exit_code=%r failed=%r" % (exit_code, failed),
        })
    return {"passed": all(check["passed"] for check in checks),
            "checks": checks}
