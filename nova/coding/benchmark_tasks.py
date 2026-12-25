"""Phase 2 benchmark fixtures: repo understanding + directed coding.

Blueprint P2.8 / section 12: fixture repos only (never a real
project), deterministic grading (file/output checks, no LLM judge),
and recorded results only -- an unrun task is ``unrun``, never an
invented pass.  ``PHASE2_BENCHMARK_TASKS`` are the task specs;
``run_phase2_benchmarks`` executes them in *directed* mode: a fixed
script drives ``CodingTools`` against a fresh fixture repo per task
(no model, no autonomous loop -- that is Phase 3).  A directed pass
therefore proves the tools/harness path works end to end (explore
with provenance, patch atomically, record evidence); it makes no
claim about model coding quality.

Every run is recorded: results are appended to
``<workdir>/benchmark-results.jsonl`` and, via the benchmark runner,
to an ``EvidenceLedger`` (the caller's, or
``<workdir>/evidence.jsonl`` by default).
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional, Union

from nova.compute.benchmark import BenchmarkRunner, BenchmarkTask
from nova.compute.evidence import EvidenceLedger, redact_secrets
from nova.coding.tools import CodingTools
from nova.coding.workspace import neutralise_git_argv, scrubbed_env

# --------------------------------------------------------------------------
# Fixture task specs
# --------------------------------------------------------------------------

_CALC_BUGGY = '''\
"""Tiny calculator fixture."""


def add_numbers(a, b):
    return a + b


def subtract_numbers(a, b):
    return a + b
'''

PHASE2_BENCHMARK_TASKS = [
    BenchmarkTask(
        id="phase2-repo-understanding",
        category="repo-understanding",
        prompt="Where is add_numbers defined? Answer with a file:line "
               "citation.",
        spec="Use the coding tools to locate the definition of "
             "add_numbers and cite it as path:line.",
        setup={"files": {
            "pkg/__init__.py": "",
            "pkg/calc.py": _CALC_BUGGY,
            "README.md": "# calc fixture\n\nArithmetic helpers live in "
                         "the pkg package.\n",
        }},
        checks=[
            {"kind": "exit_code", "equals": 0},
            {"kind": "output_contains", "text": "add_numbers"},
            {"kind": "output_contains", "text": "pkg/calc.py:"},
        ],
        timeout=30.0),
    BenchmarkTask(
        id="phase2-small-fix",
        category="small-fix",
        prompt="subtract_numbers adds instead of subtracting. Fix it.",
        spec="Directed fix: replace the buggy return in "
             "subtract_numbers so it returns a - b, then compile-check.",
        setup={"files": {
            "calc.py": _CALC_BUGGY,
            "test_calc.py": "from calc import add_numbers, "
                            "subtract_numbers\n\n\n"
                            "def test_subtract():\n"
                            "    assert subtract_numbers(5, 3) == 2\n",
        }},
        checks=[
            {"kind": "exit_code", "equals": 0},
            {"kind": "file_contains", "path": "calc.py",
             "text": "return a - b"},
            {"kind": "output_contains", "text": "fixed subtract_numbers"},
        ],
        timeout=30.0),
    BenchmarkTask(
        id="phase2-search-provenance",
        category="search-provenance",
        prompt="Find every occurrence of provenance_marker with "
               "file:line provenance.",
        spec="Search the fixture repo and report each hit as path:line.",
        setup={"files": {
            "src/a.py": "# provenance_marker in a\nVALUE_A = 1\n",
            "src/b.py": "VALUE_B = 2\n# provenance_marker in b\n",
            "docs/notes.md": "Notes.\nprovenance_marker in docs\n",
        }},
        checks=[
            {"kind": "exit_code", "equals": 0},
            {"kind": "output_contains", "text": "src/a.py:1"},
            {"kind": "output_contains", "text": "src/b.py:2"},
            {"kind": "output_contains", "text": "docs/notes.md:2"},
        ],
        timeout=30.0),
    BenchmarkTask(
        id="phase2-patch-atomicity",
        category="patch-atomicity",
        prompt="Apply a multi-file edit; a patch that does not apply "
               "cleanly must change nothing.",
        spec="Directed: first a valid two-file multi_edit (v1 -> v2), "
             "then a multi_edit whose second edit cannot apply; both "
             "files must still contain v2 afterwards.",
        setup={"files": {
            "one.txt": "one v1\n",
            "two.txt": "two v1\n",
        }},
        checks=[
            {"kind": "exit_code", "equals": 0},
            {"kind": "file_contains", "path": "one.txt", "text": "one v2"},
            {"kind": "file_contains", "path": "two.txt", "text": "two v2"},
            {"kind": "output_contains",
             "text": "atomicity-preserved"},
        ],
        timeout=30.0),
]


# --------------------------------------------------------------------------
# Directed runner (fixed script over CodingTools; no model)
# --------------------------------------------------------------------------

def _init_git(root: Path) -> None:
    """Make the fixture a git repo when git is available (best effort).

    Coding tools work on plain directories too; a repo fixture is the
    realistic Phase 2 shape (status/worktree paths stay exercisable).
    """
    if (root / ".git").exists():
        return
    git = shutil.which("git")
    if not git:
        return
    try:
        subprocess.run(neutralise_git_argv(
                           [git, "init", "-q", str(root)], root),
                       check=False, timeout=15, env=scrubbed_env(),
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        pass


def _citations(value: Any, found: Optional[list] = None) -> list:
    """Collect ``path:line`` citations from a tool result, recursively."""
    if found is None:
        found = []
    if isinstance(value, dict):
        path = value.get("path")
        line = value.get("line", value.get("start_line"))
        if isinstance(path, str) and isinstance(line, int):
            citation = "%s:%d" % (path, line)
            if citation not in found:
                found.append(citation)
        for item in value.values():
            _citations(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _citations(item, found)
    return found


def _dump(value: Any) -> str:
    return redact_secrets(json.dumps(value, sort_keys=True, default=str))


def _directed_run(task: BenchmarkTask, workdir: Path,
                  state_root: Path) -> dict:
    """Execute one fixture task with a fixed CodingTools script."""
    root = Path(workdir)
    _init_git(root)
    tools = CodingTools(root, state_root=state_root)

    if task.id == "phase2-repo-understanding":
        tools.index_build()
        found = tools.find_symbol(name="add_numbers", exact=True,
                                  include_references=True)
        citations = _citations(found)
        if not citations:
            citations = _citations(tools.search(query="add_numbers"))
        lines = ["add_numbers defined at %s" % citation
                 for citation in citations]
        return {"exit_code": 0 if citations else 1,
                "output": "\n".join(lines + [_dump(found)])}

    if task.id == "phase2-small-fix":
        tools.read(path="calc.py")
        tools.replace_block(
            path="calc.py",
            old_text="def subtract_numbers(a, b):\n    return a + b",
            new_text="def subtract_numbers(a, b):\n    return a - b")
        checked = tools.compile_check(path="calc.py")
        ok = checked.get("exit_code") == 0
        return {"exit_code": 0 if ok else 1,
                "output": "fixed subtract_numbers in calc.py\n"
                          + _dump(checked)}

    if task.id == "phase2-search-provenance":
        result = tools.search(query="provenance_marker")
        citations = _citations(result)
        lines = ["provenance_marker at %s" % citation
                 for citation in citations]
        return {"exit_code": 0 if len(citations) >= 3 else 1,
                "output": "\n".join(lines + [_dump(result)])}

    if task.id == "phase2-patch-atomicity":
        # A valid multi-file edit first, so a later no-change outcome
        # proves atomicity rather than a broken multi_edit.
        tools.multi_edit(edits=[
            {"op": "replace", "path": "one.txt",
             "old": "one v1", "new": "one v2"},
            {"op": "replace", "path": "two.txt",
             "old": "two v1", "new": "two v2"},
        ])
        rejected = False
        try:
            tools.multi_edit(edits=[
                {"op": "replace", "path": "one.txt",
                 "old": "one v2", "new": "one v3"},
                {"op": "replace", "path": "two.txt",
                 "old": "two DOES-NOT-EXIST", "new": "two v3"},
            ])
        except Exception:  # noqa: BLE001 -- expected: patch must fail
            rejected = True
        one = (root / "one.txt").read_text(encoding="utf-8")
        two = (root / "two.txt").read_text(encoding="utf-8")
        preserved = rejected and "one v2" in one and "two v2" in two \
            and "v3" not in one and "v3" not in two
        return {"exit_code": 0 if preserved else 1,
                "output": "atomicity-preserved" if preserved
                          else "atomicity-VIOLATED one=%r two=%r "
                               "rejected=%r" % (one, two, rejected)}

    return {"exit_code": 1,
            "output": "no directed script for task %s" % task.id}


def run_phase2_benchmarks(workdir: Union[str, Path],
                          ledger: Optional[EvidenceLedger] = None) -> dict:
    """Run all Phase 2 fixture tasks (directed) and record the results.

    ``workdir`` is a scratch directory: each task gets
    ``<workdir>/<task-id>/`` as its fixture repo and
    ``<workdir>/_state/<task-id>/`` for tool state, so state files
    never pollute the fixture tree.  Use a fresh workdir per run --
    fixture seed files are rewritten, but other leftovers are not
    cleaned (this function never deletes caller data).

    Returns the runner summary plus per-task result dicts and the
    paths results were recorded to.  Only recorded runs are counted.
    """
    base = Path(workdir)
    base.mkdir(parents=True, exist_ok=True)
    if ledger is None:
        ledger = EvidenceLedger(base / "evidence.jsonl")
    results_path = base / "benchmark-results.jsonl"

    def run_fn(task: BenchmarkTask, task_dir: Path) -> dict:
        return _directed_run(task, Path(task_dir),
                             base / "_state" / task.id)

    runner = BenchmarkRunner(
        run_fn, results_path=results_path, ledger=ledger,
        model_label="directed-coding-tools (no model)",
        backend_label="local")
    results = []
    for task in PHASE2_BENCHMARK_TASKS:
        results.append(runner.run_task_sync(task, workdir=base / task.id))
    summary = runner.summary(results)
    summary["results"] = [result.to_dict() for result in results]
    summary["workdir"] = str(base)
    summary["results_path"] = str(results_path)
    summary["ledger_path"] = str(getattr(ledger, "path", ""))
    return summary


__all__ = ["PHASE2_BENCHMARK_TASKS", "run_phase2_benchmarks"]
