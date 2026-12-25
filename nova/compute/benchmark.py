"""Benchmark harness skeleton (v1.2 Phase 1, blueprint section 12).

Principles carried into code:
- Fixtures, never Kai's real projects; deterministic grading where
  possible (file/exit-code/output checks, no LLM judge in Phase 1).
- Never invent results: unrun = "unrun", failed = failed with evidence.
  ``summary()`` counts only recorded runs; a benchmark number without a
  recorded run does not exist.
- Every run records task id, outcome, duration, evidence refs,
  model/backend labels and timestamp (blueprint 12.4 subset), appended
  to JSONL and, when a ledger is supplied, to the EvidenceLedger.

The runner executes tasks against a callable/agent stub (``run_fn``).
``run_fn(task, workdir)`` may be sync or async and returns a dict like
{"exit_code": int, "output": str, ...} (or None).  Checks are then
graded deterministically against the workdir + returned result.
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import inspect
import json
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from nova.compute.evidence import EvidenceLedger, cap_excerpt

CHECK_KINDS = ("file_exists", "file_contains", "exit_code", "output_contains")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class BenchmarkTask:
    """One fixture task.  ``checks`` items:
      {"kind": "file_exists", "path": "out.txt"}
      {"kind": "file_contains", "path": "out.txt", "text": "..."}
      {"kind": "exit_code", "equals": 0}
      {"kind": "output_contains", "text": "..."}
    Paths are relative to the task workdir; absolute/escaping paths fail
    the check rather than reading outside the fixture sandbox.
    """
    id: str
    category: str
    prompt: str = ""
    spec: str = ""
    setup: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)
    timeout: float = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("BenchmarkTask.id must be non-empty")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("BenchmarkTask.category must be non-empty")
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) \
                or self.timeout <= 0:
            raise ValueError("BenchmarkTask.timeout must be a positive number")
        for check in self.checks:
            if not isinstance(check, Mapping) or check.get("kind") not in CHECK_KINDS:
                raise ValueError(f"invalid check {check!r}; kind must be one of {CHECK_KINDS}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchmarkResult:
    task_id: str
    category: str
    passed: bool
    duration_seconds: float
    timestamp: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    model_label: str = ""
    backend_label: str = ""
    evidence_refs: list = field(default_factory=list)
    check_results: list = field(default_factory=list)
    error: str = ""
    output_excerpt: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_join(workdir: Path, relative: str) -> Optional[Path]:
    candidate = (workdir / relative).resolve()
    root = workdir.resolve()
    if candidate != root and root not in candidate.parents:
        return None
    return candidate


def grade_check(check: Mapping[str, Any], workdir: Path,
                run_result: Mapping[str, Any]) -> dict:
    """Grade one deterministic check.  Returns {kind, passed, detail}."""
    kind = check.get("kind")
    if kind == "file_exists":
        path = _safe_join(workdir, str(check.get("path", "")))
        passed = bool(path and path.is_file())
        return {"kind": kind, "passed": passed,
                "detail": f"{check.get('path')}: {'exists' if passed else 'missing'}"}
    if kind == "file_contains":
        path = _safe_join(workdir, str(check.get("path", "")))
        text = str(check.get("text", ""))
        if not path or not path.is_file():
            return {"kind": kind, "passed": False,
                    "detail": f"{check.get('path')}: missing"}
        content = path.read_text(encoding="utf-8", errors="replace")
        passed = text in content
        return {"kind": kind, "passed": passed,
                "detail": f"{check.get('path')} {'contains' if passed else 'lacks'} {text!r}"}
    if kind == "exit_code":
        expected = check.get("equals", 0)
        actual = run_result.get("exit_code")
        return {"kind": kind, "passed": actual == expected,
                "detail": f"exit_code {actual!r} (expected {expected!r})"}
    if kind == "output_contains":
        text = str(check.get("text", ""))
        output = str(run_result.get("output", ""))
        return {"kind": kind, "passed": text in output,
                "detail": f"output {'contains' if text in output else 'lacks'} {text!r}"}
    return {"kind": str(kind), "passed": False, "detail": "unknown check kind"}


class BenchmarkRunner:
    """Runs BenchmarkTasks against ``run_fn`` and records every outcome.

    ``results_path``: JSONL file each result is appended to (created on
    first run).  ``ledger``: optional EvidenceLedger; each run also
    becomes an evidence entry and its id lands in ``evidence_refs``.
    ``model_label``/``backend_label`` label what was measured (blueprint
    12.4: provider/model + backend are part of the record, always).
    """

    def __init__(self, run_fn: Callable, *,
                 results_path: Optional[Union[str, Path]] = None,
                 ledger: Optional[EvidenceLedger] = None,
                 model_label: str = "",
                 backend_label: str = "") -> None:
        if not callable(run_fn):
            raise TypeError("run_fn must be callable")
        self.run_fn = run_fn
        self.results_path = Path(results_path) if results_path else None
        self.ledger = ledger
        self.model_label = model_label
        self.backend_label = backend_label
        self.results: list = []

    # -- execution ---------------------------------------------------------
    async def run_task(self, task: BenchmarkTask,
                       workdir: Optional[Union[str, Path]] = None) -> BenchmarkResult:
        own_dir = workdir is None
        root = Path(tempfile.mkdtemp(prefix=f"nova-bench-{task.id}-")) \
            if own_dir else Path(workdir)
        root.mkdir(parents=True, exist_ok=True)
        # Fixture setup: {relative_path: content} seed files.
        for relative, content in (task.setup.get("files") or {}).items():
            target = _safe_join(root, str(relative))
            if target is None:
                raise ValueError(f"setup path escapes workdir: {relative!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")

        started = time.monotonic()
        run_result: dict = {}
        error = ""
        try:
            outcome = self.run_fn(task, root)
            if inspect.isawaitable(outcome):
                outcome = await asyncio.wait_for(outcome, timeout=task.timeout)
            if isinstance(outcome, Mapping):
                run_result = dict(outcome)
            elif outcome is not None:
                run_result = {"output": str(outcome)}
        except (asyncio.TimeoutError, TimeoutError):
            error = f"timeout after {task.timeout}s"
        except Exception as exc:  # noqa: BLE001 -- recorded, never hidden
            error = f"{type(exc).__name__}: {exc}"
        duration = time.monotonic() - started

        check_results = [grade_check(c, root, run_result) for c in task.checks]
        passed = not error and all(c["passed"] for c in check_results) \
            and bool(check_results)
        if not check_results and not error:
            error = "task has no checks; outcome is ungraded, not passed"
        result = BenchmarkResult(
            task_id=task.id, category=task.category, passed=passed,
            duration_seconds=round(duration, 6), timestamp=_now(),
            model_label=self.model_label, backend_label=self.backend_label,
            check_results=check_results, error=error,
            output_excerpt=cap_excerpt(run_result.get("output", "")))
        self._record(task, result)
        return result

    async def run_all(self, tasks: Sequence[BenchmarkTask]) -> list:
        return [await self.run_task(task) for task in tasks]

    def run_task_sync(self, task: BenchmarkTask,
                      workdir: Optional[Union[str, Path]] = None) -> BenchmarkResult:
        return asyncio.run(self.run_task(task, workdir))

    # -- recording -----------------------------------------------------------
    def _record(self, task: BenchmarkTask, result: BenchmarkResult) -> None:
        if self.ledger is not None:
            entry_id = self.ledger.record(
                f"benchmark {task.id} ({task.category}): "
                f"{'passed' if result.passed else 'failed'}",
                commands=[], outputs_excerpt=result.output_excerpt,
                cost={"duration_seconds": result.duration_seconds},
                actor="benchmark", job_id=result.run_id, kind="benchmark",
                extra={"task_id": task.id, "category": task.category,
                       "passed": result.passed,
                       "model_label": result.model_label,
                       "backend_label": result.backend_label,
                       "check_results": result.check_results,
                       "error": result.error})
            result.evidence_refs.append(entry_id)
        self.results.append(result)
        if self.results_path is not None:
            self.results_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.results_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(result.to_dict(), sort_keys=True) + "\n")
                handle.flush()

    def summary(self, results: Optional[Sequence[BenchmarkResult]] = None) -> dict:
        """Counts over recorded runs only.  No runs -> zeros, never invented."""
        rows = list(self.results if results is None else results)
        by_category: dict = {}
        for row in rows:
            bucket = by_category.setdefault(
                row.category, {"total": 0, "passed": 0, "failed": 0})
            bucket["total"] += 1
            bucket["passed" if row.passed else "failed"] += 1
        passed = sum(1 for r in rows if r.passed)
        return {"total": len(rows), "passed": passed,
                "failed": len(rows) - passed, "by_category": by_category,
                "model_label": self.model_label,
                "backend_label": self.backend_label}


def load_results(path: Union[str, Path]) -> list:
    """Read recorded benchmark results back from JSONL."""
    p = Path(path)
    if not p.exists():
        return []
    return [BenchmarkResult(**json.loads(line))
            for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------
# Fixture tasks + local agent stub (deterministic, offline, no spend)
# --------------------------------------------------------------------------

def fixture_tasks() -> list:
    """Trivial fixtures usable with ``local_agent_stub`` (and as a smoke
    test for any real agent): file-write + echo checks."""
    return [
        BenchmarkTask(
            id="fixture-file-write", category="fixture",
            prompt="Write the text 'hello nova' to hello.txt",
            spec="Create hello.txt containing exactly: hello nova",
            checks=[{"kind": "file_exists", "path": "hello.txt"},
                    {"kind": "file_contains", "path": "hello.txt",
                     "text": "hello nova"}],
            timeout=10.0),
        BenchmarkTask(
            id="fixture-echo", category="fixture",
            prompt="Echo the word ready",
            spec="Print 'ready' and exit 0",
            checks=[{"kind": "exit_code", "equals": 0},
                    {"kind": "output_contains", "text": "ready"}],
            timeout=10.0),
    ]


def local_agent_stub(task: BenchmarkTask, workdir: Path) -> dict:
    """Deterministic stub agent: satisfies the fixture tasks, nothing more.
    It exists so the harness can be exercised end-to-end offline; it is
    not a model and its passes prove only that grading/recording work."""
    if task.id == "fixture-file-write":
        (Path(workdir) / "hello.txt").write_text("hello nova\n", encoding="utf-8")
        return {"exit_code": 0, "output": "wrote hello.txt"}
    if task.id == "fixture-echo":
        return {"exit_code": 0, "output": "ready"}
    return {"exit_code": 1, "output": f"stub does not know task {task.id}"}


__all__ = [
    "CHECK_KINDS", "BenchmarkTask", "BenchmarkResult", "BenchmarkRunner",
    "grade_check", "load_results", "fixture_tasks", "local_agent_stub",
]
