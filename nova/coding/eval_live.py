"""Phase 8 live evaluation suite (items 55 live part): capped, opt-in only.

Runs the Phase 3 fixture tasks end to end through the real
:class:`~nova.coding.loop.CodingLoop` (trusted autonomy 3, independent
verification on, challenge review on one task) against a live model
backend, with honest per-task accounting: outcome, chat-call attempts,
provider tokens/cost, wall latency, verifier verdict and defects.

Safety posture -- this module spends real model budget, so:

* It refuses to run unless ``NOVA_EVAL_LIVE=1`` is set in the
  environment (explicit operator opt-in, checked before any call).
* A hard cap of :data:`MAX_CALL_CAP` (12) chat-completion *attempts*
  is enforced in code by :class:`CappedBackend` around whatever
  backend is injected; attempts count whether they succeed, error, or
  return malformed output.  Requesting a larger cap is refused.
  Per-task ledger budgets (with carry-over of unused calls) sum to at
  most the cap, so one task cannot starve the rest of the suite.
* The bundled live backend (:class:`SurrogateTokenLabBackend`) reaches
  AMD TokenLab only through the Muse surrogate-exchange helper
  (``add_surrogate_to_request``); the raw API key is never seen, read,
  or logged by this code.  It asserts the registered host/path and
  disables redirects.  On a machine without that helper it fails
  loudly instead of falling back to a raw key.

Structured roles (planning/coding/debugging) route to
``DeepSeek-V4.1-Flash``; the challenge-review role routes to
``GLM-5.3-Flash`` (reasoning model; generous ``max_tokens`` because
GLM reasoning tokens otherwise truncate structured output).

Manual live run::

    NOVA_EVAL_LIVE=1 python -m nova.coding.eval_live --out results.json

Unit tests use a mocked backend only; nothing here runs live in CI.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

OPT_IN_ENV = "NOVA_EVAL_LIVE"
MAX_CALL_CAP = 12
TOKENLAB_HOST = "api.tokenlab.amd.com"
TOKENLAB_PATH = "/v1/chat/completions"
STRUCTURED_MODEL = "DeepSeek-V4.1-Flash"
REASONING_MODEL = "GLM-5.3-Flash"
MAX_TOKENS_CLAMP = 2048

# Per-category call allocations; they sum to MAX_CALL_CAP.  The bug-fix
# task also carries the challenge review (plan + challenge + repairs).
DEFAULT_ALLOCATIONS = {
    "small-bug-fix": 4,
    "feature-add": 2,
    "refactor": 3,
    "failing-test-debug": 3,
}
DEFAULT_CHALLENGE_TASK_ID = "phase3-small-bug-fix"


class LiveOptInError(RuntimeError):
    """Live suite invoked without explicit operator opt-in."""


class CallCapExceeded(RuntimeError):
    """The hard chat-call cap for this suite run is exhausted."""


def require_opt_in(env: Optional[Mapping[str, str]] = None) -> None:
    """Raise unless ``NOVA_EVAL_LIVE=1`` (checked before any call)."""
    environ = os.environ if env is None else env
    if environ.get(OPT_IN_ENV) != "1":
        raise LiveOptInError(
            "refusing live evaluation: set %s=1 to opt in explicitly "
            "(this spends real model budget)" % OPT_IN_ENV)


def _usage_int(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict:
    """Aggregate call records into calls/tokens/cost/latency totals."""
    totals = {"calls": len(records), "errors": 0,
              "prompt_tokens": 0, "completion_tokens": 0,
              "reasoning_tokens": 0, "total_tokens": 0,
              "cost_usd": 0.0, "model_latency_s": 0.0}
    for record in records:
        if record.get("error"):
            totals["errors"] += 1
        usage = record.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens",
                    "reasoning_tokens", "total_tokens"):
            totals[key] += _usage_int(usage, key)
        cost = record.get("cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            totals["cost_usd"] += float(cost)
        latency = record.get("latency_s")
        if isinstance(latency, (int, float)) \
                and not isinstance(latency, bool):
            totals["model_latency_s"] += float(latency)
    totals["cost_usd"] = round(totals["cost_usd"], 9)
    totals["model_latency_s"] = round(totals["model_latency_s"], 3)
    return totals


class CappedBackend:
    """Hard attempt cap + accounting around any ``.chat`` backend.

    Every attempt that reaches the inner backend is counted and
    recorded (success or error).  Once ``cap`` attempts have been
    made, further calls raise :class:`CallCapExceeded` *without*
    touching the inner backend, so the provider can never see more
    than ``cap`` chat completions from this suite.
    """

    def __init__(self, inner: Any, cap: int = MAX_CALL_CAP) -> None:
        if not callable(getattr(inner, "chat", None)):
            raise TypeError("inner backend must provide a callable .chat")
        if isinstance(cap, bool) or not isinstance(cap, int) \
                or cap < 1 or cap > MAX_CALL_CAP:
            raise ValueError(
                "cap must be an int in [1, %d]; larger live suites "
                "need a new explicit budget decision" % MAX_CALL_CAP)
        self.inner = inner
        self.cap = cap
        self.attempts = 0
        self.refused = 0
        self.records: list = []

    @property
    def remaining(self) -> int:
        return max(0, self.cap - self.attempts)

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        if self.attempts >= self.cap:
            self.refused += 1
            raise CallCapExceeded(
                "live evaluation call cap reached (%d attempts); "
                "refusing further chat calls" % self.cap)
        self.attempts += 1
        started = time.monotonic()
        record = {"attempt": self.attempts, "role": role,
                  "model": model, "usage": {}, "cost_usd": None,
                  "error": None}
        try:
            result = self.inner.chat(messages, role=role, model=model,
                                     max_tokens=max_tokens, **kwargs)
            if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
                result = await result
        except BaseException as exc:
            record["error"] = "%s: %s" % (type(exc).__name__, exc)
            record["latency_s"] = round(time.monotonic() - started, 3)
            self.records.append(record)
            raise
        record["latency_s"] = round(time.monotonic() - started, 3)
        if isinstance(result, Mapping):
            usage = result.get("usage")
            record["usage"] = dict(usage) if isinstance(usage, Mapping) \
                else {}
            cost = result.get("cost_usd", result.get("cost"))
            if cost is None and isinstance(usage, Mapping):
                cost = usage.get("cost")
            if isinstance(cost, (int, float)) \
                    and not isinstance(cost, bool):
                record["cost_usd"] = float(cost)
            if result.get("model"):
                record["model"] = result["model"]
            record["finish_reason"] = result.get("finish_reason")
        self.records.append(record)
        return result


class SurrogateTokenLabBackend:
    """AMD TokenLab chat via Muse surrogate exchange (never a raw key).

    Mirrors the Phase 3 / v1.1.1 live-verification adapter: strips any
    caller credential, attaches the surrogate for the registered
    connector/host only, disables redirects, clamps ``max_tokens``.
    """

    def __init__(self, *, timeout_s: float = 120.0,
                 connector: str = "custom.amd-tokenlab") -> None:
        self.timeout_s = float(timeout_s)
        self.connector = connector

    @staticmethod
    def parse_response(status: int, body: Any, *,
                       requested_model: Optional[str] = None) -> dict:
        """Normalise one TokenLab HTTP response; raise on non-200."""
        if status != 200 or not isinstance(body, Mapping):
            detail = json.dumps(body, default=str)[:500] \
                if body is not None else "<empty>"
            raise RuntimeError(
                "TokenLab chat failed: HTTP %s: %s" % (status, detail))
        choices = body.get("choices") or []
        message = {}
        finish_reason = None
        if choices and isinstance(choices[0], Mapping):
            message = choices[0].get("message") or {}
            finish_reason = choices[0].get("finish_reason")
        content = message.get("content") if isinstance(message, Mapping) \
            else None
        usage = body.get("usage")
        usage = dict(usage) if isinstance(usage, Mapping) else {}
        cost = usage.get("cost")
        return {
            "content": content if isinstance(content, str) else "",
            "model": body.get("model") or requested_model,
            "usage": usage,
            "cost_usd": float(cost) if isinstance(cost, (int, float))
                        and not isinstance(cost, bool) else None,
            "finish_reason": finish_reason,
        }

    def _post(self, payload: dict) -> dict:
        import urllib.error
        import urllib.request

        helper_dir = "/opt/muse/skills/custom-connector-setup/bin"
        if helper_dir not in sys.path:
            sys.path.insert(0, helper_dir)
        try:
            from dynamic_credentials import (  # type: ignore
                add_surrogate_to_request, read_json_response)
        except ImportError as exc:
            raise RuntimeError(
                "surrogate credential helper unavailable (%s); refusing "
                "to fall back to a raw API key" % exc) from exc

        url = "https://%s%s" % (TOKENLAB_HOST, TOKENLAB_PATH)
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST")
        request.add_header("Content-Type", "application/json")
        add_surrogate_to_request(request, self.connector,
                                 allowed_hosts=[TOKENLAB_HOST])

        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                raise RuntimeError("redirect refused, verify endpoint")

        try:
            with urllib.request.build_opener(_NoRedirect()).open(
                    request, timeout=self.timeout_s) as response:
                return self.parse_response(
                    response.status, read_json_response(response),
                    requested_model=payload.get("model"))
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8", "replace"))
            except Exception:  # noqa: BLE001 -- error body is data
                body = {"error": "non-json error body"}
            return self.parse_response(
                exc.code, body, requested_model=payload.get("model"))

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        payload = {
            "model": model or STRUCTURED_MODEL,
            "messages": [dict(m) for m in messages],
            "max_tokens": max(1, min(int(max_tokens or 1024),
                                     MAX_TOKENS_CLAMP)),
            "temperature": 0,
        }
        return await asyncio.to_thread(self._post, payload)


def _task_record(benchmark, job, records, wall_s, allocation,
                 challenge_enabled) -> dict:
    from nova.coding.benchmarks_phase3 import grade

    result = job.result or {}
    checkpoint = job.checkpoint or {}
    verdict = checkpoint.get("verification_verdict") \
        or result.get("verification_verdict") or {}
    test_result = result.get("test_result") \
        or checkpoint.get("test_result") or {}
    graded = grade(benchmark, job.workspace_root,
                   test_result=test_result or None)
    challenge = verdict.get("challenge_report") or {}
    record = {
        "id": benchmark.id,
        "category": benchmark.category,
        "task": benchmark.task,
        "outcome": job.state,
        "success": bool(result.get("success")),
        "grade_passed": graded["passed"],
        "grade_checks": graded["checks"],
        "allocation_calls": allocation,
        "challenge_review": bool(challenge_enabled),
        "wall_s": round(wall_s, 3),
        "iterations": result.get("iterations",
                                 checkpoint.get("iteration")),
        "edits_made": result.get("edits_made",
                                 checkpoint.get("edits_made")),
        "test_result": {k: test_result.get(k) for k in
                        ("exit_code", "passed", "failed", "errors")},
        "verifier_verdict": verdict.get("verdict"),
        "defects": verdict.get("defects") or [],
        "findings_count": len(verdict.get("findings") or []),
        "challenge": ({k: challenge.get(k) for k in
                       ("defects", "unreproduced_claims", "tests_run",
                        "calls", "tokens", "cost_usd", "metrics")}
                      if challenge else None),
        "step_errors": result.get("step_errors")
                       or checkpoint.get("step_errors") or [],
        "error": job.error,
    }
    record.update(summarize_records(records))
    record["calls_detail"] = [
        {k: r.get(k) for k in ("attempt", "role", "model", "latency_s",
                               "usage", "cost_usd", "finish_reason",
                               "error")}
        for r in records]
    return record


async def run_live_suite(backend: Any, *, cap: int = MAX_CALL_CAP,
                         tasks: Optional[Sequence[Any]] = None,
                         challenge_task_id: Optional[str] =
                         DEFAULT_CHALLENGE_TASK_ID,
                         allocations: Optional[Mapping[str, int]] = None,
                         env: Optional[Mapping[str, str]] = None,
                         work_root: Optional[str | Path] = None) -> dict:
    """Run fixture tasks through the real loop under the hard cap.

    ``backend`` is any object with ``chat(messages, role=, model=,
    max_tokens=)`` returning ``{content, model, usage, cost_usd}``
    (sync or async).  Raises :class:`LiveOptInError` before any call
    when the opt-in env var is absent.
    """
    require_opt_in(env)
    from nova.coding.benchmarks_phase3 import PHASE3_BENCHMARKS, materialize
    from nova.coding.challenge import ChallengeBudget, ChallengeReviewer
    from nova.coding.jobs import JobStore
    from nova.coding.loop import CodingLoop
    from nova.coding.model_client import JobBudget, StructuredModelClient
    from nova.coding.policy import ApprovalPolicy

    suite_tasks = list(tasks) if tasks is not None \
        else list(PHASE3_BENCHMARKS)
    planned = dict(DEFAULT_ALLOCATIONS)
    if allocations:
        planned.update(allocations)
    capped = CappedBackend(backend, cap=cap)
    routing = {"planning": STRUCTURED_MODEL, "coding": STRUCTURED_MODEL,
               "debugging": STRUCTURED_MODEL, "structured": STRUCTURED_MODEL,
               "generation": STRUCTURED_MODEL, "review": REASONING_MODEL,
               "reasoning": REASONING_MODEL}

    own_tmp = None
    if work_root is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="nova-eval-live-")
        root = Path(own_tmp.name)
    else:
        root = Path(work_root)
        root.mkdir(parents=True, exist_ok=True)

    records = []
    carryover = 0
    suite_started = time.monotonic()
    try:
        for benchmark in suite_tasks:
            allocation = planned.get(benchmark.category, 2) + carryover
            allocation = max(1, min(allocation, capped.remaining)) \
                if capped.remaining else 0
            if allocation < 1:
                records.append({
                    "id": benchmark.id, "category": benchmark.category,
                    "outcome": "skipped_call_cap_exhausted",
                    "success": False, "calls": 0, "total_tokens": 0,
                    "cost_usd": 0.0, "wall_s": 0.0,
                    "verifier_verdict": None, "defects": [],
                    "error": "suite call cap exhausted before task"})
                continue
            task_root = root / benchmark.id
            repo = materialize(benchmark, task_root / "repo")
            store = JobStore(task_root / "jobs.db")
            client = StructuredModelClient(
                capped,
                budget=JobBudget(max_calls=allocation,
                                 max_tokens=120000, max_cost_usd=0.50,
                                 max_wall_seconds=900),
                routing=routing, max_tokens_default=MAX_TOKENS_CLAMP)
            reviewer = None
            if challenge_task_id and benchmark.id == challenge_task_id:
                reviewer = ChallengeReviewer(
                    repo, model_client=client,
                    budget=ChallengeBudget(max_calls=2, max_tokens=30000,
                                           max_seconds=300, max_tests=8,
                                           max_cost_usd=0.25))
            loop = CodingLoop(
                store, client,
                policy=ApprovalPolicy(trusted_projects=("eval-live",)),
                state_root=task_root / "state", max_iterations=3,
                verification_enabled=True, challenge_reviewer=reviewer)
            before = len(capped.records)
            started = time.monotonic()
            try:
                job = loop.submit(benchmark.task, repo,
                                  project_id="eval-live",
                                  budget=JobBudget(
                                      max_calls=allocation,
                                      max_tokens=120000,
                                      max_cost_usd=0.50,
                                      max_wall_seconds=900))
                job = await loop.run(job.id)
            finally:
                wall_s = time.monotonic() - started
                store.close()
            task_records = capped.records[before:]
            carryover = max(0, allocation - len(task_records))
            records.append(_task_record(
                benchmark, job, task_records, wall_s, allocation,
                reviewer is not None))
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()

    totals = summarize_records(capped.records)
    totals.update({
        "cap": cap, "attempts": capped.attempts,
        "refused_over_cap": capped.refused,
        "tasks_done": sum(1 for r in records
                          if r.get("outcome") == "done"),
        "tasks_total": len(records),
        "wall_s": round(time.monotonic() - suite_started, 3),
    })
    return {
        "suite": "nova-v1.2-phase8-live",
        "opt_in_env": OPT_IN_ENV,
        "routing": routing,
        "autonomy": "trusted-project level 3",
        "verification_enabled": True,
        "challenge_task_id": challenge_task_id,
        "tasks": records,
        "totals": totals,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="NOVA Phase 8 capped live evaluation suite "
                    "(requires %s=1; hard cap %d chat calls)"
                    % (OPT_IN_ENV, MAX_CALL_CAP))
    parser.add_argument("--cap", type=int, default=MAX_CALL_CAP)
    parser.add_argument("--out", default="nova-eval-live-results.json")
    parser.add_argument("--challenge-task",
                        default=DEFAULT_CHALLENGE_TASK_ID)
    parser.add_argument("--work-root", default=None,
                        help="keep fixture repos/state under this dir")
    args = parser.parse_args(argv)
    try:
        require_opt_in()
    except LiveOptInError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    report = asyncio.run(run_live_suite(
        SurrogateTokenLabBackend(), cap=args.cap,
        challenge_task_id=args.challenge_task or None,
        work_root=args.work_root))
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n",
                              encoding="utf-8")
    for task in report["tasks"]:
        print("%s: %s verdict=%s calls=%d tokens=%d cost=$%.6f wall=%.1fs"
              % (task["id"], task["outcome"], task.get("verifier_verdict"),
                 task.get("calls", 0), task.get("total_tokens", 0),
                 task.get("cost_usd", 0.0), task.get("wall_s", 0.0)))
    totals = report["totals"]
    print("TOTAL: %d/%d tasks done, %d/%d calls, %d tokens, $%.6f"
          % (totals["tasks_done"], totals["tasks_total"],
             totals["attempts"], totals["cap"], totals["total_tokens"],
             totals["cost_usd"]))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
