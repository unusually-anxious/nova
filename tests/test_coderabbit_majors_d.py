"""Regression tests for CodeRabbit-style Majors M10-M12 (cluster D).

M10: coding loop must branch on non-``done`` tool outcomes and count
     edits only for non-duplicate completions.
M11: ``approve()`` must honour cancellation, unwedge an already-terminal
     pending op on re-entry, and release its lease on failure.
M12: concurrent ``run(job_id)`` on ONE CodingLoop instance must execute
     exactly once (the shared owner token used to let both through).
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from nova.coding.jobs import JobStore
from nova.coding.loop import CodingLoop, LoopError
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceRouter, ModelAssignment)
from nova.core.tools import ToolError

CALC_BUGGY = '''"""Calc."""


def subtract_numbers(a, b):
    return a + b
'''
TEST_CALC = '''from calc import subtract_numbers


def test_subtract():
    assert subtract_numbers(5, 3) == 2
'''
PLAN_FIX = json.dumps({"plan": {
    "summary": "fix subtract", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "fix return",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return a - b"}}]}})


def make_loop(tmp_path, replies, *, trusted=("proj",), default_autonomy=3):
    store = JobStore(tmp_path / "jobs.db")
    backend = FakeInferenceBackend(replies=list(replies),
                                   default_reply=None)
    router = InferenceRouter()
    router.add_backend(backend)
    for role in ("planning", "coding", "debugging", "review",
                 "structured", "generation", "reasoning"):
        router.assign(ModelAssignment(role=role, provider="fake",
                                      model="fake-model"))
    client = StructuredModelClient(router, budget=JobBudget())
    loop = CodingLoop(
        store, client,
        policy=ApprovalPolicy(default_autonomy=default_autonomy,
                              trusted_projects=tuple(trusted)),
        state_root=tmp_path / "state")
    return loop, store, backend


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "calc.py").write_text(CALC_BUGGY, encoding="utf-8")
    (root / "test_calc.py").write_text(TEST_CALC, encoding="utf-8")
    return root


def run(coro):
    return asyncio.run(coro)


def _checkpoint_with_plan():
    return {
        "stage": "implementing", "iteration": 0, "step_index": 0,
        "edits_made": 0, "edit_signatures": [], "failure_signatures": [],
        "deadline_epoch": time.time() + 600,
        "plan": json.loads(PLAN_FIX)["plan"],
    }


class _FakeRegistry:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    async def execute(self, actor, tool, args, intent_id=None, source=None):
        self.calls.append((tool, intent_id))
        return dict(self.outcome)


# ---------------------------------------------------------------- M10

@pytest.mark.parametrize("state", ["interrupted", "cancelled",
                                   "needs_review", "running"])
def test_m10_implement_non_done_outcome_does_not_advance(
        tmp_path, repo, state):
    loop, store, _b = make_loop(tmp_path, [])
    job = loop.submit("fix", repo, project_id="proj")
    checkpoint = _checkpoint_with_plan()
    registry = _FakeRegistry(
        {"op_id": "op1", "state": state, "duplicate": state == "running"})
    with pytest.raises(LoopError, match=state):
        run(loop._implement(registry, job, checkpoint))
    # Edit not counted, step not advanced, durably checkpointed so.
    assert checkpoint["edits_made"] == 0
    assert checkpoint["step_index"] == 0
    stored = store.get(job.id).checkpoint
    assert stored["edits_made"] == 0
    assert stored["step_index"] == 0
    store.close()


def test_m10_duplicate_done_edit_not_counted_but_advances(tmp_path, repo):
    loop, store, _b = make_loop(tmp_path, [])
    job = loop.submit("fix", repo, project_id="proj")
    checkpoint = _checkpoint_with_plan()
    registry = _FakeRegistry(
        {"op_id": "op1", "state": "done", "result": {}, "duplicate": True})
    assert run(loop._implement(registry, job, checkpoint)) == "done"
    assert checkpoint["step_index"] == 1
    # Replay of an already-effected edit must not inflate the rollback
    # count (rollback would undo one edit too many).
    assert checkpoint["edits_made"] == 0
    store.close()


def test_m10_fresh_done_edit_counted_once(tmp_path, repo):
    loop, store, _b = make_loop(tmp_path, [])
    job = loop.submit("fix", repo, project_id="proj")
    checkpoint = _checkpoint_with_plan()
    registry = _FakeRegistry(
        {"op_id": "op1", "state": "done", "result": {}, "duplicate": False})
    assert run(loop._implement(registry, job, checkpoint)) == "done"
    assert checkpoint["edits_made"] == 1
    store.close()


@pytest.mark.parametrize("state", ["interrupted", "cancelled",
                                   "needs_review", "running"])
def test_m10_run_tests_non_done_is_not_a_test_failure(tmp_path, repo, state):
    loop, store, _b = make_loop(tmp_path, [])
    job = loop.submit("fix", repo, project_id="proj")
    checkpoint = _checkpoint_with_plan()
    registry = _FakeRegistry({"op_id": "op1", "state": state})
    with pytest.raises(LoopError, match=state):
        run(loop._run_tests(registry, job, checkpoint))
    store.close()


def test_m10_approved_edit_counted_exactly_once(tmp_path, repo):
    # The approved edit executes inside approve(); resuming re-asks the
    # step intent and gets a duplicate-done replay.  Net edits_made
    # must be exactly 1 for rollback correctness.
    loop, store, _b = make_loop(tmp_path, [PLAN_FIX], trusted=(),
                                default_autonomy=2)
    job = loop.submit("Fix subtract_numbers", repo, project_id="other")
    paused = run(loop.run(job.id))
    assert paused.state == "awaiting_approval", paused.error
    result = run(loop.approve(job.id))
    if result.state == "awaiting_approval":
        result = run(loop.approve(job.id))
    assert result.state == "done", result.error
    assert store.get(job.id).checkpoint["edits_made"] == 1
    store.close()


# ---------------------------------------------------------------- M11

def _paused_job(tmp_path, repo):
    loop, store, backend = make_loop(tmp_path, [PLAN_FIX], trusted=(),
                                     default_autonomy=2)
    job = loop.submit("Fix subtract_numbers", repo, project_id="other")
    paused = run(loop.run(job.id))
    assert paused.state == "awaiting_approval", paused.error
    assert "return a - b" not in (repo / "calc.py").read_text()
    return loop, store, backend, job


def test_m11_approve_honours_cancellation(tmp_path, repo):
    loop, store, _b, job = _paused_job(tmp_path, repo)
    loop.cancel(job.id)
    result = run(loop.approve(job.id))
    # Cancelled job must not execute the approved edit.
    assert result.state == "cancelled", result.state
    assert "return a - b" not in (repo / "calc.py").read_text()
    assert store.get(job.id).lease_owner is None
    store.close()


def test_m11_approve_reentry_clears_terminal_pending_op(tmp_path, repo):
    loop, store, _b, job = _paused_job(tmp_path, repo)
    # Simulate: approve effect happened, then the checkpoint write
    # failed, leaving pending_op pointing at a now-done operation.
    pending = store.get(job.id).checkpoint["pending_op"]
    registry, db, _coding = loop._open_runtime(store.get(job.id))
    try:
        outcome = run(registry.approve_operation(pending["op_id"]))
    finally:
        db.close()
    assert outcome["state"] == "done"
    assert "return a - b" in (repo / "calc.py").read_text()
    assert store.get(job.id).checkpoint["pending_op"] == pending
    # Re-entry must clear the terminal pending op and resume, not
    # re-approve a non-awaiting op forever.
    result = run(loop.approve(job.id))
    if result.state == "awaiting_approval":
        result = run(loop.approve(job.id))
    assert result.state == "done", result.error
    assert store.get(job.id).checkpoint["edits_made"] == 1
    store.close()


def test_m11_approve_failure_releases_lease(tmp_path, repo, monkeypatch):
    loop, store, _b, job = _paused_job(tmp_path, repo)
    pending = store.get(job.id).checkpoint["pending_op"]

    class _BoomRegistry:
        async def approve_operation(self, op_id):
            raise ToolError("boom")

    class _FakeDb:
        def query_one(self, sql, params=()):
            return {"id": pending["op_id"], "state": "awaiting_approval",
                    "tool_name": "coding_replace_block", "outcome": None}

        def close(self):
            pass

    monkeypatch.setattr(loop, "_open_runtime",
                        lambda j: (_BoomRegistry(), _FakeDb(), None))
    with pytest.raises(ToolError, match="boom"):
        run(loop.approve(job.id))
    after = store.get(job.id)
    assert after.state == "awaiting_approval"
    assert after.lease_owner is None
    assert job.id not in loop._leases
    assert after.checkpoint["pending_op"] == pending
    # And the job is not wedged: a real approve still works.
    monkeypatch.undo()
    result = run(loop.approve(job.id))
    if result.state == "awaiting_approval":
        result = run(loop.approve(job.id))
    assert result.state == "done", result.error
    store.close()


# ---------------------------------------------------------------- M12

def test_m12_same_instance_concurrent_run_executes_once(tmp_path, repo):
    loop, store, backend = make_loop(tmp_path, [PLAN_FIX])
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")

    async def both():
        return await asyncio.gather(loop.run(job.id), loop.run(job.id))

    results = run(both())
    assert store.get(job.id).state == "done"
    assert any(r.state == "done" for r in results)
    # Exactly one execution: one planning model call, one edit.
    assert len(backend.calls) == 1, backend.calls
    assert store.get(job.id).checkpoint["edits_made"] == 1
    store.close()


def test_m12_same_instance_concurrent_approve_executes_once(tmp_path, repo):
    loop, store, _b, job = _paused_job(tmp_path, repo)

    async def both():
        return await asyncio.gather(loop.approve(job.id),
                                    loop.approve(job.id),
                                    return_exceptions=True)

    results = run(both())
    errors = [r for r in results if isinstance(r, BaseException)]
    oks = [r for r in results if not isinstance(r, BaseException)]
    assert len(oks) == 1 and len(errors) == 1, results
    assert isinstance(errors[0], LoopError)
    assert "return a - b" in (repo / "calc.py").read_text()
    assert store.get(job.id).checkpoint["edits_made"] == 1
    store.close()
