"""CodeRabbit-style review Majors M15/M16 (cluster F).

M15: approve_batch was partial and non-idempotent -- a mid-batch
failure raised a bare exception losing per-op results, and retrying
the batch failed validation because completed ops were no longer
awaiting approval.
M16: an abandoned sync handler could outlive its fixed lease, letting
recovery reclaim, verify 'absent' and re-execute while the original
thread could still produce its effect.
"""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from nova.config import AgentConfig
from nova.core.tools import (
    ApprovalRequired, PermissionDenied, ToolError, ToolRegistry, ToolSpec)
from nova.db import Database


@pytest.fixture()
def reg(tmp_ws):
    db = Database()
    registry = ToolRegistry(AgentConfig(autonomy_level=1), db)
    registry.register_builtins()
    yield registry, db
    db.close()


def _add(registry, name, handler, **kw):
    kw.setdefault("risk_class", "medium")
    registry.register(ToolSpec(name, "t", handler, **kw))
    registry.set_permission(name, True)


async def _queue(registry, name):
    with pytest.raises(ApprovalRequired) as exc:
        await registry.execute("agent", name, {})
    return exc.value.op_id


async def _wait_heartbeats_gone(registry, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not registry._abandoned_heartbeats:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"abandoned heartbeat leaked: {registry._abandoned_heartbeats}")


# -- M15: approve_batch partial failure + idempotent re-approval -------------

async def test_batch_partial_failure_reports_per_op_and_retry_resumes(reg):
    registry, db = reg
    calls = []
    _add(registry, "ok_op", lambda: calls.append("ok") or {"ok": 1})
    def bad():
        calls.append("bad")
        raise ToolError("boom")
    _add(registry, "bad_op", bad)
    _add(registry, "later_op", lambda: calls.append("later") or {"ok": 2})
    ids = [await _queue(registry, n)
           for n in ("ok_op", "bad_op", "later_op")]
    plan = registry.pending_batch_hash(ids)

    out = await registry.approve_batch(ids, plan)
    assert calls == ["ok", "bad"]  # stops at first new failure
    assert out["partial"] is True and out["complete"] is False
    assert out["approved"] == 1 and out["executed"] == 2
    assert out["failed"] == 1 and out["plan_hash"] == plan
    first, second, third = out["results"]
    assert first["op_id"] == ids[0] and first["state"] == "done"
    assert first["ok"] is True and first["result"] == {"ok": 1}
    assert second["op_id"] == ids[1] and second["state"] == "failed"
    assert second["ok"] is False and "boom" in second["error"]
    assert third["op_id"] == ids[2] and third["not_attempted"] is True
    assert third["state"] == "awaiting_approval"

    # Retry the exact same batch: recorded outcomes for ok/bad (no
    # re-execution, no validation failure), later_op now runs.
    retry = await registry.approve_batch(ids, plan)
    assert calls == ["ok", "bad", "later"]
    assert retry["approved"] == 2 and retry["executed"] == 1
    assert retry["already_executed"] == 2 and retry["partial"] is True
    r_first, r_second, r_third = retry["results"]
    assert r_first["already_executed"] is True
    assert r_first["state"] == "done" and r_first["result"] == {"ok": 1}
    assert r_second["already_executed"] is True
    assert r_second["state"] == "failed" and "boom" in r_second["error"]
    assert r_third["state"] == "done" and r_third["result"] == {"ok": 2}

    # Third approval is a pure replay: nothing executes again.
    replay = await registry.approve_batch(ids, plan)
    assert calls == ["ok", "bad", "later"]
    assert replay["executed"] == 0 and replay["already_executed"] == 3
    assert replay["approved"] == 2


async def test_batch_all_done_reapproval_is_idempotent(reg):
    registry, _db = reg
    calls = []
    _add(registry, "a_op", lambda: calls.append("a") or 1)
    _add(registry, "b_op", lambda: calls.append("b") or 2)
    ids = [await _queue(registry, "a_op"), await _queue(registry, "b_op")]
    plan = registry.pending_batch_hash(ids)
    out = await registry.approve_batch(ids, plan)
    assert out["approved"] == 2 and out["complete"] is True
    assert out["partial"] is False
    again = await registry.approve_batch(ids, plan)
    assert calls == ["a", "b"]  # exactly once each
    assert again["approved"] == 2 and again["complete"] is True
    assert again["already_executed"] == 2 and again["executed"] == 0
    assert [r["result"] for r in again["results"]] == [1, 2]


async def test_batch_hash_mismatch_after_partial_refuses_and_runs_nothing(reg):
    registry, _db = reg
    calls = []
    _add(registry, "ok_op", lambda: calls.append("ok") or {"ok": 1})
    _add(registry, "later_op", lambda: calls.append("later") or {"ok": 2})
    ids = [await _queue(registry, "ok_op"),
           await _queue(registry, "later_op")]
    plan = registry.pending_batch_hash(ids)
    # Complete only the first op outside the batch, then present a
    # wrong hash: the remaining op must not ride along.
    await registry.approve_operation(ids[0])
    with pytest.raises(PermissionDenied, match="hash mismatch"):
        await registry.approve_batch(ids, "0" * 64)
    assert calls == ["ok"]
    assert len(registry.pending_approvals()) == 1
    # The correct hash still resumes and returns the recorded outcome.
    out = await registry.approve_batch(ids, plan)
    assert calls == ["ok", "later"]
    assert out["results"][0]["already_executed"] is True
    assert out["complete"] is True


async def test_batch_sensitive_awaiting_refuses_whole_batch(reg):
    registry, db = reg
    calls = []
    _add(registry, "ok_op", lambda: calls.append("ok") or {"ok": 1})
    _add(registry, "sens_op", lambda: calls.append("sens") or {"ok": 9},
         risk_class="sensitive")
    ok_id = await _queue(registry, "ok_op")
    with pytest.raises(ApprovalRequired) as exc:
        await registry.execute("user", "sens_op", {})
    sens_id = exc.value.op_id
    await registry.approve_operation(ok_id)  # already executed
    rows = [dict(db.query_one("SELECT * FROM operations WHERE id = ?", (i,)))
            for i in (ok_id, sens_id)]
    plan = registry.batch_plan_hash(rows)
    with pytest.raises(PermissionDenied, match="per-action"):
        await registry.approve_batch([ok_id, sens_id], plan)
    assert calls == ["ok"]  # sensitive op never batch-executed
    assert db.query_one(
        "SELECT state FROM operations WHERE id = ?",
        (sens_id,))["state"] == "awaiting_approval"


async def test_batch_needs_review_outcome_is_partial_not_bare_raise(reg):
    registry, _db = reg
    calls = []
    def boom():
        calls.append("boom")
        raise RuntimeError("kaboom")
    _add(registry, "boom_op", boom)
    _add(registry, "later_op", lambda: calls.append("later") or 1)
    ids = [await _queue(registry, "boom_op"),
           await _queue(registry, "later_op")]
    plan = registry.pending_batch_hash(ids)
    out = await registry.approve_batch(ids, plan)
    assert calls == ["boom"]
    assert out["partial"] is True and out["approved"] == 0
    assert out["results"][0]["state"] == "needs_review"
    assert out["results"][0]["ok"] is False
    assert out["results"][1]["not_attempted"] is True
    # Retry stops at the recorded needs_review outcome (effect
    # unknown) until the user resolves review, then resumes.
    retry = await registry.approve_batch(ids, plan)
    assert calls == ["boom"]
    assert retry["results"][0]["already_executed"] is True
    assert retry["results"][0]["state"] == "needs_review"
    assert retry["results"][1]["not_attempted"] is True
    registry.resolve_review(ids[0], "abandon")
    resumed = await registry.approve_batch(ids, plan)
    assert calls == ["boom", "later"]
    assert resumed["results"][0]["state"] == "failed"
    assert resumed["results"][1]["state"] == "done"


# -- M16: abandoned handler lease heartbeat -----------------------------------

async def test_abandoned_sync_handler_lease_renewed_while_thread_alive(reg):
    registry, db = reg
    registry.config.autonomy_level = 3
    registry.recovery_lease_seconds = 0.3
    release = threading.Event()
    effects = []
    calls = []

    def slow():
        calls.append(1)
        release.wait(10)
        effects.append("effect")
        return {"done": 1}

    _add(registry, "slow_op", slow, risk_class="low", idempotent=True,
         verify=lambda args: "done" if effects else "absent",
         timeout_seconds=0.05)
    try:
        out = await registry.execute("user", "slow_op", {},
                                     intent_id="m16-sync")
        assert out["state"] == "interrupted" and out["timed_out"] is True
        op_id = out["op_id"]
        # Well past the original 0.3s lease, thread still blocked:
        # the heartbeat must have kept the lease fresh.
        await asyncio.sleep(0.55)
        row = db.query_one("SELECT state, outcome FROM operations"
                           " WHERE id = ?", (op_id,))
        lease = registry._parse_lease(row["outcome"])
        assert lease is not None and lease["kind"] == "abandoned_handler"
        assert lease["expires_at"] > time.time()
        # Recovery must not reclaim / re-execute, and review
        # resolution must not override the live handler.
        recovered = await registry.recover()
        assert recovered == [{"op_id": op_id, "resolution": "interrupted"}]
        assert calls == [1] and effects == []
        with pytest.raises(ToolError, match="abandoned|live"):
            registry.resolve_review(op_id, "abandon")
        assert calls == [1]
    finally:
        release.set()
    # Handler finishes: heartbeat exits (no leaked thread) and the
    # lease stops being renewed / expires promptly, so recovery can
    # verify-resolve without waiting a full lease period.
    await _wait_heartbeats_gone(registry)
    assert effects == ["effect"] and calls == [1]
    row = db.query_one("SELECT outcome FROM operations WHERE id = ?",
                       (op_id,))
    lease = registry._parse_lease(row["outcome"])
    assert lease is None or lease["expires_at"] <= time.time() + 0.05
    recovered = await registry.recover()
    assert recovered == [{"op_id": op_id, "resolution": "done"}]
    assert calls == [1]  # verified done, never re-executed


async def test_abandoned_async_handler_ignoring_cancel_keeps_lease(reg):
    registry, db = reg
    registry.config.autonomy_level = 3
    registry.recovery_lease_seconds = 0.3
    release = asyncio.Event()
    calls = []

    async def stubborn(cancellation_token=None):
        calls.append(1)
        cancellation_token.mark_effect_started()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await release.wait()  # ignores the timeout cancellation
            return {"done": 1}

    _add(registry, "stubborn_op", stubborn, risk_class="low",
         idempotent=True, verify=lambda args: "absent",
         timeout_seconds=0.05)
    try:
        out = await registry.execute("user", "stubborn_op", {},
                                     intent_id="m16-async")
        assert out["state"] == "interrupted"
        await asyncio.sleep(0.55)  # past original lease expiry
        recovered = await registry.recover()
        assert recovered == [{"op_id": out["op_id"],
                              "resolution": "interrupted"}]
        assert calls == [1]  # not re-executed under the live handler
    finally:
        release.set()
    await _wait_heartbeats_gone(registry)
    assert calls == [1]


async def test_sync_returned_awaitable_abandoned_heartbeat_exits(reg):
    """A cancelled sync-returned awaitable is truly finished: its
    heartbeat must exit and stop renewing instead of leaking and
    blocking recovery/review forever."""
    registry, db = reg
    registry.config.autonomy_level = 3
    registry.recovery_lease_seconds = 0.3

    def sync_returning_coro():
        async def body():
            await asyncio.sleep(10)
            return {"late": True}
        return body()

    _add(registry, "syncawait_op", sync_returning_coro, risk_class="low",
         idempotent=True, verify=lambda args: "absent",
         timeout_seconds=0.05)
    out = await registry.execute("user", "syncawait_op", {},
                                 intent_id="m16-awaitable")
    assert out["state"] == "interrupted"
    await _wait_heartbeats_gone(registry)
    row = db.query_one("SELECT outcome FROM operations WHERE id = ?",
                       (out["op_id"],))
    lease = registry._parse_lease(row["outcome"])
    assert lease is not None and lease["kind"] == "abandoned_handler"
    assert lease["expires_at"] <= time.time() + 0.05
    # Review resolution is no longer blocked by a phantom handler.
    registry.resolve_review(out["op_id"], "abandon")
    assert db.query_one("SELECT state FROM operations WHERE id = ?",
                        (out["op_id"],))["state"] == "failed"
