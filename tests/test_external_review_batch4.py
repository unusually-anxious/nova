"""Batch-4 external-review regressions (compute/worker/config/dashboard).

Core-file claims (ack_notification, _setting_enabled, AgentCore
emergency_stop) are deferred to the parent -- see verdicts-batch4.md.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from types import SimpleNamespace

import pytest

import nova.compute.agent as agent_mod
import nova.compute.protocol as protocol_mod
from nova.coding.worker import load_approval_policy, real_router
from nova.compute.agent import Agent
from nova.compute.client import AgentClient
from nova.compute.protocol import SessionGrant
from nova.compute.tools_integration import (
    _call_client, deterministic_idempotency_key, propagate_emergency_stop)
from nova.compute.types import ComputeError, IsolationTier
from nova.config import AgentConfig, ConfigError

TOKEN = "batch4-token"
SECRET = "batch4-approval-secret"
PY = sys.executable


@pytest.fixture()
def ws(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture()
def client(ws):
    agent = Agent(ws, TOKEN, tier=IsolationTier.VM, approval_secret=SECRET)
    return AgentClient(agent, TOKEN, approval_secret=SECRET), agent


class RecordingClient:
    def __init__(self):
        self.calls = []

    def call(self, method, params, idempotency_key=None, deadline_ms=None):
        self.calls.append({"method": method, "params": params,
                           "idempotency_key": idempotency_key,
                           "deadline_ms": deadline_ms})
        return {"ok": True}


# -- deterministic idempotency replay ------------------------------------

async def test_exec_shell_append_keys_are_fresh_overwrite_delete_stable():
    rec = RecordingClient()
    for tool, params in (
            ("compute_exec", {"argv": ["echo", "hi"]}),
            ("compute_shell", {"command": "echo hi"}),
            ("compute_fs_write", {"path": "a", "content": "x",
                                  "append": True})):
        await _call_client(rec, tool, dict(params))
        await _call_client(rec, tool, dict(params))
        keys = [c["idempotency_key"] for c in rec.calls[-2:]]
        assert keys[0] and keys[0] != keys[1], tool
    for tool, params in (
            ("compute_fs_write", {"path": "a", "content": "x",
                                  "append": False}),
            ("compute_fs_delete", {"path": "a"})):
        await _call_client(rec, tool, dict(params))
        await _call_client(rec, tool, dict(params))
        keys = [c["idempotency_key"] for c in rec.calls[-2:]]
        assert keys[0] == keys[1] == deterministic_idempotency_key(
            tool, params), tool


async def test_exec_reruns_identical_intent_end_to_end(client, ws):
    cli, _ = client
    rec = RecordingClient()
    # Integration layer: two identical exec intents -> distinct keys,
    # so the agent cannot replay the first result.
    await _call_client(rec, "compute_exec", {"argv": ["echo", "hi"]})
    await _call_client(rec, "compute_exec", {"argv": ["echo", "hi"]})
    assert rec.calls[0]["idempotency_key"] != rec.calls[1]["idempotency_key"]
    # Agent layer with fresh keys re-runs (side effect happens twice).
    argv = [PY, "-c",
            "open('count.txt','a').write('x')"]
    for _ in range(2):
        out = cli.call("proc.exec", {"argv": argv})
        assert out["state"] == "succeeded"
    assert (ws / "count.txt").read_text() == "xx"


# -- append mode -----------------------------------------------------------

def test_fs_write_append_appends_not_overwrites(client, ws):
    cli, _ = client
    cli.call("fs.write", {"path": "a.txt", "content": "one"})
    out = cli.call("fs.write", {"path": "a.txt", "content": "two",
                                "append": True})
    assert out["appended"] is True and out["size"] == 6
    assert (ws / "a.txt").read_text() == "onetwo"
    cli.call("fs.write", {"path": "a.txt", "content": "x"})
    assert (ws / "a.txt").read_text() == "x"
    with pytest.raises(ComputeError) as exc:
        cli.call("fs.write", {"path": "a.txt", "content": "y",
                              "append": "yes"})
    assert exc.value.code == "SCHEMA_INVALID"


# -- worker real_router mapping ---------------------------------------------

def test_real_router_reasoning_and_structured_not_inverted():
    config = SimpleNamespace(primary_model="P", fallback_model="F",
                             structured_model="S", reasoning_model="R")
    router = real_router(SimpleNamespace(chat=lambda *a, **k: None), config)
    got = {role: router.assignments[role].model
           for role in ("planning", "coding", "debugging", "review",
                        "structured", "generation", "reasoning")}
    assert got["reasoning"] == "R" and got["review"] == "R"
    assert got["structured"] == "S" and got["coding"] == "S"
    assert got["planning"] == "S" and got["debugging"] == "S"
    assert got["generation"] == "S"


# -- trusted_projects bare string -------------------------------------------

def test_trusted_projects_bare_string_rejected(tmp_path):
    (tmp_path / "coding-loop.json").write_text(json.dumps(
        {"approval_policy": {"trusted_projects": "nova"}}))
    with pytest.raises(ValueError, match="trusted_projects"):
        load_approval_policy(tmp_path)
    (tmp_path / "coding-loop.json").write_text(json.dumps(
        {"approval_policy": {"trusted_projects": ["nova"]}}))
    assert load_approval_policy(tmp_path).trusted_projects == \
        frozenset({"nova"})


def test_dev_dashboard_trusted_projects_bare_string(tmp_path, monkeypatch):
    from nova import dev_dashboard
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "coding-loop.json").write_text(json.dumps(
        {"approval_policy": {"trusted_projects": "nova"}}))
    monkeypatch.chdir(tmp_path)
    assert dev_dashboard.trusted_projects() == []


# -- timeout_seconds honoured ------------------------------------------------

def test_timeout_seconds_enforced_by_agent(client):
    cli, _ = client
    started = time.monotonic()
    out = cli.call("proc.exec", {
        "argv": [PY, "-c", "import time; time.sleep(5)"],
        "timeout_seconds": 0.2})
    assert out["state"] == "timed_out"
    assert time.monotonic() - started < 3
    with pytest.raises(ComputeError) as exc:
        cli.call("proc.exec", {"argv": ["echo"], "timeout_seconds": "x"})
    assert exc.value.code == "SCHEMA_INVALID"


async def test_timeout_translated_to_deadline_ms():
    rec = RecordingClient()
    await _call_client(rec, "compute_exec",
                       {"argv": ["echo"], "timeout_seconds": 2.5})
    assert rec.calls[-1]["deadline_ms"] == 2500


# -- int parsing -> SCHEMA_INVALID, not INTERNAL ------------------------------

@pytest.mark.parametrize("method,params", [
    ("fs.read", {"path": "a.txt", "offset": "x"}),
    ("fs.read", {"path": "a.txt", "max_bytes": None}),
    ("fs.read", {"path": "a.txt", "offset": True}),
    ("fs.tree", {"path": ".", "max_depth": "deep"}),
])
def test_bad_int_params_schema_invalid(client, ws, method, params):
    cli, _ = client
    (ws / "a.txt").write_text("hi")
    with pytest.raises(ComputeError) as exc:
        cli.call(method, params)
    assert exc.value.code == "SCHEMA_INVALID"


# -- propagate stop premature True ---------------------------------------------

async def test_propagate_async_stop_not_reported_stopped_early():
    done = []

    class AsyncClient:
        async def emergency_stop(self):
            await asyncio.sleep(0.05)
            done.append(True)

    status = propagate_emergency_stop(AsyncClient())
    assert status["client_stop_scheduled"] is True
    assert status["client_stopped"] is False  # not yet!
    await asyncio.sleep(0.1)
    assert done == [True]


def test_propagate_sync_stop_reports_stopped():
    class SyncClient:
        stopped = False

        def emergency_stop(self):
            self.stopped = True

    c = SyncClient()
    assert propagate_emergency_stop(c)["client_stopped"] is True
    assert c.stopped


# -- bounded audit/_ops/idempotency ----------------------------------------------

def test_audit_and_ops_bounded(client, ws, monkeypatch):
    cli, agent = client
    monkeypatch.setattr(agent_mod, "MAX_AUDIT_RECORDS", 5)
    monkeypatch.setattr(agent_mod, "MAX_RETAINED_OPS", 3)
    for i in range(8):
        cli.call("health.ping")
    assert len(agent.audit_log) <= 5
    assert agent._audit_total >= 8
    for _ in range(6):
        out = cli.call("proc.exec", {"argv": [PY, "-c", "pass"]})
        assert out["state"] == "succeeded"
    assert len(agent._ops) <= 3


def test_idempotency_records_bounded(client, monkeypatch):
    cli, agent = client
    monkeypatch.setattr(protocol_mod, "MAX_IDEMPOTENCY_RECORDS", 3)
    for i in range(6):
        cli.call("fs.write", {"path": f"f{i}.txt", "content": "x"},
                 idempotency_key=f"k{i}")
    assert len(agent.guard._idempotency) <= 3


# -- config symlink ----------------------------------------------------------------

def test_config_symlink_refused(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("{}")
    link = tmp_path / "app.json"
    link.symlink_to(real)
    with pytest.raises(ConfigError, match="symlink"):
        AgentConfig.from_file(link)
    assert AgentConfig.from_file(real).primary_model  # real file ok


def test_worker_config_symlink_refused(tmp_path):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(
        {"approval_policy": {"trusted_projects": ["nova"]}}))
    (tmp_path / "coding-loop.json").symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        load_approval_policy(tmp_path)


# -- quota floor ---------------------------------------------------------------------

def test_quota_class_floor_cannot_be_underclaimed(ws):
    grant = SessionGrant(quota_class_ceiling="read")
    agent = Agent(ws, TOKEN, tier=IsolationTier.VM,
                  approval_secret=SECRET, grant=grant)
    cli = AgentClient(agent, TOKEN, approval_secret=SECRET)
    # Caller asserts quota_class=read for a mutating method.
    with pytest.raises(ComputeError) as exc:
        cli.call("fs.write", {"path": "a.txt", "content": "x"},
                 quota_class="read")
    assert exc.value.code == "POLICY_DENIED"
    assert not (ws / "a.txt").exists()


def test_quota_network_category_above_build_ceiling(ws):
    grant = SessionGrant(quota_class_ceiling="build")
    agent = Agent(ws, TOKEN, tier=IsolationTier.VM,
                  approval_secret=SECRET, grant=grant,
                  egress_allowlist=("example.com",))
    cli = AgentClient(agent, TOKEN, approval_secret=SECRET)
    with pytest.raises(ComputeError) as exc:
        cli.call("proc.exec",
                 {"argv": ["curl", "https://example.com/"]},
                 quota_class="build")
    assert exc.value.code == "POLICY_DENIED"


# -- _Op locking smoke: cancel/status race ---------------------------------------------

def test_op_cancel_status_consistent(client):
    cli, agent = client
    out = cli.call("proc.exec", {
        "argv": [PY, "-c", "import time; time.sleep(5)"], "async": True})
    op_id = out["op_id"]
    cancelled = cli.cancel(op_id)
    assert cancelled["state"] in (
        "cancelled_clean", "interrupted_effect_may_have_occurred")
    status = cli.status(op_id)
    assert status["state"] == cancelled["state"]
    assert status["result"]["state"] == cancelled["state"]


def test_setting_enabled_db_zero_overrides_config(tmp_path):
    from nova.config import AgentConfig
    from nova.core.agent_core import AgentCore
    cfg = AgentConfig()
    cfg.maintenance_decay_enabled = True
    core = AgentCore(cfg, base_dir=tmp_path)
    try:
        assert core._setting_enabled("maintenance_decay_enabled") is True
        core.db.set_setting("maintenance_decay_enabled", "0")
        assert core._setting_enabled("maintenance_decay_enabled") is False
        core.db.set_setting("maintenance_decay_enabled", "1")
        assert core._setting_enabled("maintenance_decay_enabled") is True
    finally:
        core.db.close()


def test_compile_check_timeout_honoured(tmp_path):
    from nova.coding.runners import Runners
    from nova.coding.workspace import CodingWorkspace
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n")
    ws = CodingWorkspace(repo, state_dir=tmp_path / "state")
    runners = Runners(ws)
    result = runners.compile_check(timeout=0)
    assert result["timed_out"] is True
    assert result["passed"] is False
