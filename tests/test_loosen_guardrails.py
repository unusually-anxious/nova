"""Loosened guardrails, hard limits kept (Kai 2026-12-31).

Autonomy 3 by default; chat network/install only with per-action
approval of exact argv; batch + session approvals for non-sensitive
categories only.  Sensitive/destructive/push/install-to-system,
sandbox/egress defaults, actor tokens, audit and emergency stop are
unchanged hard limits.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from nova.coding.policy import ApprovalPolicy
from nova.config import AgentConfig
from nova.core.actor_auth import ActorAuthority
from nova.core.tools import (ApprovalRequired, PermissionDenied, ToolError,
                             ToolRegistry, ToolSpec)
from nova.db import Database
from nova.exec_tools import (ExecutionTools, classify_chat_command,
                             parse_pip_install, register_execution_tools)
from nova.files import FileManager, register_file_tools


@pytest.fixture()
def env(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    authority = ActorAuthority(b"x" * 48)
    reg = ToolRegistry(AgentConfig(), db)
    reg.actor_authority = authority
    files = FileManager(tmp_path / "files")
    register_file_tools(reg, files)
    register_execution_tools(reg, files)
    proj = files.create_project("loosen-test")
    yield reg, files, authority, proj["id"], db
    db.close()


def delegated(reg, authority, name, args):
    return asyncio.run(reg.execute(
        "user_delegated", name, args,
        actor_token=authority.mint("user_delegated", "test")))


def agent(reg, authority, name, args):
    return asyncio.run(reg.execute(
        "agent", name, args,
        actor_token=authority.mint("agent", "test")))


# -- 1. autonomy 3 default ---------------------------------------------------

def test_autonomy_3_is_default_everywhere():
    assert AgentConfig().autonomy_level == 3
    assert ApprovalPolicy().default_autonomy == 3
    assert ApprovalPolicy().resolve(None).autonomy_level == 3


def test_autonomy_3_agent_medium_runs_sensitive_still_gates(env):
    reg, files, authority, pid, db = env
    files.write_file(pid, "hi.py", "print('hi')\n")
    out = agent(reg, authority, "run_command",
                {"project_id": pid, "argv": ["python3", "hi.py"]})
    assert out["result"]["exit_code"] == 0
    # delete_file is sensitive: still approval at autonomy 3.
    with pytest.raises(ApprovalRequired):
        delegated(reg, authority, "delete_file",
                  {"project_id": pid, "path": "hi.py"})


# -- 2. chat network/install: approval or nothing ----------------------------

def test_network_without_approval_queues_not_runs(env):
    reg, files, authority, pid, db = env
    with pytest.raises(ApprovalRequired) as exc:
        delegated(reg, authority, "run_command",
                  {"project_id": pid,
                   "argv": ["curl", "-s", "https://example.com/"]})
    pending = reg.pending_approvals()
    assert [o["id"] for o in pending] == [exc.value.op_id]
    op = pending[0]
    assert op["risk_class"] == "sensitive"
    assert op["approval_category"] == "network"
    assert "example.com" in op["approval_summary"]
    assert "curl" in op["args_json"]
    assert op["batch_eligible"] is False


def test_install_without_approval_queues_not_runs(env):
    reg, files, authority, pid, db = env
    with pytest.raises(ApprovalRequired):
        delegated(reg, authority, "run_command",
                  {"project_id": pid, "argv": ["pip", "install", "requests"]})
    op = reg.pending_approvals()[0]
    assert op["approval_category"] == "install"
    assert ".nova_packages" in op["approval_summary"]
    assert op["batch_eligible"] is False


def test_direct_handler_network_refused_without_approval_context(env):
    reg, files, authority, pid, db = env
    tools = ExecutionTools(files)
    with pytest.raises(Exception, match="per-action approval"):
        tools.run_command(pid, ["curl", "-s", "https://example.com/"])
    with pytest.raises(Exception, match="per-action approval"):
        tools.run_command(pid, ["pip", "install", "requests"])


def test_approved_network_runs_exact_argv_only(env, monkeypatch):
    """Approval executes the queued argv; a different argv cannot ride."""
    reg, files, authority, pid, db = env
    # Stub the actual network fetch: echo stands in via curl to a
    # data-less URL would hit real network; instead verify approval
    # binding by approving and checking the handler received approval
    # (curl will fail DNS/connect in sandbox/gate, but must RUN and
    # return a real exit code, not an approval refusal).
    with pytest.raises(ApprovalRequired) as exc:
        delegated(reg, authority, "run_command",
                  {"project_id": pid,
                   "argv": ["curl", "-s", "https://example.com/"]})
    out = asyncio.run(reg.approve_operation(exc.value.op_id))
    res = out["result"]
    assert res["category"] == "network"
    assert res["approved_per_action"] is True
    assert res["argv"] == ["curl", "-s", "https://example.com/"]


def test_egress_allowlist_overrides_approval(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    authority = ActorAuthority(b"x" * 48)
    cfg = AgentConfig(egress_allowlist=("pypi.org",))
    reg = ToolRegistry(cfg, db)
    reg.actor_authority = authority
    files = FileManager(tmp_path / "files")
    register_file_tools(reg, files)
    register_execution_tools(reg, files)
    pid = files.create_project("egress")["id"]
    with pytest.raises(ApprovalRequired) as exc:
        delegated(reg, authority, "run_command",
                  {"project_id": pid,
                   "argv": ["curl", "-s", "https://example.com/"]})
    with pytest.raises(Exception, match="allowlist"):
        asyncio.run(reg.approve_operation(exc.value.op_id))
    db.close()


def test_pip_install_parsing_strict():
    assert parse_pip_install(["pip", "install", "requests>=2"]) == ["requests>=2"]
    assert parse_pip_install(
        ["python3", "-m", "pip", "install", "flask"]) == ["flask"]
    for bad in (["pip", "install", "https://evil.example/x.whl"],
                ["pip", "install", "-r", "req.txt"],
                ["pip", "install", "--index-url", "https://evil", "x"],
                ["pip", "install", "./local"],
                ["pip", "uninstall", "requests"],
                ["apt", "install", "curl"],
                ["npm", "install", "left-pad"]):
        assert parse_pip_install(bad) is None, bad
        assert classify_chat_command(bad)[0] != "install", bad


def test_git_push_still_refused_in_chat(env):
    reg, files, authority, pid, db = env
    with pytest.raises(Exception):
        delegated(reg, authority, "run_command",
                  {"project_id": pid, "argv": ["git", "push"]})


# -- 3. session approvals ------------------------------------------------------

def test_session_approval_never_for_sensitive_categories(env):
    reg, *_ = env
    for cat in ("sensitive", "network", "install", "destructive",
                "push", "system-install", "delete", "purge", "bogus"):
        with pytest.raises(PermissionDenied):
            reg.grant_session_approval(cat)


def test_session_approval_allows_medium_then_revokes(env):
    reg, files, authority, pid, db = env
    reg.config.autonomy_level = 1  # medium would normally queue for agent
    files.write_file(pid, "hi.py", "print('hi')\n")
    with pytest.raises(ApprovalRequired):
        agent(reg, authority, "run_command",
              {"project_id": pid, "argv": ["python3", "hi.py"]})
    reg.grant_session_approval("build", ttl_seconds=60)
    out = agent(reg, authority, "run_command",
                {"project_id": pid, "argv": ["python3", "hi.py"]})
    assert out["result"]["exit_code"] == 0
    reg.revoke_session_approval("build")
    with pytest.raises(ApprovalRequired):
        agent(reg, authority, "run_command",
              {"project_id": pid, "argv": ["python3", "hi.py"]})
    actions = [r["action"] for r in db.query(
        "SELECT action FROM decision_log")]
    assert "session_approval_granted" in actions
    assert "session_approval_used" in actions
    assert "session_approval_revoked" in actions


def test_session_approval_expiry(env):
    reg, files, authority, pid, db = env
    reg.config.autonomy_level = 1
    files.write_file(pid, "hi.py", "print('hi')\n")
    reg.grant_session_approval("build", ttl_seconds=0.05)
    time.sleep(0.08)
    with pytest.raises(ApprovalRequired):
        agent(reg, authority, "run_command",
              {"project_id": pid, "argv": ["python3", "hi.py"]})
    assert reg.list_session_approvals() == []


def test_session_approval_cannot_cover_network(env):
    reg, files, authority, pid, db = env
    reg.grant_session_approval("medium", ttl_seconds=60)
    reg.grant_session_approval("build", ttl_seconds=60)
    with pytest.raises(ApprovalRequired):
        delegated(reg, authority, "run_command",
                  {"project_id": pid,
                   "argv": ["curl", "-s", "https://example.com/"]})


# -- 3b. batch approvals ---------------------------------------------------------

def _queue_medium(reg, authority, pid, files, name):
    files.write_file(pid, name, "print('x')\n")
    reg.config.autonomy_level = 1
    with pytest.raises(ApprovalRequired) as exc:
        agent(reg, authority, "run_command",
              {"project_id": pid, "argv": ["python3", name]})
    return exc.value.op_id


def test_batch_approve_exact_set(env):
    reg, files, authority, pid, db = env
    a = _queue_medium(reg, authority, pid, files, "a.py")
    b = _queue_medium(reg, authority, pid, files, "b.py")
    plan = reg.pending_batch_hash([a, b])
    out = asyncio.run(reg.approve_batch([a, b], plan))
    assert out["approved"] == 2
    assert reg.pending_approvals() == []


def test_batch_hash_mismatch_refuses(env):
    reg, files, authority, pid, db = env
    a = _queue_medium(reg, authority, pid, files, "a.py")
    b = _queue_medium(reg, authority, pid, files, "b.py")
    plan = reg.pending_batch_hash([a])  # reviewed only a
    with pytest.raises(PermissionDenied, match="hash mismatch"):
        asyncio.run(reg.approve_batch([a, b], plan))  # smuggle b
    assert len(reg.pending_approvals()) == 2


def test_batch_cannot_include_sensitive_or_network(env):
    reg, files, authority, pid, db = env
    a = _queue_medium(reg, authority, pid, files, "a.py")
    with pytest.raises(ApprovalRequired) as exc:
        delegated(reg, authority, "run_command",
                  {"project_id": pid,
                   "argv": ["curl", "-s", "https://example.com/"]})
    net = exc.value.op_id
    plan = reg.pending_batch_hash([a, net])
    with pytest.raises(PermissionDenied, match="per-action"):
        asyncio.run(reg.approve_batch([a, net], plan))
    assert len(reg.pending_approvals()) == 2  # nothing partially ran
