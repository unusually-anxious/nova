"""VM-agent protocol/agent/client tests (blueprint Appendix C, Phase 1)."""
from __future__ import annotations

import json
import os
import sys
import time

import pytest

from nova.compute.agent import (Agent, AgentLimits, classify_program,
                                verify_audit_chain)
from nova.compute.client import AgentClient, SubprocessAgentClient
from nova.compute.protocol import (SessionGrant, build_request,
                                   mint_approval_token, negotiate_version,
                                   validate_envelope)
from nova.compute.types import ComputeError, IsolationTier

TOKEN = "test-session-token-0123456789"
APPROVAL_SECRET = 'test-approval-secret-distinct'
PY = sys.executable


@pytest.fixture()
def ws(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture()
def agent(ws):
    return Agent(ws, TOKEN, tier=IsolationTier.VM, approval_secret=APPROVAL_SECRET)


@pytest.fixture()
def client(agent):
    return AgentClient(agent, TOKEN, approval_secret=APPROVAL_SECRET)


def sleep_argv(seconds=30):
    return [PY, "-c", f"import time; time.sleep({seconds})"]


# ---------------------------------------------------------------- protocol

def test_negotiate_version_highest_common_minor():
    assert negotiate_version(["1.0.0", "1.2.0"], ["1.1.0"]) == "1.1.0"
    assert negotiate_version(["1.2.3"], ["1.2.3", "1.0.0"]) == "1.2.3"
    with pytest.raises(ComputeError) as exc:
        negotiate_version(["2.0.0"], ["1.0.0"])
    assert exc.value.code == "VERSION_MISMATCH"


def test_envelope_validation():
    env = build_request("health.ping", {}, seq=1)
    assert validate_envelope(env, expect_kind="request") is env
    with pytest.raises(ComputeError) as exc:
        validate_envelope(build_request("nope.nope", {}, seq=1))
    assert exc.value.code == "METHOD_NOT_SUPPORTED"
    bad = dict(env, protocol="nova-vm-protocol/9.0")
    with pytest.raises(ComputeError) as exc:
        validate_envelope(bad)
    assert exc.value.code == "VERSION_MISMATCH"


def test_version_mismatch_handshake(agent):
    with pytest.raises(ComputeError) as exc:
        AgentClient(agent, TOKEN, protocol_versions=("2.0.0",))
    assert exc.value.code == "VERSION_MISMATCH"


def test_auth_failure(agent):
    with pytest.raises(ComputeError) as exc:
        AgentClient(agent, "wrong-token")
    assert exc.value.code == "AUTH_FAILED"
    assert any(r["decision"] == "denied" and r["error_code"] == "AUTH_FAILED"
               for r in agent.audit_log)


def test_replay_seq_rejected(agent, client):
    client.call("health.ping")
    env = build_request("health.ping", {}, seq=1)  # already used by client
    resp = agent.handle(env, auth_token=TOKEN)
    assert resp["error"]["code"] == "POLICY_DENIED"
    assert "seq" in resp["error"]["detail"]


def test_mutating_without_idempotency_key_rejected(agent, client):
    env = build_request("fs.write", {"path": "a.txt", "content": "x"}, seq=99)
    resp = agent.handle(env, auth_token=TOKEN)
    assert resp["error"]["code"] == "SCHEMA_INVALID"


def test_idempotency_replay_and_conflict(client, ws):
    key = "write-1"
    first = client.call("fs.write", {"path": "a.txt", "content": "one"},
                        idempotency_key=key)
    (ws / "a.txt").write_text("tampered")
    replay = client.call("fs.write", {"path": "a.txt", "content": "one"},
                         idempotency_key=key)
    assert replay == first
    assert (ws / "a.txt").read_text() == "tampered"  # not re-executed
    with pytest.raises(ComputeError) as exc:
        client.call("fs.write", {"path": "a.txt", "content": "two"},
                    idempotency_key=key)
    assert exc.value.code == "IDEMPOTENCY_CONFLICT"
    rec = client.reconcile(idempotency_key=key)
    assert rec["state"] == "committed"
    assert client.reconcile(idempotency_key="never-seen")["state"] == "not_seen"


def test_grant_scope_denial(ws):
    agent = Agent(ws, TOKEN)
    grant = SessionGrant(allowed_method_classes=("low",),
                         workspace_ids=("default",))
    client = AgentClient(agent, TOKEN, grant=grant)
    assert client.call("health.ping")["pong"] is True
    with pytest.raises(ComputeError) as exc:
        client.call("fs.write", {"path": "a.txt", "content": "x"})
    assert exc.value.code == "POLICY_DENIED"


def test_grant_workspace_and_expiry(ws):
    agent = Agent(ws, TOKEN)
    client = AgentClient(agent, TOKEN,
                         grant=SessionGrant(workspace_ids=("other",)))
    with pytest.raises(ComputeError) as exc:
        client.call("health.ping")
    assert exc.value.code == "POLICY_DENIED"

    agent2 = Agent(ws, TOKEN)
    client2 = AgentClient(agent2, TOKEN,
                          grant=SessionGrant(expires_at=time.time() - 1))
    with pytest.raises(ComputeError) as exc:
        client2.call("health.ping")
    assert exc.value.code == "AUTH_FAILED"


def test_approval_token_single_use_and_scope(client, ws):
    client.call("fs.write", {"path": "a.txt", "content": "x"})
    client.call("fs.write", {"path": "b.txt", "content": "x"})
    with pytest.raises(ComputeError) as exc:  # no token
        client.call("fs.delete", {"path": "a.txt"})
    assert exc.value.code == "APPROVAL_REQUIRED"
    wrong_scope = client.mint_approval("shell.exec",
                                       {"command": "echo hi"})
    with pytest.raises(ComputeError) as exc:
        client.call("fs.delete", {"path": "a.txt"},
                    approval_token=wrong_scope)
    assert exc.value.code == "APPROVAL_REQUIRED"
    token = client.mint_approval("fs.delete", {"path": "a.txt"})
    assert client.call("fs.delete", {"path": "a.txt"},
                       approval_token=token)["deleted"] is True
    with pytest.raises(ComputeError) as exc:  # reuse
        client.call("fs.delete", {"path": "b.txt"}, approval_token=token)
    assert exc.value.code == "APPROVAL_REQUIRED"
    assert (ws / "b.txt").exists()


def test_approval_token_expired(client):
    client.call("fs.write", {"path": "a.txt", "content": "x"})
    token = mint_approval_token(APPROVAL_SECRET, "fs.delete",
                                {"path": "a.txt"}, ttl_seconds=-1)
    with pytest.raises(ComputeError) as exc:
        client.call("fs.delete", {"path": "a.txt"}, approval_token=token)
    assert exc.value.code == "APPROVAL_EXPIRED"


# ---------------------------------------------------------------------- fs

@pytest.mark.parametrize("path", ["../escape.txt", "sub/../../escape.txt",
                                  "/etc/passwd", "..\\escape.txt"])
def test_jail_escapes_denied(client, path):
    with pytest.raises(ComputeError) as exc:
        client.call("fs.read", {"path": path})
    assert exc.value.code in ("POLICY_DENIED", "NOT_FOUND", "SCHEMA_INVALID")
    if path.startswith("/") or path.startswith(".."):
        assert exc.value.code == "POLICY_DENIED"


def test_jail_symlink_escape_denied(client, ws, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    try:
        os.symlink(outside, ws / "link.txt")
        os.symlink(tmp_path, ws / "linkdir")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    for path in ("link.txt", "linkdir/outside.txt"):
        with pytest.raises(ComputeError) as exc:
            client.call("fs.read", {"path": path})
        assert exc.value.code == "POLICY_DENIED"
    with pytest.raises(ComputeError) as exc:
        client.call("fs.write", {"path": "linkdir/pwned.txt", "content": "x"})
    assert exc.value.code == "POLICY_DENIED"
    assert not (tmp_path / "pwned.txt").exists()


def test_fs_roundtrip_tree_and_truncation(client):
    client.call("fs.write", {"path": "sub/a.txt", "content": "hello world"})
    read = client.call("fs.read", {"path": "sub/a.txt"})
    assert read["content"] == "hello world" and read["truncated"] is False
    capped = client.call("fs.read", {"path": "sub/a.txt", "max_bytes": 5})
    assert capped["content"] == "hello" and capped["truncated"] is True
    tree = client.call("fs.tree", {"path": "."})
    paths = {e["path"] for e in tree["entries"]}
    assert "sub" in paths and os.path.join("sub", "a.txt") in paths
    # atomic write leaves no tmp files behind
    assert not any(".nova-tmp-" in p for p in paths)


def test_fs_write_size_cap(ws):
    agent = Agent(ws, TOKEN, tier=IsolationTier.VM, limits=AgentLimits(max_write_bytes=10))
    client = AgentClient(agent, TOKEN)
    with pytest.raises(ComputeError) as exc:
        client.call("fs.write", {"path": "big.txt", "content": "x" * 11})
    assert exc.value.code == "QUOTA_EXCEEDED"


# -------------------------------------------------------------------- exec

def test_proc_exec_echo_and_metachars_literal(client):
    result = client.call("proc.exec", {"argv": ["echo", "hello"]})
    assert result["state"] == "succeeded" and result["exit_code"] == 0
    assert result["stdout"].strip() == "hello"
    result = client.call("proc.exec",
                         {"argv": ["echo", "; rm -rf /", "$(whoami)", "`id`"]})
    assert result["state"] == "succeeded"
    assert "; rm -rf /" in result["stdout"]
    assert "$(whoami)" in result["stdout"]  # literal, not interpreted


def test_unclassified_program_denied_then_approved(client):
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec", {"argv": ["rm", "-rf", "x"]})
    assert exc.value.code == "APPROVAL_REQUIRED"
    result = client.call(
        "proc.exec", {"argv": ["definitely-not-a-real-program-xyz"]},
        approval_token=client.mint_approval(
            "proc.exec",
            {"argv": ["definitely-not-a-real-program-xyz"]}))
    assert result["state"] == "failed"  # spawn failure, not policy denial
    assert "not found" in result["detail"]


def test_classification():
    assert classify_program(["git", "status"]) == ("git", "read")
    assert classify_program(["git", "commit", "-m", "x"])[1] == "build"
    assert classify_program(["git", "push"])[1] == "sensitive"
    assert classify_program(["curl", "https://x.example"])[1] == "network"
    assert classify_program(["ls"])[1] is None  # fs.* covers listing


def test_shell_disabled_by_default(client):
    with pytest.raises(ComputeError) as exc:
        client.call("shell.exec", {"command": "echo hi"},
                    approval_token=client.mint_approval(
                  "shell.exec", {"command": "echo hi"}))
    assert exc.value.code == "POLICY_DENIED"


def test_shell_enabled_requires_approval(ws):
    agent = Agent(ws, TOKEN, shell_enabled=True,
                  approval_secret=APPROVAL_SECRET)
    client = AgentClient(agent, TOKEN, approval_secret=APPROVAL_SECRET)
    with pytest.raises(ComputeError) as exc:
        client.call("shell.exec", {"command": "echo hi"})
    assert exc.value.code == "APPROVAL_REQUIRED"
    result = client.call("shell.exec", {"command": "echo hi"},
                         approval_token=client.mint_approval(
                  "shell.exec", {"command": "echo hi"}))
    assert result["state"] == "succeeded"
    assert result["stdout"].strip() == "hi"


def test_env_scrubbing(client, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "planted-secret")
    monkeypatch.setenv("SOME_TOKEN", "planted-token")
    monkeypatch.setenv("HTTP_PROXY", "http://user:pass@proxy:8080")
    code = ("import os, json; print(json.dumps(sorted(os.environ)))")
    result = client.call("proc.exec", {"argv": [PY, "-c", code]})
    assert result["state"] == "succeeded"
    keys = json.loads(result["stdout"])
    assert "FAKE_API_KEY" not in keys
    assert "SOME_TOKEN" not in keys
    assert "HTTP_PROXY" not in keys
    assert "planted" not in result["stdout"]


def test_timeout_kills_process(client):
    started = time.monotonic()
    result = client.call("proc.exec", {"argv": sleep_argv(30)},
                         deadline_ms=300)
    elapsed = time.monotonic() - started
    assert result["state"] == "timed_out"
    assert elapsed < 10


def test_output_cap_head_tail(ws):
    agent = Agent(ws, TOKEN, tier=IsolationTier.VM, limits=AgentLimits(max_output_bytes=1000))
    client = AgentClient(agent, TOKEN)
    code = "print('A' * 50000); print('TAILMARKER')"
    result = client.call("proc.exec", {"argv": [PY, "-c", code]})
    assert result["state"] == "succeeded"
    assert result["truncated"] is True
    assert result["stdout_bytes"] > 50000
    assert len(result["stdout"]) < 3000
    assert "TAILMARKER" in result["stdout"]  # tail preserved


def test_deadline_clamped(agent, client):
    env = build_request("health.ping", {}, seq=500, deadline_ms=10 ** 9)
    resp = agent.handle(env, auth_token=TOKEN)
    assert resp["deadline_ms"] == agent.limits.max_deadline_ms


def test_cwd_jailed(client):
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec", {"argv": ["pwd"], "cwd": "../"})
    assert exc.value.code == "POLICY_DENIED"
    result = client.call("proc.exec", {"argv": ["pwd"], "cwd": "."})
    assert result["state"] == "succeeded"


def test_concurrency_quota(ws):
    agent = Agent(ws, TOKEN, tier=IsolationTier.VM, limits=AgentLimits(max_concurrent_ops=1))
    client = AgentClient(agent, TOKEN)
    started = client.call("proc.exec",
                          {"argv": sleep_argv(30), "async": True})
    assert started["state"] == "in_progress"
    try:
        with pytest.raises(ComputeError) as exc:
            client.call("proc.exec", {"argv": ["echo", "hi"]})
        assert exc.value.code == "QUOTA_EXCEEDED"
    finally:
        client.cancel(started["op_id"])


def test_cancel_long_sleep(client):
    started = client.call("proc.exec",
                          {"argv": sleep_argv(30), "async": True})
    op_id = started["op_id"]
    assert client.status(op_id)["state"] == "in_progress"
    t0 = time.monotonic()
    cancelled = client.cancel(op_id)
    assert time.monotonic() - t0 < 10
    assert cancelled["state"] in (
        "cancelled_clean", "interrupted_effect_may_have_occurred")
    assert client.status(op_id)["state"] == cancelled["state"]
    # cancellation is idempotent
    assert client.cancel(op_id)["state"] == cancelled["state"]
    assert client.reconcile(op_id=op_id)["state"] in ("failed", "unknown")


def test_emergency_stop(client):
    ops = [client.call("proc.exec", {"argv": sleep_argv(30), "async": True})
           for _ in range(2)]
    t0 = time.monotonic()
    result = client.emergency_stop()
    assert time.monotonic() - t0 < 10
    assert {c["op_id"] for c in result["cancelled"]} == \
        {op["op_id"] for op in ops}
    for op in ops:
        assert client.status(op["op_id"])["state"] != "in_progress"


# ------------------------------------------------------------------- audit

def test_audit_hash_chain_and_denials(client, agent):
    client.call("fs.write", {"path": "a.txt", "content": "hunter2secret"})
    with pytest.raises(ComputeError):
        client.call("fs.read", {"path": "../escape"})
    assert verify_audit_chain(agent.audit_log)
    assert any(r["decision"] == "denied" for r in agent.audit_log)
    blob = json.dumps(agent.audit_log)
    assert "hunter2secret" not in blob  # params_hash only, never raw params
    assert all("params_hash" in r for r in agent.audit_log)


def test_audit_jsonl_file(ws, tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    agent = Agent(ws, TOKEN, audit_path=audit_path)
    client = AgentClient(agent, TOKEN)
    client.call("health.ping")
    lines = audit_path.read_text().strip().splitlines()
    assert len(lines) == len(agent.audit_log) >= 2
    assert verify_audit_chain([json.loads(line) for line in lines])


# ------------------------------------------------------------- tier/egress

def test_proot_tier_restrictions(ws):
    agent = Agent(ws, TOKEN, tier=IsolationTier.PROOT, shell_enabled=True,
                  approval_secret=APPROVAL_SECRET)
    client = AgentClient(agent, TOKEN, approval_secret=APPROVAL_SECRET)
    caps = client.call("capabilities.get")["capabilities"]
    assert caps["isolation_tier"] == "proot"
    assert "NOT a security boundary" in caps["disclosure"]
    assert "disclosure" in client.call("health.status")
    client.call("fs.write", {"path": "a.txt", "content": "x"})
    with pytest.raises(ComputeError) as exc:
        client.call("fs.delete", {"path": "a.txt"},
                    approval_token=client.mint_approval(
                  "fs.delete", {"path": "a.txt"}))
    assert exc.value.code == "POLICY_DENIED"
    with pytest.raises(ComputeError) as exc:
        client.call("shell.exec", {"command": "echo hi"},
                    approval_token=client.mint_approval(
                  "shell.exec", {"command": "echo hi"}))
    assert exc.value.code == "POLICY_DENIED"
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec", {"argv": ["rm", "a.txt"]},
                    approval_token=client.mint_approval(
                  "proc.exec", {"argv": ["rm", "a.txt"]}))
    assert exc.value.code == "POLICY_DENIED"
    # classified read/build exec still works on proot
    assert client.call("proc.exec", {"argv": ["echo", "ok"]})["state"] == \
        "succeeded"


def test_egress_classification(ws):
    agent = Agent(ws, TOKEN, egress_allowlist=("pypi.org", "*.example.com"))
    client = AgentClient(agent, TOKEN)
    assert agent.egress_allowed("pypi.org")
    assert agent.egress_allowed("files.example.com")
    assert not agent.egress_allowed("evil.example.org")
    assert not agent.egress_allowed("")
    # denied before exec: no network touched, curl need not even exist
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec",
                    {"argv": ["curl", "https://evil.example.org/x"]})
    assert exc.value.code == "POLICY_DENIED"
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec", {"argv": ["wget", "https://pypi.org.evil.io"]})
    assert exc.value.code == "POLICY_DENIED"


# -------------------------------------------------------------- subprocess

def test_subprocess_client_end_to_end(ws):
    with SubprocessAgentClient(ws, TOKEN, tier=IsolationTier.VM) as client:
        assert client.protocol_version == "1.0.0"
        assert client.capabilities["isolation_tier"] == "vm"
        assert client.call("health.ping")["pong"] is True
        client.call("fs.write", {"path": "sub/a.txt", "content": "via stdio"})
        assert client.call("fs.read", {"path": "sub/a.txt"})["content"] == \
            "via stdio"
        result = client.call("proc.exec", {"argv": ["echo", "subprocess"]})
        assert result["state"] == "succeeded"
        assert result["stdout"].strip() == "subprocess"
        started = client.call("proc.exec",
                              {"argv": sleep_argv(30), "async": True})
        cancelled = client.cancel(started["op_id"])
        assert cancelled["state"] != "in_progress"
    assert (ws / "sub" / "a.txt").read_text() == "via stdio"


def test_subprocess_client_wrong_token(ws):
    with pytest.raises(ComputeError) as exc:
        SubprocessAgentClient(ws, "wrong-token", agent_token=TOKEN)
    assert exc.value.code == "AUTH_FAILED"


def test_subprocess_emergency_stop(ws):
    client = SubprocessAgentClient(ws, TOKEN, tier=IsolationTier.VM)
    try:
        started = client.call("proc.exec",
                              {"argv": sleep_argv(30), "async": True})
        result = client.emergency_stop()
        assert any(c["op_id"] == started["op_id"]
                   for c in result.get("cancelled", []))
        assert client.status(started["op_id"])["state"] != "in_progress"
    finally:
        client.close()
