"""Remediation regression tests: E10 (local-tier proc.exec) + F9
(fake-cloud billable gating).

E10: on non-VM tiers (none/container/proot) proc.exec is limited to
declared commands; inline interpreter code, installer modules, git
-c bypasses and shell-metachar programs need a single-use step-up
approval token (proot: always denied).  VM tiers are unchanged.

F9: every billable cloud action (provision/start/resize/snapshot/
restore-to-larger/destroy-keep-volume/migration) is approval- and
budget-gated and charged, in the fake provider exactly as a real
one; no ungated billable path in any provider (Termux M3 included).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from nova.compute.adapters import (CloudAdapter, FakeCloudProvider,
                                   LocalAgentAdapter, TermuxAdapter,
                                   validate_spec)
from nova.compute.agent import Agent, declared_command_violation
from nova.compute.budgets import BudgetEnvelopes, mint_approval_record
from nova.compute.client import AgentClient
from nova.compute.types import (ApprovalRecord, ComputeError, IsolationTier,
                                LifecycleState, spec_hash)

TOKEN = "test-session-token-0123456789"
APPROVAL_SECRET = "test-approval-secret-distinct"
SPEC = {"vcpu": 2, "ram_mb": 4096, "disk_gb": 40, "image": "nova-debian-13"}
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def make_client(tmp_path, tier=IsolationTier.NONE, **agent_kw):
    agent = Agent(tmp_path / "ws", TOKEN, tier=tier,
                  approval_secret=APPROVAL_SECRET, **agent_kw)
    return agent, AgentClient(agent, TOKEN,
                              approval_secret=APPROVAL_SECRET)


APPROVAL_KEY = b"test-approver-signing-key-0123456789"  # WS2 A7
def approval(action, spec=None, hours=2, max_cost_high=100.0,
             workspace_id="cloud-burst"):
    return mint_approval_record(
        APPROVAL_KEY, action, validate_spec(spec or SPEC), workspace_id,
        max_cost_high=max_cost_high, ttl_seconds=int(hours * 3600), now=NOW)


def cloud(budgets=None):
    return CloudAdapter(provider=FakeCloudProvider(),
                        budgets=budgets or BudgetEnvelopes(50, 100, 500),
                        clock=lambda: NOW,
                        approval_signing_key=APPROVAL_KEY)


def running_cloud(budgets=None):
    adapter = cloud(budgets)
    adapter.provision(SPEC, "p", approval("provision", SPEC))
    adapter.start("s", approval("start", SPEC))
    return adapter


# --------------------------------------------------------------------- E10

@pytest.mark.parametrize("argv", [
    ["python3", "-c", "import os"],
    ["python3", "-cimport os"],
    ["python3", "-Ic", "import os"],
    ["python", "-m", "pip", "install", "x"],
    ["python3", "-mpip", "install", "x"],
    ["python3", "-m", "ensurepip"],
    ["python3", "-"],
    ["python3", "/tmp/evil.py"],
    ["python3", "../evil.py"],
    ["python3", "-m", "pytest", "/tmp"],
    ["pytest", "-p", "evil_plugin"],
    ["pytest", "-o", "addopts=--evil"],
    ["git", "-c", "core.sshCommand=evil", "status"],
    ["git", "--git-dir=/tmp/other/.git", "log"],
    ["git", "checkout", "main"],
    ["git", "push"],
    ["echo;rm", "hi"],
    ["./python3", "script.py"],
    ["/usr/bin/python3", "script.py"],
    ["FOO=bar", "echo", "hi"],
    ["python3", "-X", "dev", "-c", "import os"],
    ["python3", "-W", "ignore", "-m", "pip", "install", "x"],
    ["pytest", "-oaddopts=--evil"],
    ["curl", "-o/tmp/evil", "https://pypi.org/x"],
])
def test_declared_command_violations(argv):
    assert declared_command_violation(argv) is not None


@pytest.mark.parametrize("argv", [
    ["echo", "hello; $(whoami) `id`"],      # literal args, no shell
    ["true"],
    ["python3", "script.py", "-c", "script-arg-not-interpreter-flag"],
    ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
    ["pytest", "-q", "tests/test_x.py"],
    ["git", "status"],
    ["git", "log", "--oneline"],
    ["git", "add", "a.txt"],
    ["curl", "https://pypi.org/x"],
])
def test_declared_commands_allowed(argv):
    assert declared_command_violation(argv) is None


@pytest.mark.parametrize("tier", [IsolationTier.NONE,
                                  IsolationTier.CONTAINER])
def test_e10_python_c_refused_tier_labelled(tmp_path, tier):
    _agent, client = make_client(tmp_path, tier=tier)
    outside = tmp_path / "outside.txt"
    code = f"open({str(outside)!r}, 'w').write('escaped')"
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec", {"argv": ["python3", "-c", code]})
    assert exc.value.code == "APPROVAL_REQUIRED"
    assert f"isolation_tier={tier.value}" in exc.value.detail
    assert not outside.exists()


def test_e10_step_up_token_allows_once(tmp_path):
    _agent, client = make_client(tmp_path)
    token = client.mint_approval(
        "proc.exec",
        {"argv": ["python3", "-c", "print('stepped-up')"]})
    result = client.call(
        "proc.exec", {"argv": ["python3", "-c", "print('stepped-up')"]},
        approval_token=token)
    assert result["state"] == "succeeded"
    assert "stepped-up" in result["stdout"]
    assert result["category"] == "build-approved"
    with pytest.raises(ComputeError) as exc:      # single-use
        client.call("proc.exec",
                    {"argv": ["python3", "-c", "print('again')"]},
                    approval_token=token)
    assert exc.value.code == "APPROVAL_REQUIRED"


def test_e10_declared_commands_still_run_locally(tmp_path):
    _agent, client = make_client(tmp_path)
    assert client.call("proc.exec",
                       {"argv": ["echo", "ok"]})["state"] == "succeeded"
    (tmp_path / "ws" / "hello.py").write_text("print('from-script')\n")
    result = client.call("proc.exec", {"argv": ["python3", "hello.py"]})
    assert result["state"] == "succeeded"
    assert "from-script" in result["stdout"]


def test_e10_proot_no_step_up_override(tmp_path):
    _agent, client = make_client(tmp_path, tier=IsolationTier.PROOT)
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec",
                    {"argv": ["python3", "-c", "print(1)"]},
                    approval_token=client.mint_approval(
                        "proc.exec",
                        {"argv": ["python3", "-c", "print(1)"]}))
    assert exc.value.code == "POLICY_DENIED"
    assert "isolation_tier=proot" in exc.value.detail
    # Declared read commands still work on proot.
    assert client.call("proc.exec",
                       {"argv": ["echo", "ok"]})["state"] == "succeeded"


@pytest.mark.parametrize("tier", [IsolationTier.VM, IsolationTier.CLOUD_VM])
def test_e10_vm_tier_unchanged(tmp_path, tier):
    _agent, client = make_client(tmp_path, tier=tier)
    result = client.call(
        "proc.exec", {"argv": ["python3", "-c", "print('vm-code')"]})
    assert result["state"] == "succeeded"
    assert result["category"] == "build"


def test_e10_shell_local_tier_needs_step_up(tmp_path):
    _agent, client = make_client(tmp_path, shell_enabled=True)
    with pytest.raises(ComputeError) as exc:
        client.call("shell.exec", {"command": "echo hi"})
    assert exc.value.code == "APPROVAL_REQUIRED"
    result = client.call(
        "shell.exec", {"command": "echo hi"},
        approval_token=client.mint_approval(
            "shell.exec", {"command": "echo hi"}))
    assert result["state"] == "succeeded"


def test_e10_non_vm_disclosure(tmp_path):
    agent, _client = make_client(tmp_path)
    caps = agent.capabilities_dict()
    assert "isolation_tier=none" in caps["disclosure"]
    assert "declared commands" in caps["disclosure"]


def test_e10_git_c_bypass_refused_locally(tmp_path):
    _agent, client = make_client(tmp_path)
    with pytest.raises(ComputeError) as exc:
        client.call("proc.exec", {"argv": [
            "git", "-c", "core.sshCommand=touch /tmp/pwned", "fetch"]})
    assert exc.value.code == "APPROVAL_REQUIRED"
    assert "isolation_tier=none" in exc.value.detail


# ---------------------------------------------------------------------- F9

def test_f9_start_charged():
    budgets = BudgetEnvelopes(50, 100, 500)
    adapter = cloud(budgets)
    adapter.provision(SPEC, "p", approval("provision", SPEC))
    after_provision = budgets.envelopes["per_job"].spent
    assert after_provision > 0
    adapter.start("s", approval("start", SPEC))
    assert budgets.envelopes["per_job"].spent > after_provision


def test_f9_snapshot_gated_and_charged():
    budgets = BudgetEnvelopes(50, 100, 500)
    adapter = running_cloud(budgets)
    before = budgets.envelopes["per_job"].spent
    with pytest.raises(ComputeError) as exc:      # ungated: refused
        adapter.snapshot("snap", "snap-ungated")
    assert exc.value.code == "APPROVAL_REQUIRED"
    assert adapter.provider.snapshots == {}       # no provider call
    assert budgets.envelopes["per_job"].spent == before
    snap = adapter.snapshot("snap", "snap-1", approval("snapshot", SPEC))
    assert snap.snapshot_id
    assert budgets.envelopes["per_job"].spent > before
    # Idempotent replay: no re-gate, no double charge.
    charged = budgets.envelopes["per_job"].spent
    replay = adapter.snapshot("snap", "snap-1")
    assert replay.snapshot_id == snap.snapshot_id
    assert budgets.envelopes["per_job"].spent == charged


def test_f9_snapshot_approval_single_use_and_budget():
    adapter = running_cloud()
    record = approval("snapshot", SPEC)
    adapter.snapshot("a", "k1", record)
    with pytest.raises(ComputeError):             # consumed
        adapter.snapshot("b", "k2", record)
    # Headroom fits provision+start charges but not snapshot storage.
    tiny = running_cloud(BudgetEnvelopes(0.57, 0.57, 0.57))
    with pytest.raises(ComputeError) as exc:      # over budget headroom
        tiny.snapshot("a", "k1", approval("snapshot", SPEC))
    assert exc.value.code == "BUDGET_EXCEEDED"
    assert tiny.provider.snapshots == {}


def test_f9_no_budgets_configured_refuses_billable():
    adapter = CloudAdapter(provider=FakeCloudProvider(), budgets=None,
                           clock=lambda: NOW,
                           approval_signing_key=APPROVAL_KEY)
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p", approval("provision", SPEC))
    assert exc.value.code == "BUDGET_EXCEEDED"
    assert adapter.provider.instances == {}


def test_f9_destroy_keep_volume_gated_and_charged():
    budgets = BudgetEnvelopes(50, 100, 500)
    adapter = running_cloud(budgets)
    adapter.stop("stop")                          # stop never gated
    before = budgets.envelopes["per_job"].spent
    with pytest.raises(ComputeError):
        adapter.destroy(keep_volume=True, key="d-ungated")
    assert adapter.state is LifecycleState.STOPPED
    adapter.destroy(keep_volume=True, key="d",
                    approval=approval("destroy", SPEC))
    assert budgets.envelopes["per_job"].spent > before
    assert adapter.provider.orphaned_resources()["volumes"]


def test_f9_destroy_without_volume_ungated():
    adapter = running_cloud()
    adapter.stop("stop")
    adapter.destroy(keep_volume=False, key="d")   # stops billing: free
    assert adapter.state is LifecycleState.ABSENT


def test_f9_restore_larger_charged_same_size_free():
    budgets = BudgetEnvelopes(50, 100, 500)
    adapter = running_cloud(budgets)
    snap = adapter.snapshot("snap", "snap-1", approval("snapshot", SPEC))
    before = budgets.envelopes["per_job"].spent
    adapter.restore(snap.snapshot_id, "r1")       # same size: no gate
    assert budgets.envelopes["per_job"].spent == before
    bigger = {**SPEC, "disk_gb": 80}
    with pytest.raises(ComputeError):
        adapter.restore(snap.snapshot_id, "r2", target_disk_gb=80)
    adapter.restore(snap.snapshot_id, "r3", approval("restore", bigger),
                    target_disk_gb=80)
    assert budgets.envelopes["per_job"].spent > before


def test_f9_illegal_transition_does_not_burn_approval():
    adapter = cloud()
    adapter.provision(SPEC, "p", approval("provision", SPEC))
    record = approval("snapshot", SPEC)
    with pytest.raises(ComputeError) as exc:      # stopped: needs running
        adapter.snapshot("snap", "k1", record)
    assert exc.value.code == "ILLEGAL_TRANSITION"
    assert record.consumed_at is None
    adapter.start("s", approval("start", SPEC))
    adapter.snapshot("snap", "k2", record)        # approval still valid


def test_f9_termux_m3_snapshot_and_start_gated_charged():
    budgets = BudgetEnvelopes(50, 100, 500)
    adapter = TermuxAdapter(mode="M3", budgets=budgets,
                            approval_signing_key=APPROVAL_KEY)
    future = lambda action: mint_approval_record(  # noqa: E731
        APPROVAL_KEY, action, validate_spec(SPEC), "phone",
        max_cost_high=100.0, ttl_seconds=86400)
    with pytest.raises(ComputeError):
        adapter.provision(SPEC, "p-ungated")
    adapter.provision(SPEC, "p", future("provision"))
    after_provision = budgets.envelopes["per_job"].spent
    assert after_provision > 0
    with pytest.raises(ComputeError):
        adapter.start("s-ungated")
    adapter.start("s", future("start"))
    after_start = budgets.envelopes["per_job"].spent
    assert after_start > after_provision
    with pytest.raises(ComputeError):
        adapter.snapshot("snap", "snap-ungated")
    adapter.snapshot("snap", "snap-1", future("snapshot"))
    assert budgets.envelopes["per_job"].spent > after_start


def test_f9_local_snapshot_not_billable(tmp_path):
    adapter = LocalAgentAdapter(workspace_dir=tmp_path / "ws")
    adapter.provision(SPEC, "p")
    adapter.start("s")
    snap = adapter.snapshot("snap1", "snap")      # local: no charge/gate
    assert snap.snapshot_id == "snap1"
    assert adapter.describe_capabilities().billable is False


def test_f9_billable_actions_declared():
    assert {"provision", "start", "resize", "snapshot", "restore",
            "destroy", "migration"} <= set(CloudAdapter.billable_actions)
