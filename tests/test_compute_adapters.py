"""Phase 1 compute adapters/policy/budgets/config (blueprint 4.3-4.9)."""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from nova.compute.adapters import (
    CloudAdapter, FakeCloudProvider, FakeRunner, LocalAgentAdapter,
    QemuKvmAdapter, SubprocessRunner, TermuxAdapter, VirtualBoxAdapter,
    conformance_check, validate_spec, normalize_windows_path, parse_kvm_probe_output,
    probe_qemu_capabilities, windows_path_key)
from nova.compute.budgets import (HONEST_LIMIT_NOTE, BudgetEnvelopes,
                                  evaluate_runtime_policy,
                                  mint_approval_record, validate_approval)
from nova.compute.compute_config import (ComputeConfig, ConfigError,
                                         example_config_dict)
from nova.compute.policy import (Candidate, JobRequirements, MigrationPlan,
                                 MigrationState, PlacementPolicy,
                                 select_backend)
from nova.compute.types import (ApprovalRecord, BackendKind, ComputeError,
                                CostEstimate, IsolationTier, LifecycleState,
                                spec_hash)

SPEC = {"vcpu": 2, "ram_mb": 4096, "disk_gb": 40, "image": "nova-debian-13"}
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


APPROVAL_KEY = b"test-approver-signing-key-0123456789"  # WS2 A7
def approval(action, spec=None, hours=2, max_cost_high=100.0,
             workspace_id="cloud-burst", **kw):
    # WS2 A7: signed, exact-parameter-bound records only.
    return mint_approval_record(
        APPROVAL_KEY, action, validate_spec(spec or SPEC), workspace_id,
        max_cost_high=max_cost_high, ttl_seconds=int(hours * 3600),
        now=NOW, **kw)


def approval_factory(action, spec):
    return approval(action, spec)


def cloud(budgets=None):
    return CloudAdapter(provider=FakeCloudProvider(),
                        budgets=budgets or BudgetEnvelopes(50, 100, 500),
                        clock=lambda: NOW,
                        approval_signing_key=APPROVAL_KEY)


def all_adapters(tmp_path):
    return [
        QemuKvmAdapter(runner=FakeRunner()),
        VirtualBoxAdapter(runner=FakeRunner()),
        cloud(),
        TermuxAdapter(mode="M1"),
        TermuxAdapter(mode="M2"),
        TermuxAdapter(mode="M3",
                      budgets=BudgetEnvelopes(50, 100, 500),
                      approval_signing_key=APPROVAL_KEY),
        LocalAgentAdapter(workspace_dir=tmp_path / "ws"),
    ]


# --- conformance across every adapter -------------------------------------

def test_conformance_all_adapters(tmp_path):
    for adapter in all_adapters(tmp_path):
        # Termux M3 gates on the shared cloud clock (real now), so its
        # approval must expire in the real future, not at NOW.
        def factory(action, spec, _a=adapter):
            hours = 2 if isinstance(_a, CloudAdapter) else 24 * 365
            return approval(action, spec, hours=hours,
                            workspace_id=_a.name)
        results = conformance_check(adapter, approval_factory=factory,
                                    spec=dict(SPEC))
        failures = [(n, d) for n, ok, d in results if not ok]
        assert not failures, f"{adapter.name}: {failures}"
        assert len(results) >= 4


def test_conformance_cloud_without_approval_fails_cleanly():
    results = conformance_check(cloud(), spec=dict(SPEC))
    by_name = dict((n, ok) for n, ok, _ in results)
    assert by_name["capabilities"] and by_name["estimate_cost_range"]
    assert not by_name["provision"]


# --- lifecycle / idempotency ----------------------------------------------

def test_illegal_transitions_refused():
    adapter = QemuKvmAdapter(runner=FakeRunner())
    with pytest.raises(ComputeError) as exc:
        adapter.start("k1")
    assert exc.value.code == "ILLEGAL_TRANSITION"
    adapter.provision(SPEC, "k2")
    with pytest.raises(ComputeError):
        adapter.pause("k3")                      # stopped -> paused
    with pytest.raises(ComputeError):
        adapter.snapshot("s1", "k4")             # snapshot needs running
    adapter.start("k5")
    with pytest.raises(ComputeError):
        adapter.destroy(keep_volume=True, key="k6")   # running: stop first
    assert adapter.state is LifecycleState.RUNNING


def test_idempotency_and_key_rules():
    runner = FakeRunner()
    adapter = QemuKvmAdapter(runner=runner)
    first = adapter.provision(SPEC, "prov-1")
    calls_after = len(runner.calls)
    again = adapter.provision(SPEC, "prov-1")
    assert again.instance_id == first.instance_id
    assert len(runner.calls) == calls_after      # hook not re-run
    with pytest.raises(ComputeError) as exc:
        adapter.start("prov-1")                  # key reuse, other op
    assert exc.value.code == "IDEMPOTENCY_KEY_REUSE"
    with pytest.raises(ComputeError) as exc:
        adapter.start("")
    assert exc.value.code == "IDEMPOTENCY_KEY_REQUIRED"
    adapter.start("start-1")
    adapter.start("start-1")
    adapter.stop("stop-1")
    adapter.stop("stop-2")                       # target-state no-op
    adapter.destroy(keep_volume=False, key="destroy-1")
    adapter.destroy(keep_volume=False, key="destroy-2")  # absent = success
    assert adapter.state is LifecycleState.ABSENT


def test_audit_callbacks_and_quarantine():
    seen = []
    adapter = LocalAgentAdapter(workspace_dir="/tmp/nova-audit-ws",
                                audit_callbacks=[seen.append])
    adapter.provision(SPEC, "p")
    adapter.start("s")
    adapter.quarantine("suspected compromise")
    assert adapter.state is LifecycleState.QUARANTINED
    with pytest.raises(ComputeError):
        adapter.exit_quarantine(actor="core")
    adapter.exit_quarantine(actor="kai")
    assert seen and len(seen) == len(adapter.audit_log)
    adapter.destroy(keep_volume=False, key="d")


def test_failed_provision_lands_in_failed():
    runner = FakeRunner().fail_next("no space")
    adapter = QemuKvmAdapter(runner=runner)
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p")
    assert exc.value.code == "COMMAND_FAILED"
    assert adapter.state is LifecycleState.FAILED


# --- runner ----------------------------------------------------------------

def test_runner_argv_only_and_fake_scripting():
    runner = FakeRunner()
    with pytest.raises(ComputeError):
        runner.run("rm -rf /")                   # shell string refused
    with pytest.raises(ComputeError):
        SubprocessRunner().run("echo hi")
    result = SubprocessRunner().run(["python3", "-c", "print('ok')"])
    assert result.returncode == 0 and "ok" in result.stdout
    runner.script(RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        runner.run(["VBoxManage", "list", "vms"])
    assert runner.calls[-1] == ("VBoxManage", "list", "vms")


# --- QEMU argv --------------------------------------------------------------

def test_qemu_argv_safety_and_caps():
    runner = FakeRunner()
    adapter = QemuKvmAdapter(runner=runner, kvm_available=True)
    adapter.provision(SPEC, "p")
    create = runner.calls[0]
    assert create[:4] == ("qemu-img", "create", "-f", "qcow2")
    assert create[-1] == "40G"
    adapter.start("s")
    argv = list(runner.calls[-1])
    joined = " ".join(argv)
    assert "-display" in argv and argv[argv.index("-display") + 1] == "none"
    assert argv[argv.index("-smp") + 1] == "2"
    assert argv[argv.index("-m") + 1] == "4096"
    assert joined.count("hostfwd=") == 1         # single agent channel
    assert "hostfwd=tcp:127.0.0.1:2222-:8765" in joined
    for forbidden in ("virtfs", "-fsdev", "smb", "9p"):
        assert forbidden not in joined           # no shared folders
    assert "accel=kvm" in joined
    adapter.snapshot("pre-job", "snap")
    assert runner.argv_containing("snapshot")[0][:3] == (
        "qemu-img", "snapshot", "-c")


def test_qemu_probe_parse_and_tcg_fallback():
    assert parse_kvm_probe_output("INFO: /dev/kvm exists\n"
                                  "KVM acceleration can be used")
    assert not parse_kvm_probe_output("KVM acceleration can not be used")
    assert not parse_kvm_probe_output("nothing here")
    assert probe_qemu_capabilities(False)["accelerator"] == "tcg"
    argv = QemuKvmAdapter(runner=FakeRunner(),
                          kvm_available=False).build_start_argv(SPEC)
    assert "accel=tcg" in " ".join(argv)
    caps = QemuKvmAdapter(runner=FakeRunner(),
                          kvm_available=False).describe_capabilities()
    assert "tcg-emulation" in caps.features


# --- VirtualBox argv + windows paths ----------------------------------------

def test_vbox_argv_safety_and_caps():
    runner = FakeRunner()
    adapter = VirtualBoxAdapter(runner=runner)
    adapter.provision(SPEC, "p")
    flat = [" ".join(c) for c in runner.calls]
    modify = next(c for c in flat if "modifyvm" in c)
    assert "--cpus 2" in modify and "--memory 4096" in modify
    assert "--clipboard-mode disabled" in modify
    assert "--draganddrop disabled" in modify
    assert modify.count("natpf1") == 1
    assert "agent,tcp,127.0.0.1,2223,,8765" in modify
    assert not any("sharedfolder" in c for c in flat)
    adapter.start("s")
    assert runner.calls[-1][-2:] == ("--type", "headless")
    adapter.snapshot("pre-job", "snap")
    assert "snapshot" in runner.calls[-1] and "take" in runner.calls[-1]
    adapter.stop("stop")
    assert runner.calls[-1][-1] == "acpipowerbutton"
    adapter.destroy(keep_volume=True, key="d")
    assert "--delete" not in runner.calls[-1]    # volume kept explicitly
    caps = adapter.describe_capabilities()
    assert caps.host_os == "windows"
    assert "shared-folders-disabled" in caps.features


@pytest.mark.parametrize("raw,expected", [
    (r"c:\nova\vms", r"C:\nova\vms"),
    ("C:/Nova/VMs/", r"C:\Nova\VMs"),
    (r"C:\\Nova\\.\VMs\..\VMs", r"C:\Nova\VMs"),
    (r"d:\a\..\..\b", r"D:\b"),                  # cannot escape root
    ("c:", "C:\\"),
    (r"\\server\share\nova", r"\\server\share\nova"),
    ("relative/path", r"relative\path"),
    ('"C:\\Nova VMs\\vm1"', r"C:\Nova VMs\vm1"),
])
def test_windows_path_normalization(raw, expected):
    assert normalize_windows_path(raw) == expected


def test_windows_path_case_insensitive_key():
    assert windows_path_key(r"c:\NOVA\Vms") == \
        windows_path_key("C:/nova/vms/")
    adapter = VirtualBoxAdapter(runner=FakeRunner(),
                                workspace_root="c:/nova/vms/")
    assert adapter.workspace_root == r"C:\nova\vms"
    assert adapter.disk_path == r"C:\nova\vms\laptop-vbox\laptop-vbox.vdi"


# --- cloud approval / budget gates -------------------------------------------

def test_cloud_refuses_without_approval():
    adapter = cloud()
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p")
    assert exc.value.code == "APPROVAL_REQUIRED"
    assert adapter.state is LifecycleState.ABSENT
    assert adapter.provider.instances == {}      # no provider call made


def test_cloud_refuses_expired_mismatched_and_over_ceiling():
    adapter = cloud()
    expired = approval("provision", SPEC, hours=-1)
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p1", expired)
    assert exc.value.code == "APPROVAL_REQUIRED"
    wrong_action = approval("start", SPEC)
    with pytest.raises(ComputeError):
        adapter.provision(SPEC, "p2", wrong_action)
    wrong_spec = approval("provision", {**SPEC, "vcpu": 8})
    with pytest.raises(ComputeError):
        adapter.provision(SPEC, "p3", wrong_spec)
    tiny_ceiling = approval("provision", SPEC, max_cost_high=0.001)
    with pytest.raises(ComputeError):
        adapter.provision(SPEC, "p4", tiny_ceiling)
    assert adapter.provider.instances == {}


def test_cloud_success_with_approval_and_budget_charge():
    budgets = BudgetEnvelopes(50, 100, 500)
    adapter = cloud(budgets)
    adapter.provision(SPEC, "p", approval("provision", SPEC))
    assert budgets.envelopes["per_job"].spent > 0
    with pytest.raises(ComputeError):           # start is billable too
        adapter.start("s1")
    adapter.start("s2", approval("start", SPEC))
    assert adapter.state is LifecycleState.RUNNING
    with pytest.raises(ComputeError) as exc:     # pause genuinely absent
        adapter.pause("pause")
    assert exc.value.code == "CAPABILITY_ABSENT"
    with pytest.raises(ComputeError):           # snapshot: billable (F9)
        adapter.snapshot("pre-job", "snap-ungated")
    snap = adapter.snapshot("pre-job", "snap", approval("snapshot", SPEC))
    adapter.restore(snap.snapshot_id, "r1")      # same size: no approval
    bigger = {**SPEC, "disk_gb": 80}
    with pytest.raises(ComputeError):           # restore-larger: billable
        adapter.restore(snap.snapshot_id, "r2", target_disk_gb=80)
    adapter.restore(snap.snapshot_id, "r3",
                    approval("restore", bigger), target_disk_gb=80)
    with pytest.raises(ComputeError):           # resize: billable
        adapter.resize({**SPEC, "vcpu": 4}, "rz1")
    adapter.resize({**SPEC, "vcpu": 4, "disk_gb": 80}, "rz2",
                   approval("resize", {**SPEC, "vcpu": 4, "disk_gb": 80}))
    with pytest.raises(ComputeError):           # migration: billable
        adapter.authorize_migration(None)
    current = {**SPEC, "vcpu": 4, "disk_gb": 80}
    estimate = adapter.authorize_migration(
        approval("migration", current), spec=current)
    assert estimate.price_source == "fake-unverified"
    adapter.stop("stop")
    with pytest.raises(ComputeError):           # retained volume bills
        adapter.destroy(keep_volume=True, key="d-ungated")
    adapter.destroy(keep_volume=True, key="d",
                    approval=approval("destroy", current))
    assert adapter.provider.orphaned_resources()["volumes"]


def test_cloud_budget_envelope_blocks_provision():
    adapter = cloud(BudgetEnvelopes(0.01, 0.02, 0.03))
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p", approval("provision", SPEC))
    assert exc.value.code == "BUDGET_EXCEEDED"
    assert adapter.provider.instances == {}


def test_cloud_estimate_is_honest_range():
    estimate = cloud().estimate_cost(SPEC, (2.0, 5.0))
    assert 0 < estimate.low < estimate.high
    assert estimate.price_source == "fake-unverified"
    assert any("stopped" in a for a in estimate.assumptions)


def test_validate_approval_direct():
    record = approval("provision", SPEC)
    assert validate_approval(record, "provision", SPEC,
                             CostEstimate(0.1, 0.5), now=NOW,
                             signing_key=APPROVAL_KEY,
                             workspace_id="cloud-burst") is record
    with pytest.raises(ComputeError):
        validate_approval(None, "provision", SPEC, now=NOW,
                          signing_key=APPROVAL_KEY,
                          workspace_id="cloud-burst")
    with pytest.raises(ComputeError):           # spec-bound, no spec
        validate_approval(record, "provision", None, now=NOW,
                          signing_key=APPROVAL_KEY,
                          workspace_id="cloud-burst")


# --- budgets -----------------------------------------------------------------

def test_budget_caps_alerts_and_atomic_refusal():
    budgets = BudgetEnvelopes(10, 20, 100)
    fired = budgets.charge(5, job_id="j1")       # 50% of per_job
    assert [(e.envelope, e.threshold_pct) for e in fired] == [
        ("per_job", 50)]
    fired = budgets.charge(3)                    # 80% per_job, 40% daily
    assert ("per_job", 80) in [(e.envelope, e.threshold_pct) for e in fired]
    with pytest.raises(ComputeError) as exc:
        budgets.charge(3)                        # would exceed per_job
    assert exc.value.code == "BUDGET_EXCEEDED"
    assert budgets.envelopes["daily"].spent == 8   # nothing charged
    fired = budgets.charge(2)                    # 100% per_job, 50% daily
    pcts = {(e.envelope, e.threshold_pct) for e in fired}
    assert ("per_job", 100) in pcts and ("daily", 50) in pcts
    assert budgets.remaining() == 0
    assert "cannot guarantee" in HONEST_LIMIT_NOTE
    budgets.reset("per_job")
    assert budgets.envelopes["per_job"].spent == 0
    with pytest.raises(ValueError):
        BudgetEnvelopes(30, 20, 100)             # ordering enforced


def test_idle_and_max_runtime_decisions():
    start = NOW
    idle = evaluate_runtime_policy(
        started_at=start, last_activity_at=start,
        now=start + timedelta(seconds=1000),
        idle_shutdown_seconds=900, max_runtime_seconds=28800)
    assert idle.action == "idle_shutdown" and idle.should_stop
    capped = evaluate_runtime_policy(
        started_at=start, last_activity_at=start + timedelta(hours=9),
        now=start + timedelta(hours=9),
        idle_shutdown_seconds=900, max_runtime_seconds=28800)
    assert capped.action == "max_runtime_stop"   # ceiling wins
    active = evaluate_runtime_policy(
        started_at=start, last_activity_at=start + timedelta(seconds=500),
        now=start + timedelta(seconds=600),
        idle_shutdown_seconds=900, max_runtime_seconds=28800)
    assert active.action == "continue"
    decision = cloud().runtime_decision(start, start,
                                        now=start + timedelta(hours=9))
    assert decision.action == "max_runtime_stop"


# --- placement policy ----------------------------------------------------------

def local_candidate(**kw):
    base = dict(name="home-qemu", kind=BackendKind.QEMU_KVM,
                tier=IsolationTier.VM, billable=False,
                estimate=CostEstimate(0.0, 0.0,
                                      price_source="local-no-charge"),
                performance_score=5.0, estimates_calibrated=True)
    base.update(kw)
    return Candidate(**base)


def cloud_candidate(**kw):
    base = dict(name="cloud-burst", kind=BackendKind.CLOUD,
                tier=IsolationTier.CLOUD_VM, billable=True,
                estimate=CostEstimate(0.4, 1.1,
                                      price_source="fake-unverified"),
                performance_score=9.0, estimates_calibrated=True)
    base.update(kw)
    return Candidate(**base)


def proot_candidate(**kw):
    base = dict(name="phone-proot", kind=BackendKind.TERMUX,
                tier=IsolationTier.PROOT, billable=False,
                estimate=CostEstimate(0.0, 0.0), performance_score=1.0,
                estimates_calibrated=True)
    base.update(kw)
    return Candidate(**base)


def test_policy_matrix():
    req = JobRequirements(job_id="j", budget_remaining=10.0)
    both = [local_candidate(), cloud_candidate()]
    cases = {
        PlacementPolicy.LOCAL_ONLY: "home-qemu",
        PlacementPolicy.CLOUD_ONLY: "cloud-burst",
        PlacementPolicy.LOCAL_PREFERRED: "home-qemu",
        PlacementPolicy.CLOUD_PREFERRED: "cloud-burst",
        PlacementPolicy.LOWEST_ESTIMATED_COST: "home-qemu",
        PlacementPolicy.PERFORMANCE_PREFERRED: "cloud-burst",
    }
    for policy, expected in cases.items():
        chosen, record = select_backend(policy, both, req, now=NOW)
        assert chosen.name == expected, policy
        assert record.chosen == expected and record.verify_hash()
    chosen, record = select_backend(
        PlacementPolicy.MANUAL_SELECTION, both,
        JobRequirements(manual_choice="cloud-burst"), approver="kai",
        now=NOW)
    assert chosen.name == "cloud-burst"
    chosen, record = select_backend(PlacementPolicy.MANUAL_SELECTION,
                                    both, req, now=NOW)
    assert chosen is None and "awaiting" in record.reason


def test_policy_hard_constraints():
    # Privacy eliminates cloud even under CLOUD_PREFERRED.
    chosen, record = select_backend(
        PlacementPolicy.CLOUD_PREFERRED,
        [local_candidate(), cloud_candidate()],
        JobRequirements(privacy_class="secrets_adjacent"), now=NOW)
    assert chosen.name == "home-qemu"
    assert any("privacy" in r for _, r in record.eliminated)
    # Tier floor eliminates proot; no silent downgrade.
    chosen, record = select_backend(
        PlacementPolicy.LOCAL_PREFERRED,
        [proot_candidate(), local_candidate()],
        JobRequirements(min_tier=IsolationTier.VM), now=NOW)
    assert chosen.name == "home-qemu"
    assert any("tier floor" in r for n, r in record.eliminated
               if n == "phone-proot")
    # Budget: estimate high must fit.
    chosen, record = select_backend(
        PlacementPolicy.CLOUD_ONLY, [cloud_candidate()],
        JobRequirements(budget_remaining=0.5), now=NOW)
    assert chosen is None
    assert any("budget" in r for _, r in record.eliminated)
    # Manual choice cannot override hard constraints.
    chosen, _ = select_backend(
        PlacementPolicy.MANUAL_SELECTION, [cloud_candidate()],
        JobRequirements(local_only=True, manual_choice="cloud-burst"),
        approver="kai", now=NOW)
    assert chosen is None


def test_policy_first_cloud_use_forces_manual():
    req = JobRequirements(first_cloud_use=True, budget_remaining=10.0)
    chosen, record = select_backend(PlacementPolicy.CLOUD_PREFERRED,
                                    [local_candidate(), cloud_candidate()],
                                    req, now=NOW)
    assert chosen is None
    assert "first cloud use" in record.reason
    # Explicit human approver records the approval and proceeds.
    chosen, record = select_backend(PlacementPolicy.CLOUD_PREFERRED,
                                    [local_candidate(), cloud_candidate()],
                                    req, approver="kai", now=NOW)
    assert chosen.name == "cloud-burst" and record.approver == "kai"
    # Local choice is unaffected by first-cloud-use.
    chosen, _ = select_backend(PlacementPolicy.LOCAL_PREFERRED,
                               [local_candidate(), cloud_candidate()],
                               req, now=NOW)
    assert chosen.name == "home-qemu"


def test_policy_lowest_cost_uncalibrated_falls_back():
    uncalibrated_cloud = cloud_candidate(estimates_calibrated=False,
                                         estimate=CostEstimate(0.0, 0.01))
    chosen, record = select_backend(
        PlacementPolicy.LOWEST_ESTIMATED_COST,
        [local_candidate(), uncalibrated_cloud],
        JobRequirements(budget_remaining=10.0), now=NOW)
    assert chosen.name == "home-qemu"
    assert "uncalibrated" in record.reason
    assert record.inputs_dict["effective_policy"] == "LOCAL_PREFERRED"


def test_decision_record_immutable_and_hashed():
    _, record = select_backend(PlacementPolicy.LOCAL_PREFERRED,
                               [local_candidate()], JobRequirements(),
                               now=NOW)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.chosen = "cloud-burst"
    assert record.verify_hash()
    tampered = dataclasses.replace(record, reason="rewritten history")
    assert not tampered.verify_hash() or \
        tampered.record_hash != record.record_hash


# --- migration -----------------------------------------------------------------

def test_migration_happy_path():
    calls = []
    plan = MigrationPlan("j1", "home-qemu", "cloud-burst",
                         callbacks={step: (lambda p, s=step:
                                           calls.append(s))
                                    for step in ("quiesce", "checkpoint",
                                                 "sync", "verify",
                                                 "resume", "complete")})
    assert plan.source_authoritative
    assert plan.run_all() is MigrationState.COMPLETED
    assert calls == ["quiesce", "checkpoint", "sync", "verify",
                     "resume", "complete"]
    assert plan.authoritative_backend == "cloud-burst"
    assert plan.audit


def test_migration_illegal_step_and_abort_before_resume():
    plan = MigrationPlan("j1", "home-qemu", "cloud-burst")
    with pytest.raises(ComputeError):
        plan.sync()                              # out of order
    plan.quiesce()
    plan.checkpoint()
    assert plan.abort("kai cancelled") is MigrationState.ABORTED
    assert plan.source_authoritative
    assert plan.authoritative_backend == "home-qemu"
    with pytest.raises(ComputeError):
        plan.resume()


def test_migration_verify_failure_aborts_source_authoritative():
    plan = MigrationPlan("j1", "home-qemu", "cloud-burst",
                         callbacks={"verify": lambda p: False})
    plan.quiesce(); plan.checkpoint(); plan.sync()
    with pytest.raises(ComputeError):
        plan.verify()
    assert plan.state is MigrationState.ABORTED
    assert plan.authoritative_backend == "home-qemu"


def test_migration_rollback_after_resume():
    plan = MigrationPlan("j1", "home-qemu", "cloud-burst")
    plan.quiesce(); plan.checkpoint(); plan.sync(); plan.verify()
    plan.resume()
    with pytest.raises(ComputeError):
        plan.abort("too late")
    assert plan.rollback("smoke check failed") is \
        MigrationState.ROLLED_BACK
    assert plan.needs_review
    assert plan.authoritative_backend == "home-qemu"


def test_migration_failure_after_resume_needs_review():
    def boom(plan):
        raise RuntimeError("target died")
    plan = MigrationPlan("j1", "home-qemu", "cloud-burst",
                         callbacks={"complete": boom})
    plan.quiesce(); plan.checkpoint(); plan.sync(); plan.verify()
    plan.resume()
    with pytest.raises(ComputeError):
        plan.complete()
    assert plan.state is MigrationState.NEEDS_REVIEW
    assert plan.rollback() is MigrationState.ROLLED_BACK


# --- termux tiers ----------------------------------------------------------------

def test_termux_m1_control_plane_only():
    adapter = TermuxAdapter(mode="M1")
    caps = adapter.describe_capabilities()
    assert caps.isolation_tier is IsolationTier.VM   # remote VM's tier
    assert "no-local-compute" in caps.features
    assert caps.limits["mode"] == "M1"
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p")
    assert exc.value.code == "CAPABILITY_ABSENT"


def test_termux_m2_restrictions_disclosed():
    adapter = TermuxAdapter(mode="M2")
    caps = adapter.describe_capabilities()
    assert caps.isolation_tier is IsolationTier.PROOT
    assert caps.billable is False
    assert "proot-not-a-security-boundary" in caps.features
    for sensitive in ("shell.exec", "git.push", "secrets.read"):
        assert sensitive not in caps.methods
        assert sensitive in caps.limits["sensitive_methods_absent"]
    assert set(caps.limits["restricted_methods"]) <= set(caps.methods)


def test_termux_m3_delegates_to_cloud_and_gates():
    adapter = TermuxAdapter(mode="M3",
                            budgets=BudgetEnvelopes(50, 100, 500),
                            approval_signing_key=APPROVAL_KEY)
    caps = adapter.describe_capabilities()
    assert caps.backend_kind is BackendKind.CLOUD
    assert caps.isolation_tier is IsolationTier.CLOUD_VM
    assert caps.billable is True and caps.host_os == "android"
    with pytest.raises(ComputeError) as exc:
        adapter.provision(SPEC, "p")
    assert exc.value.code == "APPROVAL_REQUIRED"
    future = mint_approval_record(
        APPROVAL_KEY, "provision", validate_spec(SPEC), "phone",
        max_cost_high=100.0, ttl_seconds=86400)
    adapter.provision(SPEC, "p2", future)
    assert adapter.state is LifecycleState.STOPPED


def test_local_agent_honest_tier_and_snapshot(tmp_path):
    workspace = tmp_path / "ws"
    adapter = LocalAgentAdapter(workspace_dir=workspace)
    caps = adapter.describe_capabilities()
    assert caps.isolation_tier is IsolationTier.NONE
    assert "local-agent-dev" in caps.features
    adapter.provision(SPEC, "p")
    (workspace / "file.txt").write_text("v1")
    adapter.start("s")
    adapter.snapshot("snap1", "snap")
    (workspace / "file.txt").write_text("v2")
    adapter.restore("snap1", "r")
    assert (workspace / "file.txt").read_text() == "v1"
    adapter.stop("stop")
    adapter.destroy(keep_volume=False, key="d")
    assert not workspace.exists()


# --- config ----------------------------------------------------------------------

def test_example_config_valid_and_roundtrips():
    cfg = ComputeConfig.from_dict(example_config_dict())
    assert cfg.policy.policy is PlacementPolicy.LOCAL_PREFERRED
    assert cfg.cloud.approval_required is True
    assert cfg.mobile.tier == "M1"
    again = ComputeConfig.from_dict(cfg.to_dict())
    assert again == cfg


def test_config_secret_rejection_and_env_refs():
    bad = example_config_dict()
    bad["cloud"] = {**bad["cloud"], "credential_ref": "cloud-api",
                    "api_key": "sk-live-not-a-real-key"}
    with pytest.raises(ConfigError) as exc:
        ComputeConfig.from_dict(bad)
    assert "inline secret" in str(exc.value)
    assert "sk-live" not in str(exc.value)       # value never echoed
    nested = example_config_dict()
    nested["backends"][0]["resources"]["token"] = "abc123"
    with pytest.raises(ConfigError):
        ComputeConfig.from_dict(nested)
    ok = example_config_dict()
    ok["cloud"] = {**ok["cloud"], "credential_ref": "env:CLOUD_API_KEY"}
    ComputeConfig.from_dict(ok)                  # env ref is allowed


def test_config_unknown_keys_and_ranges():
    bad = example_config_dict()
    bad["budgets"] = {**bad["budgets"], "per_day_cap": 1}   # typo'd key
    with pytest.raises(ConfigError) as exc:
        ComputeConfig.from_dict(bad)
    assert "unknown key" in str(exc.value)
    bad = example_config_dict()
    bad["backends"][0]["resources"]["vcpu"] = 0
    with pytest.raises(ConfigError):
        ComputeConfig.from_dict(bad)
    bad = example_config_dict()
    bad["budgets"] = {**bad["budgets"], "per_job_cap": 999}
    with pytest.raises(ConfigError):             # cap ordering
        ComputeConfig.from_dict(bad)
    bad = example_config_dict()
    bad["schema_version"] = 99
    with pytest.raises(ConfigError):
        ComputeConfig.from_dict(bad)


def test_config_cloud_approval_cannot_be_disabled():
    bad = example_config_dict()
    bad["cloud"] = {**bad["cloud"], "approval_required": False}
    with pytest.raises(ConfigError) as exc:
        ComputeConfig.from_dict(bad)
    assert "cannot be disabled" in str(exc.value)
    bad = example_config_dict()
    bad["cloud"] = {**bad["cloud"], "provider": "some-provider"}
    with pytest.raises(ConfigError):             # max_hourly required
        ComputeConfig.from_dict(bad)
    bad = example_config_dict()
    bad["mobile"] = {"tier": "M2", "proot_sensitive_ops_enabled": True}
    with pytest.raises(ConfigError):
        ComputeConfig.from_dict(bad)
    bad = example_config_dict()
    bad["backends"] = bad["backends"] + [bad["backends"][0]]
    with pytest.raises(ConfigError):             # duplicate names
        ComputeConfig.from_dict(bad)
