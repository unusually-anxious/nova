"""Backend adapters: lifecycle, idempotency, audit (blueprint 4.5-4.9).

One adapter interface regardless of hypervisor/provider; differences
are declared via describe_capabilities(), never assumed.  Host-side
control is argv-only through a CommandRunner -- no shell strings, no
host signals to guest processes, no shared folders on any backend.
File transfer is protocol-level; the single forwarded agent port is
the only host->guest channel.

Phase 1 honesty: QEMU/VirtualBox adapters construct and issue the
real hypervisor argv through the runner (FakeRunner in tests);
long-lived process supervision (QMP/pidfiles) is a deployment
concern behind the same interface.  Cloud runs against
FakeCloudProvider only -- no billable call exists in this module.
"""
from __future__ import annotations

import abc
import os
import posixpath
import re
import shutil
import subprocess
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from .budgets import (BudgetEnvelopes, consume_approval,
                      evaluate_runtime_policy, validate_approval)
from .types import (LIFECYCLE_TRANSITIONS, ApprovalRecord, BackendKind,
                    Capabilities, ComputeError, CostEstimate, IsolationTier,
                    LifecycleState)

ALL_METHODS = ("describe_capabilities", "provision", "start", "stop",
               "pause", "resume", "snapshot", "restore", "destroy",
               "health", "metrics", "estimate_cost")
AGENT_GUEST_PORT = 8765
DEFAULT_SPEC = {"vcpu": 2, "ram_mb": 4096, "disk_gb": 40,
                "image": "nova-debian-13"}


SPEC_LIMITS = {"vcpu": (1, 64), "ram_mb": (256, 262144),
               "disk_gb": (1, 4096)}
SPEC_KEYS = frozenset({"vcpu", "ram_mb", "disk_gb", "image"})
ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


def validate_adapter_name(name: Any) -> str:
    """Adapter names flow into disk paths and hypervisor argv (F-C10).

    Path separators, leading dash/dot, ``..``, whitespace/control and
    overlong names are refused fail-closed -- a name like
    ``../../etc/x`` or ``-evil`` must never reach a path or argv.
    """
    if not isinstance(name, str) or not ADAPTER_NAME_RE.match(name) \
            or ".." in name or name.endswith((".", "-")):
        raise ComputeError(
            "INVALID_NAME",
            f"adapter name {name!r} must match "
            "[A-Za-z0-9][A-Za-z0-9._-]{0,63} with no '..'")
    return name


def _validate_spec_value(key: str, value: Any) -> int:
    lo, hi = SPEC_LIMITS[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComputeError("INVALID_SPEC", f"spec.{key} must be a number")
    if value != value or value in (float("inf"), float("-inf")):
        raise ComputeError("INVALID_SPEC", f"spec.{key} must be finite")
    if int(value) != value:
        raise ComputeError(
            "INVALID_SPEC",
            f"spec.{key} must be a whole number, got {value!r} "
            "(fractional values would be silently truncated in argv)")
    value = int(value)
    if not lo <= value <= hi:
        raise ComputeError(
            "INVALID_SPEC", f"spec.{key}={value} outside [{lo}, {hi}]")
    return value


def validate_spec(spec: dict | None) -> dict:
    """Merged, validated spec -- the exact params an approval binds.

    Unknown keys, non-finite/fractional/out-of-range numbers and
    path-shaped image names are refused (F-C10 fail-closed).
    """
    merged = dict(DEFAULT_SPEC)
    if spec:
        if not isinstance(spec, dict):
            raise ComputeError("INVALID_SPEC", "spec must be a mapping")
        unknown = sorted(set(spec) - SPEC_KEYS)
        if unknown:
            raise ComputeError(
                "INVALID_SPEC",
                f"unknown spec key(s) {unknown}; allowed "
                f"{sorted(SPEC_KEYS)}")
        merged.update(spec)
    for key in SPEC_LIMITS:
        merged[key] = _validate_spec_value(key, merged[key])
    image = merged.get("image")
    if not isinstance(image, str) or not _IMAGE_RE.match(image) \
            or ".." in image.split("/") or image.startswith(("-", "/")):
        raise ComputeError(
            "INVALID_SPEC",
            f"spec.image {image!r} must be a plain image name")
    return merged


def _merged_spec(spec: dict | None) -> dict:
    return validate_spec(spec)


def _validate_port(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 1 <= value <= 65535:
        raise ComputeError("INVALID_SPEC",
                           f"{what} must be a port in [1, 65535]")
    return value


def _validate_binary(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip() \
            or any(c in value for c in "\x00\n\r;|&$`<>") \
            or value.startswith("-"):
        raise ComputeError("INVALID_SPEC",
                           f"{what} must be a plain binary name/path")
    return value


def _validate_label(label: Any, what: str = "snapshot label") -> str:
    if not isinstance(label, str) \
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", label) \
            or ".." in label:
        raise ComputeError(
            "INVALID_LABEL",
            f"{what} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}} "
            "with no '..'")
    return label


# --------------------------------------------------------------------------
# Command runner abstraction (argv only, always)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RunResult:
    argv: tuple
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    def run(self, argv: list[str],
            timeout: float | None = None) -> RunResult:
        ...


def _validate_argv(argv: Any) -> list[str]:
    if isinstance(argv, (str, bytes)) or not argv:
        raise ComputeError("INVALID_ARGV",
                           "argv must be a non-empty list of strings; "
                           "shell strings are forbidden")
    argv = list(argv)
    if any(not isinstance(a, str) or "\x00" in a for a in argv):
        raise ComputeError("INVALID_ARGV", "argv entries must be strings")
    return argv


class FakeRunner:
    """Records argv; scriptable results/failures for tests."""

    def __init__(self, default: RunResult | None = None) -> None:
        self.calls: list[tuple] = []
        self._script: list = []
        self._default = default

    def script(self, item: Any) -> "FakeRunner":
        """Queue a RunResult, an exception, or argv->RunResult callable."""
        self._script.append(item)
        return self

    def fail_next(self, stderr: str = "scripted failure",
                  returncode: int = 1) -> "FakeRunner":
        return self.script(RunResult((), returncode, "", stderr))

    def run(self, argv: list[str],
            timeout: float | None = None) -> RunResult:
        argv = _validate_argv(argv)
        self.calls.append(tuple(argv))
        if self._script:
            item = self._script.pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(argv)
            return RunResult(tuple(argv), item.returncode,
                             item.stdout, item.stderr)
        if self._default is not None:
            return RunResult(tuple(argv), self._default.returncode,
                             self._default.stdout, self._default.stderr)
        return RunResult(tuple(argv), 0, "", "")

    def argv_containing(self, needle: str) -> list[tuple]:
        return [c for c in self.calls if any(needle in a for a in c)]


class SubprocessRunner:
    """Real runner: argv list, shell=False, bounded timeout."""

    def __init__(self, default_timeout: float = 120.0) -> None:
        self.default_timeout = default_timeout

    def run(self, argv: list[str],
            timeout: float | None = None) -> RunResult:
        argv = _validate_argv(argv)
        try:
            proc = subprocess.run(
                argv, shell=False, capture_output=True, text=True,
                timeout=timeout or self.default_timeout)
        except subprocess.TimeoutExpired as exc:
            raise ComputeError("COMMAND_TIMEOUT",
                               f"{argv[0]} timed out", retryable=True) \
                from exc
        except OSError as exc:
            raise ComputeError("COMMAND_FAILED",
                               f"cannot execute {argv[0]}: {exc}",
                               retryable=False) from exc
        return RunResult(tuple(argv), proc.returncode,
                         proc.stdout or "", proc.stderr or "")


# --------------------------------------------------------------------------
# Base adapter: state machine, idempotency, audit
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OperationResult:
    operation: str
    state: LifecycleState
    instance_id: str | None = None
    snapshot_id: str | None = None
    detail: str = ""
    idempotency_key: str = ""
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"operation": self.operation, "state": self.state.value,
                "instance_id": self.instance_id,
                "snapshot_id": self.snapshot_id, "detail": self.detail,
                "idempotency_key": self.idempotency_key,
                "data": dict(self.data)}


class BackendAdapter(abc.ABC):
    """Lifecycle-enforcing base.  Subclasses implement ``_do_*`` hooks.

    Every mutating operation requires an idempotency key; a repeat
    with the same key returns the original result without re-running
    the hook.  Reusing a key for a different operation is refused.
    Every transition is audited (``audit_log`` + callbacks).
    """

    billable_actions: frozenset = frozenset()

    def __init__(self, name: str,
                 audit_callbacks: list[Callable] | None = None) -> None:
        self.name = validate_adapter_name(name)
        self.state = LifecycleState.ABSENT
        self.instance_id: str | None = None
        self.spec: dict | None = None
        self.snapshots: dict[str, dict] = {}
        self.audit_log: list[dict] = []  # bounded window (see _audit)
        self.audit_total: int = 0
        self.audit_callbacks: list[Callable] = list(audit_callbacks or [])
        self._idem: OrderedDict = OrderedDict()  # bounded FIFO

    # -- audit / transitions ---------------------------------------------
    def _audit(self, event: str, detail: str = "",
               actor: str = "core") -> None:
        entry = {"adapter": self.name, "event": event,
                 "state": self.state.value, "actor": actor,
                 "detail": detail,
                 "ts": datetime.now(timezone.utc).isoformat()}
        self.audit_log.append(entry)
        self.audit_total += 1
        if len(self.audit_log) > 10_000:
            del self.audit_log[:-10_000]
        for callback in self.audit_callbacks:
            callback(dict(entry))

    def _transition(self, to: LifecycleState, op: str,
                    actor: str = "core", reason: str = "") -> None:
        if to not in LIFECYCLE_TRANSITIONS[self.state]:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"{op}: {self.state.value} -> {to.value} is not a legal "
                "lifecycle transition", op_state=self.state.value)
        frm = self.state
        self.state = to
        self._audit(f"transition:{frm.value}->{to.value}",
                    reason or op, actor)

    # -- idempotency -------------------------------------------------------
    def _idem_lookup(self, op: str, key: str) -> OperationResult | None:
        if not key or not isinstance(key, str) or len(key) > 256 \
                or any(ord(c) < 32 for c in key):
            raise ComputeError("IDEMPOTENCY_KEY_REQUIRED",
                               f"{op} requires a non-empty idempotency "
                               "key (<=256 chars, no controls)")
        prior = self._idem.get(key)
        if prior is None:
            return None
        if prior[0] != op:
            raise ComputeError(
                "IDEMPOTENCY_KEY_REUSE",
                f"key already used for {prior[0]!r}, not {op!r}")
        self._audit(f"idempotent_replay:{op}", f"key={key}")
        return prior[1]

    def _idem_store(self, op: str, key: str,
                    result: OperationResult) -> OperationResult:
        self._idem[key] = (op, result)
        while len(self._idem) > 4096:
            self._idem.popitem(last=False)
        return result

    def _result(self, op: str, key: str, detail: str = "",
                snapshot_id: str | None = None,
                data: dict | None = None) -> OperationResult:
        return OperationResult(op, self.state, self.instance_id,
                               snapshot_id, detail, key, data or {})

    def _precondition(self, op: str, spec: dict | None = None,
                      approval: ApprovalRecord | None = None,
                      **kwargs: Any) -> None:
        """Hook: capability/approval/budget gates before a transition."""

    def _run_checked(self, runner: CommandRunner, argv: list[str],
                     timeout: float | None = None) -> RunResult:
        result = runner.run(_validate_argv(argv), timeout=timeout)
        if result.returncode != 0:
            raise ComputeError(
                "COMMAND_FAILED",
                f"{argv[0]} exited {result.returncode}: "
                f"{result.stderr.strip()[:300]}", retryable=True)
        return result

    # -- abstract surface --------------------------------------------------
    @abc.abstractmethod
    def describe_capabilities(self) -> Capabilities:
        ...

    @abc.abstractmethod
    def estimate_cost(self, spec: dict | None,
                      duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        ...

    def _do_provision(self, spec: dict) -> dict:
        return {}

    def _do_start(self) -> dict:
        return {}

    def _do_stop(self) -> dict:
        return {}

    def _do_pause(self) -> dict:
        return {}

    def _do_resume(self) -> dict:
        return {}

    def _do_snapshot(self, label: str) -> str:
        return label

    def _do_restore(self, snapshot_id: str) -> dict:
        return {}

    def _do_destroy(self, keep_volume: bool) -> dict:
        return {}

    def _do_resize(self, spec: dict) -> dict:
        return {}

    def health(self) -> dict:
        return {"adapter": self.name, "state": self.state.value,
                "instance_id": self.instance_id,
                "healthy": self.state is LifecycleState.RUNNING,
                "detail": "state-derived; agent heartbeat is protocol-level"}

    def metrics(self, window: str | None = None) -> dict:
        return {"adapter": self.name, "state": self.state.value,
                "window": window, "spec": dict(self.spec or {}),
                "snapshots": sorted(self.snapshots)}

    def _local_estimate(self, duration_range: tuple) -> CostEstimate:
        return CostEstimate(
            0.0, 0.0, assumptions=(
                "local backend: no provider charge",
                "power/wear marginal cost not metered",
                f"duration {duration_range[0]}-{duration_range[1]}h"),
            price_source="local-no-charge",
            estimated_at=datetime.now(timezone.utc).isoformat())

    # -- lifecycle operations ----------------------------------------------
    def provision(self, spec: dict | None, key: str,
                  approval: ApprovalRecord | None = None,
                  actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("provision", key)
        if replay is not None:
            return replay
        spec = _merged_spec(spec)
        if self.state is not LifecycleState.ABSENT:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"provision from {self.state.value}; already provisioned "
                "(repeat with the original key for the same instance)",
                op_state=self.state.value)
        self._precondition("provision", spec, approval)
        self._transition(LifecycleState.PROVISIONING, "provision", actor)
        try:
            data = self._do_provision(spec) or {}
        except Exception:
            self._transition(LifecycleState.FAILED, "provision", actor,
                             "provision failed; diagnostics/volume kept")
            raise
        self.spec = spec
        self.instance_id = data.get("instance_id") or f"{self.name}-1"
        self._transition(LifecycleState.STOPPED, "provision", actor)
        return self._idem_store(
            "provision", key,
            self._result("provision", key, "provisioned", data=data))

    def start(self, key: str, approval: ApprovalRecord | None = None,
              actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("start", key)
        if replay is not None:
            return replay
        if self.state is LifecycleState.RUNNING:
            # No-op: no new billable operation, so no gate/charge.
            return self._idem_store("start", key, self._result(
                "start", key, "already running; no-op"))
        if self.state is not LifecycleState.STOPPED:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"start from {self.state.value} is not a legal "
                "lifecycle transition", op_state=self.state.value)
        self._precondition("start", self.spec, approval)
        self._transition(LifecycleState.STARTING, "start", actor)
        try:
            data = self._do_start() or {}
        except Exception:
            self._transition(LifecycleState.FAILED, "start", actor)
            raise
        self._transition(LifecycleState.RUNNING, "start", actor)
        return self._idem_store("start", key,
                                self._result("start", key, "started",
                                             data=data))

    def stop(self, key: str, actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("stop", key)
        if replay is not None:
            return replay
        if self.state is LifecycleState.STOPPED:
            return self._idem_store("stop", key, self._result(
                "stop", key, "already stopped; no-op (storage may "
                "still bill on cloud)"))
        self._precondition("stop", self.spec)
        self._transition(LifecycleState.STOPPING, "stop", actor)
        try:
            data = self._do_stop() or {}
        except Exception:
            self._transition(LifecycleState.FAILED, "stop", actor)
            raise
        self._transition(LifecycleState.STOPPED, "stop", actor)
        return self._idem_store("stop", key,
                                self._result("stop", key, "stopped",
                                             data=data))

    def pause(self, key: str, actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("pause", key)
        if replay is not None:
            return replay
        if self.state is LifecycleState.PAUSED:
            return self._idem_store("pause", key, self._result(
                "pause", key, "already paused; no-op"))
        self._precondition("pause", self.spec)
        self._transition(LifecycleState.PAUSED, "pause", actor)
        try:
            data = self._do_pause() or {}
        except Exception:
            self._transition(LifecycleState.FAILED, "pause", actor)
            raise
        return self._idem_store("pause", key,
                                self._result("pause", key, "paused",
                                             data=data))

    def resume(self, key: str, actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("resume", key)
        if replay is not None:
            return replay
        if self.state is LifecycleState.RUNNING:
            return self._idem_store("resume", key, self._result(
                "resume", key, "already running; no-op"))
        self._precondition("resume", self.spec)
        self._transition(LifecycleState.RUNNING, "resume", actor)
        try:
            data = self._do_resume() or {}
        except Exception:
            self._transition(LifecycleState.FAILED, "resume", actor)
            raise
        return self._idem_store("resume", key,
                                self._result("resume", key, "resumed",
                                             data=data))

    def snapshot(self, label: str, key: str,
                 approval: ApprovalRecord | None = None,
                 actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("snapshot", key)
        if replay is not None:
            return replay
        label = _validate_label(label)
        if self.state is not LifecycleState.RUNNING:
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"snapshot from {self.state.value}; snapshot needs "
                "running", op_state=self.state.value)
        # Billable adapters (cloud) gate snapshot storage here;
        # local adapters ignore the approval (no provider charge).
        self._precondition("snapshot", self.spec, approval)
        self._transition(LifecycleState.SNAPSHOTTING, "snapshot", actor)
        try:
            snapshot_id = self._do_snapshot(label)
        except Exception:
            self._transition(LifecycleState.FAILED, "snapshot", actor)
            raise
        self.snapshots[snapshot_id] = {"label": label,
                                       "spec": dict(self.spec or {})}
        self._transition(LifecycleState.RUNNING, "snapshot", actor)
        return self._idem_store(
            "snapshot", key,
            self._result("snapshot", key, f"snapshot {label}",
                         snapshot_id=snapshot_id))

    def restore(self, snapshot_id: str, key: str,
                approval: ApprovalRecord | None = None,
                target_disk_gb: float | None = None,
                actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("restore", key)
        if replay is not None:
            return replay
        if self.state not in (LifecycleState.RUNNING,
                              LifecycleState.STOPPED):
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"restore from {self.state.value} is not allowed",
                op_state=self.state.value)
        if snapshot_id not in self.snapshots:
            raise ComputeError("SNAPSHOT_NOT_FOUND",
                               f"unknown snapshot {snapshot_id!r}")
        if target_disk_gb is not None:
            target_disk_gb = _validate_spec_value("disk_gb",
                                                  target_disk_gb)
        self._precondition("restore", self.spec, approval,
                           target_disk_gb=target_disk_gb)
        data = self._do_restore(snapshot_id) or {}
        self._audit("restore", f"restored {snapshot_id} "
                    "(destructive to current state)", actor)
        return self._idem_store(
            "restore", key,
            self._result("restore", key, f"restored {snapshot_id}",
                         snapshot_id=snapshot_id, data=data))

    def resize(self, spec: dict, key: str,
               approval: ApprovalRecord | None = None,
               actor: str = "core") -> OperationResult:
        replay = self._idem_lookup("resize", key)
        if replay is not None:
            return replay
        if self.state not in (LifecycleState.STOPPED,
                              LifecycleState.RUNNING):
            raise ComputeError("ILLEGAL_TRANSITION",
                               f"resize from {self.state.value}",
                               op_state=self.state.value)
        if spec is not None and not isinstance(spec, dict):
            raise ComputeError("INVALID_SPEC", "spec must be a mapping")
        new_spec = _merged_spec({**(self.spec or {}), **(spec or {})})
        self._precondition("resize", new_spec, approval)
        data = self._do_resize(new_spec) or {}
        self.spec = new_spec
        self._audit("resize", str(new_spec), actor)
        return self._idem_store("resize", key,
                                self._result("resize", key, "resized",
                                             data=data))

    def destroy(self, keep_volume: bool, key: str,
                approval: ApprovalRecord | None = None,
                actor: str = "core") -> OperationResult:
        """Destroy; ``keep_volume`` is explicit, never implicit."""
        if not isinstance(keep_volume, bool):
            raise ComputeError("INVALID_ARGUMENT",
                               "keep_volume must be an explicit bool")
        replay = self._idem_lookup("destroy", key)
        if replay is not None:
            return replay
        if self.state is LifecycleState.ABSENT:
            return self._idem_store("destroy", key, self._result(
                "destroy", key, "already absent; no-op success"))
        if self.state not in (LifecycleState.STOPPED,
                              LifecycleState.FAILED,
                              LifecycleState.QUARANTINED):
            raise ComputeError(
                "ILLEGAL_TRANSITION",
                f"destroy from {self.state.value}; stop first",
                op_state=self.state.value)
        self._precondition("destroy", self.spec, approval,
                           keep_volume=keep_volume)
        # Direct transition is legal only from stopped/failed/quarantined;
        # destroying a running backend is refused by the state machine.
        self._transition(LifecycleState.ABSENT, "destroy", actor,
                         f"keep_volume={keep_volume}")
        try:
            data = self._do_destroy(keep_volume) or {}
        except Exception:
            self.state = LifecycleState.FAILED
            self._audit("destroy_failed", "instance inventoried", actor)
            raise
        self.instance_id = None
        if not keep_volume:
            self.snapshots.clear()
        return self._idem_store(
            "destroy", key,
            self._result("destroy", key,
                         f"destroyed keep_volume={keep_volume}",
                         data=data))

    def quarantine(self, reason: str, actor: str = "core") -> None:
        self._transition(LifecycleState.QUARANTINED, "quarantine",
                         actor, reason)

    def exit_quarantine(self, actor: str) -> None:
        """Kai-only exit from quarantine (blueprint 4.5.1)."""
        if actor != "kai":
            raise ComputeError("APPROVAL_REQUIRED",
                               "quarantine exit is operator-only")
        self._transition(LifecycleState.STOPPED, "exit_quarantine", actor)


# --------------------------------------------------------------------------
# QEMU/KVM reference adapter (blueprint 4.5.3/4.5.4)
# --------------------------------------------------------------------------

def parse_kvm_probe_output(text: str) -> bool:
    """Parse capability-probe output for KVM availability."""
    lowered = (text or "").lower()
    if "kvm acceleration can be used" in lowered:
        return True
    if "kvm acceleration can not be used" in lowered or \
            "kvm acceleration cannot be used" in lowered:
        return False
    if "/dev/kvm" in lowered and ("present" in lowered
                                  or "available" in lowered
                                  or "rw" in lowered):
        return True
    return False


def probe_qemu_capabilities(kvm_available: bool,
                            cpu_count: int | None = None,
                            ram_mb: int | None = None) -> dict:
    """Capability probe with the KVM flag injected (host probing is
    the caller's job, so this stays pure and testable)."""
    return {"kvm_available": bool(kvm_available),
            "accelerator": "kvm" if kvm_available else "tcg",
            "cpu_count": cpu_count or os.cpu_count() or 1,
            "ram_mb": ram_mb,
            "isolation_tier": IsolationTier.VM.value,
            "note": ("hardware virtualisation" if kvm_available else
                     "TCG emulation: functional but slow; not a "
                     "performance backend")}


class QemuKvmAdapter(BackendAdapter):
    """Reference backend: qcow2, headless, single hostfwd agent port,
    no shared folders (no virtfs/9p/smb args are ever constructed)."""

    def __init__(self, name: str = "home-qemu",
                 runner: CommandRunner | None = None,
                 workspace_root: str = "/var/lib/nova/qemu",
                 agent_port: int = AGENT_GUEST_PORT,
                 host_agent_port: int = 2222,
                 kvm_available: bool = True,
                 host_os: str = "linux",
                 base_image: str | None = None,
                 qemu_binary: str = "qemu-system-x86_64",
                 qemu_img_binary: str = "qemu-img",
                 audit_callbacks: list[Callable] | None = None) -> None:
        super().__init__(name, audit_callbacks)
        self.runner = runner or SubprocessRunner()
        if not isinstance(workspace_root, str) or not workspace_root.strip() \
                or "\x00" in workspace_root:
            raise ComputeError("INVALID_SPEC", "workspace_root required")
        self.workspace_root = workspace_root.rstrip("/")
        self.agent_port = _validate_port(agent_port, "agent_port")
        self.host_agent_port = _validate_port(host_agent_port,
                                              "host_agent_port")
        self.kvm_available = bool(kvm_available)
        self.host_os = host_os
        if base_image is not None and (
                not isinstance(base_image, str) or not base_image.strip()
                or base_image.startswith("-") or "\x00" in base_image):
            raise ComputeError("INVALID_SPEC", "base_image invalid")
        self.base_image = base_image
        self.qemu_binary = _validate_binary(qemu_binary, "qemu_binary")
        self.qemu_img_binary = _validate_binary(qemu_img_binary,
                                                "qemu_img_binary")

    @property
    def disk_path(self) -> str:
        return posixpath.join(self.workspace_root, f"{self.name}.qcow2")

    def describe_capabilities(self) -> Capabilities:
        return Capabilities(
            backend_kind=BackendKind.QEMU_KVM,
            isolation_tier=IsolationTier.VM,
            methods=ALL_METHODS,
            features=("qcow2", "headless", "single-agent-port-forward",
                      "no-shared-folders",
                      "kvm" if self.kvm_available else "tcg-emulation"),
            limits={"agent_port": self.agent_port,
                    "host_agent_port": self.host_agent_port,
                    "kvm_available": self.kvm_available,
                    "disk_path": self.disk_path},
            snapshot_online=False, billable=False, host_os=self.host_os)

    def estimate_cost(self, spec: dict | None,
                      duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        return self._local_estimate(duration_range)

    def build_provision_argv(self, spec: dict) -> list[str]:
        argv = [self.qemu_img_binary, "create", "-f", "qcow2"]
        if self.base_image:
            argv += ["-b", self.base_image, "-F", "qcow2"]
        argv += [self.disk_path, f"{int(spec['disk_gb'])}G"]
        return argv

    def build_start_argv(self, spec: dict | None = None) -> list[str]:
        spec = _merged_spec(spec or self.spec)
        accel = "kvm" if self.kvm_available else "tcg"
        cpu = "host" if self.kvm_available else "qemu64"
        return [
            self.qemu_binary,
            "-name", self.name,
            "-machine", f"q35,accel={accel}",
            "-cpu", cpu,
            "-smp", str(int(spec["vcpu"])),          # resource cap
            "-m", str(int(spec["ram_mb"])),          # resource cap
            "-drive", f"file={self.disk_path},format=qcow2,if=virtio",
            "-netdev", (f"user,id=net0,hostfwd=tcp:127.0.0.1:"
                        f"{self.host_agent_port}-:{self.agent_port}"),
            "-device", "virtio-net-pci,netdev=net0",
            "-display", "none",                       # headless
            "-serial", "none",
            "-monitor", "none",
            "-no-reboot",
        ]

    def build_snapshot_argv(self, label: str) -> list[str]:
        return [self.qemu_img_binary, "snapshot", "-c", label,
                self.disk_path]

    def _do_provision(self, spec: dict) -> dict:
        self._run_checked(self.runner, self.build_provision_argv(spec))
        return {"disk_path": self.disk_path,
                "kvm_available": self.kvm_available}

    def _do_start(self) -> dict:
        argv = self.build_start_argv()
        self._run_checked(self.runner, argv)
        return {"argv": argv, "agent_endpoint":
                f"127.0.0.1:{self.host_agent_port}"}

    def _do_stop(self) -> dict:
        # Graceful shutdown is protocol/QMP-level in deployment; the
        # adapter never sends host signals to guest processes.
        return {"method": "qmp/system_powerdown (deployment)"}

    def _do_pause(self) -> dict:
        return {"method": "qmp/stop (deployment)"}

    def _do_resume(self) -> dict:
        return {"method": "qmp/cont (deployment)"}

    def _do_snapshot(self, label: str) -> str:
        self._run_checked(self.runner, self.build_snapshot_argv(label))
        return label

    def _do_restore(self, snapshot_id: str) -> dict:
        self._run_checked(self.runner,
                          [self.qemu_img_binary, "snapshot", "-a",
                           snapshot_id, self.disk_path])
        return {"restored": snapshot_id}

    def _do_destroy(self, keep_volume: bool) -> dict:
        if not keep_volume:
            self._run_checked(self.runner, ["rm", "-f", self.disk_path])
        return {"keep_volume": keep_volume, "disk_path": self.disk_path}


# --------------------------------------------------------------------------
# VirtualBox adapter (Windows first-class, blueprint 4.8)
# --------------------------------------------------------------------------

def normalize_windows_path(path: str) -> str:
    """Normalise a Windows host path, purely lexically.

    Forward slashes -> backslashes, duplicate separators collapsed
    (UNC ``\\\\server\\share`` prefix preserved), ``.``/``..`` resolved
    without escaping the drive/UNC root, drive letter upper-cased,
    trailing separator dropped except at a root.  Component case is
    preserved (the filesystem is case-insensitive; see
    windows_path_key for comparison).
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    text = path.strip().strip('"').replace("/", "\\")
    unc = text.startswith("\\\\")
    drive = ""
    rest = text
    match = re.match(r"^([A-Za-z]):\\?(.*)$", text, re.DOTALL)
    if match and not unc:
        drive = match.group(1).upper() + ":"
        rest = match.group(2)
    parts: list[str] = []
    for part in rest.split("\\"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts and parts[-1] != "..":
                parts.pop()
            elif not drive and not unc:
                parts.append(part)
            continue
        parts.append(part)
    if unc:
        return "\\\\" + "\\".join(parts) if parts else "\\\\"
    if drive:
        return drive + "\\" + "\\".join(parts) if parts else drive + "\\"
    return "\\".join(parts) if parts else "."


def windows_path_key(path: str) -> str:
    """Case-insensitive comparison key for a Windows host path."""
    return normalize_windows_path(path).casefold()


def _win_join(*parts: str) -> str:
    return normalize_windows_path("\\".join(p.strip("\\/")
                                            for p in parts if p))


class VirtualBoxAdapter(BackendAdapter):
    """VBoxManage headless control; NAT with a single agent
    port-forward; shared folders and clipboard/drag-drop disabled in
    the VM definition and never added.  No Linux-specific host
    assumptions: host paths are normalised as Windows paths and all
    control goes through VBoxManage argv."""

    def __init__(self, name: str = "laptop-vbox",
                 runner: CommandRunner | None = None,
                 workspace_root: str = r"C:\Nova\VMs",
                 agent_port: int = AGENT_GUEST_PORT,
                 host_agent_port: int = 2223,
                 host_os: str = "windows",
                 vboxmanage_binary: str = "VBoxManage",
                 audit_callbacks: list[Callable] | None = None) -> None:
        super().__init__(name, audit_callbacks)
        self.runner = runner or SubprocessRunner()
        self.workspace_root = normalize_windows_path(workspace_root)
        self.agent_port = _validate_port(agent_port, "agent_port")
        self.host_agent_port = _validate_port(host_agent_port,
                                              "host_agent_port")
        self.host_os = host_os
        self.vboxmanage = _validate_binary(vboxmanage_binary,
                                           "vboxmanage_binary")

    @property
    def disk_path(self) -> str:
        return _win_join(self.workspace_root, self.name,
                         f"{self.name}.vdi")

    def describe_capabilities(self) -> Capabilities:
        return Capabilities(
            backend_kind=BackendKind.VIRTUALBOX,
            isolation_tier=IsolationTier.VM,
            methods=ALL_METHODS,
            features=("headless", "nat-single-agent-port-forward",
                      "shared-folders-disabled", "clipboard-disabled",
                      "draganddrop-disabled"),
            limits={"agent_port": self.agent_port,
                    "host_agent_port": self.host_agent_port,
                    "disk_path": self.disk_path,
                    "metrics": "weaker than qemu (declared)"},
            snapshot_online=True, billable=False, host_os=self.host_os)

    def estimate_cost(self, spec: dict | None,
                      duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        return self._local_estimate(duration_range)

    def build_provision_argvs(self, spec: dict) -> list[list[str]]:
        vb, name = self.vboxmanage, self.name
        return [
            [vb, "createvm", "--name", name, "--ostype", "Debian_64",
             "--basefolder", self.workspace_root, "--register"],
            [vb, "modifyvm", name,
             "--cpus", str(int(spec["vcpu"])),          # resource cap
             "--memory", str(int(spec["ram_mb"])),      # resource cap
             "--vram", "16",
             "--nic1", "nat",
             "--natpf1", (f"agent,tcp,127.0.0.1,{self.host_agent_port},"
                          f",{self.agent_port}"),      # single channel
             "--clipboard-mode", "disabled",
             "--draganddrop", "disabled",
             "--vrde", "off",
             "--audio-driver", "none"],
            [vb, "createhd", "--filename", self.disk_path,
             "--size", str(int(spec["disk_gb"]) * 1024),
             "--format", "VDI"],
            [vb, "storagectl", name, "--name", "SATA", "--add", "sata",
             "--controller", "IntelAhci"],
            [vb, "storageattach", name, "--storagectl", "SATA",
             "--port", "0", "--device", "0", "--type", "hdd",
             "--medium", self.disk_path],
        ]

    def _do_provision(self, spec: dict) -> dict:
        for argv in self.build_provision_argvs(spec):
            self._run_checked(self.runner, argv)
        return {"disk_path": self.disk_path}

    def _do_start(self) -> dict:
        self._run_checked(self.runner,
                          [self.vboxmanage, "startvm", self.name,
                           "--type", "headless"])
        return {"agent_endpoint": f"127.0.0.1:{self.host_agent_port}"}

    def _do_stop(self) -> dict:
        self._run_checked(self.runner,
                          [self.vboxmanage, "controlvm", self.name,
                           "acpipowerbutton"])
        return {"method": "acpipowerbutton"}

    def _do_pause(self) -> dict:
        self._run_checked(self.runner,
                          [self.vboxmanage, "controlvm", self.name,
                           "pause"])
        return {}

    def _do_resume(self) -> dict:
        self._run_checked(self.runner,
                          [self.vboxmanage, "controlvm", self.name,
                           "resume"])
        return {}

    def _do_snapshot(self, label: str) -> str:
        self._run_checked(self.runner,
                          [self.vboxmanage, "snapshot", self.name,
                           "take", label, "--live"])
        return label

    def _do_restore(self, snapshot_id: str) -> dict:
        self._run_checked(self.runner,
                          [self.vboxmanage, "snapshot", self.name,
                           "restore", snapshot_id])
        return {"restored": snapshot_id}

    def _do_destroy(self, keep_volume: bool) -> dict:
        argv = [self.vboxmanage, "unregistervm", self.name]
        if not keep_volume:
            argv.append("--delete")     # deletes disks; explicit only
        self._run_checked(self.runner, argv)
        return {"keep_volume": keep_volume}


# --------------------------------------------------------------------------
# Generic cloud adapter + fake provider (blueprint 4.7, 4.9)
# --------------------------------------------------------------------------

class FakeCloudProvider:
    """In-memory provider with contract behaviour for Phase 1 tests.

    Deterministic ids/prices; failure injection via fail_next().
    Prices are invented for tests and labelled fake-unverified in
    every estimate -- no real provider pricing is asserted.
    """

    def __init__(self, region: str = "fake-1") -> None:
        if not isinstance(region, str) \
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}",
                                    region):
            raise ComputeError("INVALID_SPEC", f"region {region!r} invalid")
        self.region = region
        self.instances: dict[str, dict] = {}
        self.volumes: dict[str, dict] = {}
        self.snapshots: dict[str, dict] = {}
        self._counter = 0
        self._failures: dict[str, int] = {}

    def fail_next(self, op: str) -> None:
        self._failures[op] = self._failures.get(op, 0) + 1

    def _maybe_fail(self, op: str) -> None:
        if self._failures.get(op, 0) > 0:
            self._failures[op] -= 1
            raise ComputeError("PROVIDER_ERROR",
                               f"fake provider {op} failed (injected)",
                               retryable=True)

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:04d}"

    @staticmethod
    def hourly_price(spec: dict) -> float:
        return round(0.02 * float(spec["vcpu"])
                     + 0.005 * (float(spec["ram_mb"]) / 1024.0), 4)

    def create_instance(self, spec: dict, key: str) -> dict:
        self._maybe_fail("create_instance")
        instance_id = self._next_id("inst")
        volume_id = self._next_id("vol")
        self.volumes[volume_id] = {"volume_id": volume_id,
                                   "disk_gb": spec["disk_gb"],
                                   "instance_id": instance_id}
        record = {"instance_id": instance_id, "spec": dict(spec),
                  "state": "stopped", "volume_id": volume_id,
                  "region": self.region, "idempotency_key": key}
        self.instances[instance_id] = record
        return dict(record)

    def _instance(self, instance_id: str) -> dict:
        record = self.instances.get(instance_id)
        if record is None:
            raise ComputeError("INSTANCE_NOT_FOUND", instance_id)
        return record

    def start_instance(self, instance_id: str) -> dict:
        self._maybe_fail("start_instance")
        record = self._instance(instance_id)
        record["state"] = "running"
        return dict(record)

    def stop_instance(self, instance_id: str) -> dict:
        self._maybe_fail("stop_instance")
        record = self._instance(instance_id)
        record["state"] = "stopped"     # storage still bills
        return dict(record)

    def resize_instance(self, instance_id: str, spec: dict) -> dict:
        self._maybe_fail("resize_instance")
        record = self._instance(instance_id)
        record["spec"] = dict(spec)
        self.volumes[record["volume_id"]]["disk_gb"] = spec["disk_gb"]
        return dict(record)

    def snapshot_instance(self, instance_id: str, label: str) -> dict:
        self._maybe_fail("snapshot_instance")
        record = self._instance(instance_id)
        snapshot_id = self._next_id("snap")
        snap = {"snapshot_id": snapshot_id, "label": label,
                "instance_id": instance_id,
                "disk_gb": record["spec"]["disk_gb"]}
        self.snapshots[snapshot_id] = snap
        return dict(snap)

    def restore_snapshot(self, instance_id: str, snapshot_id: str,
                         target_disk_gb: float | None = None) -> dict:
        self._maybe_fail("restore_snapshot")
        record = self._instance(instance_id)
        if snapshot_id not in self.snapshots:
            raise ComputeError("SNAPSHOT_NOT_FOUND", snapshot_id)
        if target_disk_gb is not None:
            record["spec"] = {**record["spec"],
                              "disk_gb": target_disk_gb}
            self.volumes[record["volume_id"]]["disk_gb"] = target_disk_gb
        return dict(record)

    def destroy_instance(self, instance_id: str,
                         keep_volume: bool) -> dict:
        self._maybe_fail("destroy_instance")
        record = self._instance(instance_id)
        del self.instances[instance_id]
        if not keep_volume:
            self.volumes.pop(record["volume_id"], None)
        else:
            self.volumes[record["volume_id"]]["instance_id"] = None
        return {"destroyed": instance_id, "keep_volume": keep_volume}

    def orphaned_resources(self) -> dict:
        """Reaper report input: volumes/snapshots without an instance."""
        return {"volumes": [v for v in self.volumes.values()
                            if v["instance_id"] is None],
                "snapshots": list(self.snapshots.values())}


class CloudAdapter(BackendAdapter):
    """Provider-independent cloud adapter.

    Billable actions (provision, start, resize, snapshot,
    restore-to-larger, destroy-keep-volume, migration) refuse
    without a valid ApprovalRecord and budget headroom -- checked
    in _precondition, before any provider call -- and are charged
    to the budget envelopes on success (finding F9: snapshot
    storage and start were previously ungated/uncharged in the
    fake provider; the fake now enforces exactly the gate a real
    provider would).  Stop and destroy-without-volume are never
    gated: they reduce billing and must always be available.
    Pause is genuinely absent on the fake provider, so it is absent
    from capabilities and refused, not emulated silently.
    """

    billable_actions = frozenset(
        {"provision", "start", "resize", "snapshot", "restore",
         "destroy", "migration"})

    def __init__(self, name: str = "cloud-burst",
                 provider: FakeCloudProvider | None = None,
                 budgets: BudgetEnvelopes | None = None,
                 region: str = "fake-1", size: str = "fake-small",
                 idle_shutdown_seconds: int | None = 900,
                 max_runtime_seconds: int | None = 28800,
                 clock: Callable[[], datetime] | None = None,
                 audit_callbacks: list[Callable] | None = None,
                 approval_signing_key: Any = None,
                 workspace_id: str | None = None) -> None:
        super().__init__(name, audit_callbacks)
        for what, value in (("region", region), ("size", size)):
            if not isinstance(value, str) \
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}",
                                        value):
                raise ComputeError("INVALID_SPEC",
                                   f"cloud {what} {value!r} is invalid")
        for what, value in (("idle_shutdown_seconds",
                             idle_shutdown_seconds),
                            ("max_runtime_seconds", max_runtime_seconds)):
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, int)
                                      or not 0 < value <= 604800):
                raise ComputeError("INVALID_SPEC",
                                   f"{what} must be int in (0, 604800]")
        self.provider = provider or FakeCloudProvider(region=region)
        self.budgets = budgets
        self.region = region
        self.size = size
        self.idle_shutdown_seconds = idle_shutdown_seconds
        self.max_runtime_seconds = max_runtime_seconds
        # A7: billable actions require a signed exact-bound approval;
        # without a signing key to verify against, the gate fails
        # closed.  workspace_id is the approval binding target
        # (defaults to the adapter name).
        self.approval_signing_key = approval_signing_key
        self.workspace_id = workspace_id or self.name
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._pending_restore_target: float | None = None
        self._pending_charge: tuple[str, float] | None = None
        self._provision_key = ""

    def describe_capabilities(self) -> Capabilities:
        return Capabilities(
            backend_kind=BackendKind.CLOUD,
            isolation_tier=IsolationTier.CLOUD_VM,
            methods=tuple(m for m in ALL_METHODS
                          if m not in ("pause", "resume")),
            features=("provider-generic", "approval-gated-billable",
                      "budget-envelopes", "idle-shutdown",
                      "max-runtime", "storage-bills-while-stopped",
                      "pause-unsupported"),
            limits={"region": self.region, "size": self.size,
                    "idle_shutdown_seconds": self.idle_shutdown_seconds,
                    "max_runtime_seconds": self.max_runtime_seconds,
                    "price_source": "fake-unverified"},
            snapshot_online=True, billable=True, host_os="cloud")

    def estimate_cost(self, spec: dict | None,
                      duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        spec = _merged_spec(spec or self.spec)
        low_h, high_h = duration_range
        if low_h < 0 or high_h < low_h:
            raise ComputeError("INVALID_ARGUMENT",
                               "duration_range must be (low, high) hours")
        hourly = self.provider.hourly_price(spec)
        storage_per_day = round(float(spec["disk_gb"]) * 0.001, 4)
        low = round(hourly * low_h + storage_per_day * (low_h / 24.0), 4)
        high = round(hourly * high_h
                     + storage_per_day * (high_h / 24.0)
                     + hourly * 0.5, 4)   # egress/rounding uncertainty
        return CostEstimate(
            low, max(high, low), assumptions=(
                f"size {self.size} in region {self.region} at fake "
                f"hourly {hourly:.4f}",
                f"duration {low_h}-{high_h}h; egress beyond allowance "
                "excluded and uncertain",
                f"storage ~{storage_per_day:.4f}/day while stopped "
                "(stopped is not free)",
                "duration, egress, snapshot growth and provider price "
                "changes are not knowable in advance"),
            price_source="fake-unverified",
            estimated_at=self._clock().isoformat())

    # -- approval + budget gate --------------------------------------------
    def _storage_estimate(self, spec: dict) -> CostEstimate:
        """Snapshot/retained-volume storage: bills per day, stopped
        or not.  Charged range is one hour (low) to one day (high)
        of storage; retention beyond that is ongoing billing the
        caller must re-authorise, not a silent free tail."""
        per_day = round(float(spec["disk_gb"]) * 0.001, 4)
        return CostEstimate(
            round(per_day / 24.0, 6), max(per_day, round(per_day / 24.0, 6)),
            assumptions=(
                f"storage ~{per_day:.4f}/day for "
                f"{float(spec['disk_gb'])}GB (fake-unverified rate)",
                "snapshot/volume storage bills while stopped and "
                "after destroy-keep-volume",
                "charged high = one day of storage; longer retention "
                "continues to bill at the provider"),
            price_source="fake-unverified",
            estimated_at=self._clock().isoformat())

    def _gate_billable(self, action: str, spec: dict,
                       approval: ApprovalRecord | None,
                       duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        """Approval + budget gate shared by every billable action.

        Fail closed: no approval, a consumed/expired/mismatched
        approval, no configured budget envelopes, or insufficient
        headroom all refuse before any provider call.  On success
        the approval is burned (single-use) and the estimate high
        is recorded as the pending charge for the _do_* hook.
        """
        if action in ("snapshot", "destroy"):
            estimate = self._storage_estimate(spec)
        else:
            estimate = self.estimate_cost(spec, duration_range)
        validate_approval(approval, action, spec=spec, estimate=estimate,
                          now=self._clock(),
                          signing_key=self.approval_signing_key,
                          workspace_id=self.workspace_id)
        if self.budgets is None:
            raise ComputeError(
                "BUDGET_EXCEEDED",
                f"billable action {action!r} refused: no budget "
                "envelopes configured (fail closed; an uncharged "
                "billable operation is not permitted)")
        self.budgets.check_can_spend(estimate.high)
        # Authorised: burn the single-use approval so the same record
        # cannot provision/start/snapshot a second time.
        consume_approval(approval, now=self._clock())
        self._pending_charge = (action, estimate.high)
        return estimate

    def _charge_pending(self, action: str, category: str = "compute") -> None:
        """Charge the gated estimate for ``action`` (post-success)."""
        pending, self._pending_charge = self._pending_charge, None
        if pending is None or pending[0] != action:
            raise ComputeError(
                "INTERNAL",
                f"billable action {action!r} reached provider hook "
                "without a gated pending charge (fail closed)")
        if self.budgets is not None:
            self.budgets.charge(pending[1], category=category)

    def _precondition(self, op: str, spec: dict | None = None,
                      approval: ApprovalRecord | None = None,
                      **kwargs: Any) -> None:
        if op in ("pause", "resume"):
            raise ComputeError(
                "CAPABILITY_ABSENT",
                "cloud provider does not support pause/resume; "
                "capability is absent, not emulated")
        if op == "provision":
            self._gate_billable("provision", _merged_spec(spec), approval)
        elif op == "start":
            self._gate_billable("start", _merged_spec(spec), approval)
        elif op == "resize":
            self._gate_billable("resize", _merged_spec(spec), approval)
        elif op == "snapshot":
            # Snapshot storage bills (incl. while stopped): gated
            # and charged like every other billable action (F9).
            self._gate_billable("snapshot", _merged_spec(spec), approval)
        elif op == "restore":
            target = kwargs.get("target_disk_gb")
            current = float((self.spec or {}).get("disk_gb", 0))
            self._pending_restore_target = target
            if target is not None and float(target) > current:
                # Restore-to-larger is billable (blueprint 4.7.4).
                self._gate_billable(
                    "restore",
                    _merged_spec({**(self.spec or {}),
                                  "disk_gb": target}), approval)
        elif op == "destroy":
            if kwargs.get("keep_volume"):
                # Retained volume storage keeps billing after the
                # instance is gone: gated + charged.  Destroying
                # the volume too stops billing and is never gated.
                self._gate_billable("destroy", _merged_spec(spec), approval)
        # stop / same-size restore / destroy-without-volume: these
        # reduce or do not increase billing; never gated.

    def authorize_migration(self, approval: ApprovalRecord | None,
                            spec: dict | None = None,
                            duration_range: tuple = (1.0, 4.0)
                            ) -> CostEstimate:
        """Migration to cloud is billable: same gate, no movement yet."""
        estimate = self._gate_billable(
            "migration", _merged_spec(spec or self.spec), approval,
            duration_range)
        # Authorisation only: no provider operation has run, so
        # nothing is charged yet; the eventual provision/start on
        # the target is gated and charged in its own right.
        self._pending_charge = None
        self._audit("migration_authorized",
                    f"estimate high {estimate.high:.2f}")
        return estimate

    def runtime_decision(self, started_at: Any, last_activity_at: Any,
                         now: Any = None):
        return evaluate_runtime_policy(
            started_at=started_at, last_activity_at=last_activity_at,
            now=now if now is not None else self._clock(),
            idle_shutdown_seconds=self.idle_shutdown_seconds,
            max_runtime_seconds=self.max_runtime_seconds)

    # -- provider hooks ------------------------------------------------------
    def _do_provision(self, spec: dict) -> dict:
        record = self.provider.create_instance(spec, self._provision_key)
        self._charge_pending("provision", "compute")
        return {"instance_id": record["instance_id"],
                "volume_id": record["volume_id"],
                "region": self.region,
                "storage_note": "volume bills while stopped"}

    def provision(self, spec: dict | None, key: str,
                  approval: ApprovalRecord | None = None,
                  actor: str = "core") -> OperationResult:
        self._provision_key = key
        return super().provision(spec, key, approval, actor)

    def _do_start(self) -> dict:
        record = self.provider.start_instance(self.instance_id)
        self._charge_pending("start", "compute")
        return {"provider_state": record["state"]}

    def _do_stop(self) -> dict:
        record = self.provider.stop_instance(self.instance_id)
        return {"provider_state": record["state"],
                "storage_note": "stopped is not free: volume/snapshot "
                                "storage continues to bill"}

    def _do_snapshot(self, label: str) -> str:
        snap = self.provider.snapshot_instance(self.instance_id, label)
        self._charge_pending("snapshot", "storage")
        return snap["snapshot_id"]

    def _do_restore(self, snapshot_id: str) -> dict:
        record = self.provider.restore_snapshot(
            self.instance_id, snapshot_id, self._pending_restore_target)
        if self._pending_charge is not None:
            self._charge_pending("restore", "storage")
        if self._pending_restore_target is not None:
            self.spec = {**(self.spec or {}),
                         "disk_gb": self._pending_restore_target}
            self._pending_restore_target = None
        return {"provider_state": record["state"]}

    def _do_resize(self, spec: dict) -> dict:
        record = self.provider.resize_instance(self.instance_id, spec)
        self._charge_pending("resize", "compute")
        return {"provider_state": record["state"]}

    def _do_destroy(self, keep_volume: bool) -> dict:
        result = self.provider.destroy_instance(self.instance_id,
                                                keep_volume)
        if keep_volume:
            self._charge_pending("destroy", "storage")
        return result

    def health(self) -> dict:
        base = super().health()
        record = self.provider.instances.get(self.instance_id or "")
        base["provider_state"] = record["state"] if record else None
        base["orphans"] = self.provider.orphaned_resources()
        return base


# --------------------------------------------------------------------------
# Termux/Android tiers (blueprint 4.8)
# --------------------------------------------------------------------------

TERMUX_M2_METHODS = ("explore", "read", "small_edit", "light_test")
TERMUX_SENSITIVE_METHODS = ("shell.exec", "git.push", "secrets.read",
                            "install.unrestricted", "network.egress")


class TermuxAdapter(BackendAdapter):
    """M1 control-plane only / M2 proot limited / M3 phone+cloud.

    Tier disclosure is in every capabilities response; M2 honestly
    declares proot is not a security boundary and omits sensitive
    methods.  No silent tier downgrade: M1 refuses compute outright.
    """

    def __init__(self, name: str = "phone", mode: str = "M1",
                 budgets: BudgetEnvelopes | None = None,
                 audit_callbacks: list[Callable] | None = None,
                 approval_signing_key: Any = None) -> None:
        super().__init__(name, audit_callbacks)
        if mode not in ("M1", "M2", "M3"):
            raise ValueError(f"termux mode must be M1/M2/M3, got {mode!r}")
        self.mode = mode
        self.budgets = budgets
        self.approval_signing_key = approval_signing_key
        # Approval binds to the Termux adapter's workspace identity,
        # not the delegate's internal name.
        self._cloud = CloudAdapter(
            name=f"{name}-cloud"[:64], budgets=budgets,
            approval_signing_key=approval_signing_key,
            workspace_id=self.name)

    def describe_capabilities(self) -> Capabilities:
        if self.mode == "M1":
            return Capabilities(
                backend_kind=BackendKind.TERMUX,
                # Isolation is the remote VM's; the phone computes
                # nothing itself.
                isolation_tier=IsolationTier.VM,
                methods=("describe_capabilities", "health"),
                features=("termux-m1-control-plane-only",
                          "remote-backend", "no-local-compute",
                          "tier-disclosure"),
                limits={"mode": "M1", "local_compute": False},
                snapshot_online=False, billable=False, host_os="android")
        if self.mode == "M2":
            return Capabilities(
                backend_kind=BackendKind.TERMUX,
                isolation_tier=IsolationTier.PROOT,
                methods=ALL_METHODS + TERMUX_M2_METHODS,
                features=("termux-m2-proot-limited",
                          "proot-not-a-security-boundary",
                          "tier-disclosure", "reduced-tool-classes"),
                limits={"mode": "M2",
                        "restricted_methods": list(TERMUX_M2_METHODS),
                        "sensitive_methods_absent":
                            list(TERMUX_SENSITIVE_METHODS)},
                snapshot_online=False, billable=False, host_os="android")
        # M3 delegates compute description to the cloud kind.
        cloud_caps = self._cloud.describe_capabilities()
        return Capabilities(
            backend_kind=BackendKind.CLOUD,
            isolation_tier=IsolationTier.CLOUD_VM,
            methods=cloud_caps.methods,
            features=("termux-m3-phone-cloud-hybrid", "tier-disclosure")
            + cloud_caps.features,
            limits={"mode": "M3", "delegated_kind":
                    BackendKind.CLOUD.value, **cloud_caps.limits},
            snapshot_online=cloud_caps.snapshot_online,
            billable=True, host_os="android")

    def estimate_cost(self, spec: dict | None,
                      duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        if self.mode == "M3":
            return self._cloud.estimate_cost(spec, duration_range)
        return self._local_estimate(duration_range)

    def _precondition(self, op: str, spec: dict | None = None,
                      approval: ApprovalRecord | None = None,
                      **kwargs: Any) -> None:
        if self.mode == "M1":
            raise ComputeError(
                "CAPABILITY_ABSENT",
                "Termux M1 is control-plane only: no local compute; "
                "provision/start a remote (home/cloud) backend instead")
        if self.mode == "M3" and op in ("pause", "resume"):
            raise ComputeError("CAPABILITY_ABSENT",
                               "cloud delegate does not support pause")
        if self.mode == "M3":
            # Every billable cloud action is gated through the
            # delegate, snapshot/destroy-keep-volume included (F9);
            # no M3 path reaches a billable op ungated.
            if op in ("provision", "start", "resize", "snapshot"):
                self._cloud._gate_billable(op, _merged_spec(spec), approval)
            elif op == "restore":
                target = kwargs.get("target_disk_gb")
                current = float((self.spec or {}).get("disk_gb", 0))
                if target is not None and float(target) > current:
                    self._cloud._gate_billable(
                        "restore",
                        _merged_spec({**(self.spec or {}),
                                      "disk_gb": target}), approval)
            elif op == "destroy" and kwargs.get("keep_volume"):
                self._cloud._gate_billable(
                    "destroy", _merged_spec(spec), approval)

    def _charge_m3(self, action: str, category: str = "compute") -> None:
        if self.mode == "M3":
            self._cloud._charge_pending(action, category)

    def _do_provision(self, spec: dict) -> dict:
        self._charge_m3("provision")
        return {"mode": self.mode,
                "detail": ("proot rootfs (in-memory Phase 1 model)"
                           if self.mode == "M2" else
                           "cloud delegate (fake provider)")}

    def _do_start(self) -> dict:
        self._charge_m3("start")
        return {}

    def _do_snapshot(self, label: str) -> str:
        self._charge_m3("snapshot", "storage")
        return f"{self.mode.lower()}-{label}"

    def _do_restore(self, snapshot_id: str) -> dict:
        if self.mode == "M3" and self._cloud._pending_charge is not None:
            self._charge_m3("restore", "storage")
        return {}

    def _do_resize(self, spec: dict) -> dict:
        self._charge_m3("resize")
        return {}

    def _do_destroy(self, keep_volume: bool) -> dict:
        if keep_volume:
            self._charge_m3("destroy", "storage")
        return {}


# --------------------------------------------------------------------------
# Local agent adapter (dev/tests)
# --------------------------------------------------------------------------

class LocalAgentAdapter(BackendAdapter):
    """Wraps a workspace directory; honest tier NONE, dev-only label.

    This is not isolation of any kind and says so in capabilities.
    """

    MARKER = ".nova-local-agent"

    def __init__(self, name: str = "local-agent",
                 workspace_dir: str | Path = ".nova-local-workspace",
                 audit_callbacks: list[Callable] | None = None) -> None:
        super().__init__(name, audit_callbacks)
        if not str(workspace_dir).strip() or "\x00" in str(workspace_dir):
            raise ComputeError("INVALID_SPEC", "workspace_dir required")
        self.workspace_dir = Path(workspace_dir)

    def describe_capabilities(self) -> Capabilities:
        return Capabilities(
            backend_kind=BackendKind.LOCAL_AGENT,
            isolation_tier=IsolationTier.NONE,
            methods=ALL_METHODS,
            features=("local-agent-dev", "no-isolation",
                      "not-for-sensitive-work"),
            limits={"label": "local-agent-dev",
                    "workspace_dir": str(self.workspace_dir)},
            snapshot_online=False, billable=False, host_os="unknown")

    def estimate_cost(self, spec: dict | None,
                      duration_range: tuple = (1.0, 4.0)) -> CostEstimate:
        return self._local_estimate(duration_range)

    def _do_provision(self, spec: dict) -> dict:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / self.MARKER).write_text(
            "local-agent-dev workspace\n", encoding="utf-8")
        return {"workspace_dir": str(self.workspace_dir)}

    def _snapshot_dir(self, snapshot_id: str) -> Path:
        return self.workspace_dir / ".snapshots" / snapshot_id

    def _do_snapshot(self, label: str) -> str:
        dest = self._snapshot_dir(label)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for item in self.workspace_dir.iterdir():
            if item.name in (".snapshots", self.MARKER):
                continue
            if item.is_dir():
                shutil.copytree(item, dest / item.name)
            else:
                shutil.copy2(item, dest / item.name)
        return label

    def _do_restore(self, snapshot_id: str) -> dict:
        src = self._snapshot_dir(snapshot_id)
        for item in self.workspace_dir.iterdir():
            if item.name in (".snapshots", self.MARKER):
                continue
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        if src.exists():
            for item in src.iterdir():
                if item.is_dir():
                    shutil.copytree(item, self.workspace_dir / item.name)
                else:
                    shutil.copy2(item, self.workspace_dir / item.name)
        return {"restored": snapshot_id}

    def _do_destroy(self, keep_volume: bool) -> dict:
        if not keep_volume and self.workspace_dir.exists():
            # Only ever delete a directory we marked as ours.
            if not (self.workspace_dir / self.MARKER).exists():
                raise ComputeError(
                    "REFUSED",
                    "workspace lacks local-agent marker; not deleting")
            shutil.rmtree(self.workspace_dir)
        return {"keep_volume": keep_volume,
                "workspace_dir": str(self.workspace_dir)}


# --------------------------------------------------------------------------
# Conformance helper (blueprint 4.5.4/4.6)
# --------------------------------------------------------------------------

def conformance_check(adapter: BackendAdapter,
                      approval_factory: Callable | None = None,
                      spec: dict | None = None
                      ) -> list[tuple[str, bool, str]]:
    """Run lifecycle/idempotency/capabilities checks on a fresh adapter.

    Returns [(name, ok, detail), ...]; never raises for a failed
    check.  Destructive: the adapter ends destroyed/absent.
    ``approval_factory(action, spec) -> ApprovalRecord`` supplies
    approvals for billable adapters.  Describe-only adapters (Termux
    M1) are checked for honest refusal instead of lifecycle.
    """
    results: list[tuple[str, bool, str]] = []
    spec = _merged_spec(spec)

    def check(name: str, fn: Callable[[], str]) -> bool:
        try:
            detail = fn() or "ok"
            results.append((name, True, detail))
            return True
        except Exception as exc:                       # noqa: BLE001
            results.append((name, False, f"{type(exc).__name__}: {exc}"))
            return False

    def approval(action: str):
        return approval_factory(action, spec) if approval_factory else None

    caps_holder: dict = {}

    def _caps() -> str:
        caps = adapter.describe_capabilities()
        caps_holder["caps"] = caps
        assert caps.methods, "no methods declared"
        assert caps.protocol_versions, "no protocol versions"
        return f"{caps.backend_kind.value}/{caps.isolation_tier.value}"
    if not check("capabilities", _caps):
        return results
    caps = caps_holder["caps"]

    def _estimate() -> str:
        est = adapter.estimate_cost(spec, (1.0, 4.0))
        assert est.high >= est.low >= 0
        assert est.assumptions, "estimate without assumptions"
        return f"{est.low}-{est.high} {est.currency} ({est.price_source})"
    check("estimate_cost_range", _estimate)

    if "no-local-compute" in caps.features:
        def _refuses() -> str:
            try:
                adapter.provision(spec, "conf-provision")
            except ComputeError as exc:
                return f"refused as declared: {exc.code}"
            raise AssertionError("describe-only adapter provisioned")
        check("describe_only_refusal", _refuses)
        check("health", lambda: str(adapter.health()["state"]))
        return results

    holder: dict = {}

    def _provision() -> str:
        result = adapter.provision(spec, "conf-provision",
                                   approval("provision"))
        holder["instance"] = result.instance_id
        assert adapter.state is LifecycleState.STOPPED
        return f"instance {result.instance_id}"
    if not check("provision", _provision):
        return results

    def _provision_replay() -> str:
        result = adapter.provision(spec, "conf-provision",
                                   approval("provision"))
        assert result.instance_id == holder["instance"]
        return "same instance on key replay"
    check("provision_idempotent", _provision_replay)

    def _start() -> str:
        adapter.start("conf-start", approval("start"))
        assert adapter.state is LifecycleState.RUNNING
        adapter.start("conf-start", approval("start"))     # replay
        adapter.start("conf-start-again", approval("start"))  # no-op
        assert adapter.state is LifecycleState.RUNNING
        return "running; repeats are no-ops"
    if not check("start_idempotent", _start):
        return results

    if "pause" in caps.methods:
        def _pause_resume() -> str:
            adapter.pause("conf-pause")
            assert adapter.state is LifecycleState.PAUSED
            adapter.pause("conf-pause-again")
            adapter.resume("conf-resume")
            assert adapter.state is LifecycleState.RUNNING
            return "pause/resume round-trip"
        check("pause_resume", _pause_resume)
    else:
        def _pause_absent() -> str:
            try:
                adapter.pause("conf-pause")
            except ComputeError as exc:
                assert exc.code == "CAPABILITY_ABSENT", exc.code
                return "pause absent and refused, not emulated"
            raise AssertionError("pause succeeded but not declared")
        check("pause_capability_absent", _pause_absent)

    def _snapshot() -> str:
        # Snapshot storage is billable on cloud adapters: supply an
        # approval (local adapters ignore it).  Replay is idempotent
        # and neither re-gates nor re-charges.
        result = adapter.snapshot("conf-snap", "conf-snapshot",
                                  approval("snapshot"))
        replay = adapter.snapshot("conf-snap", "conf-snapshot",
                                  approval("snapshot"))
        assert result.snapshot_id == replay.snapshot_id
        assert adapter.state is LifecycleState.RUNNING
        holder["snapshot"] = result.snapshot_id
        return f"snapshot {result.snapshot_id}"
    check("snapshot_idempotent", _snapshot)

    def _restore() -> str:
        adapter.restore(holder["snapshot"], "conf-restore")
        return "restored"
    check("restore", _restore)

    def _stop() -> str:
        adapter.stop("conf-stop")
        adapter.stop("conf-stop-again")
        assert adapter.state is LifecycleState.STOPPED
        return "stopped; repeat is no-op"
    check("stop_idempotent", _stop)

    def _illegal() -> str:
        try:
            adapter.pause("conf-illegal-pause")
        except ComputeError as exc:
            return f"illegal transition refused: {exc.code}"
        raise AssertionError("pause from stopped was allowed")
    check("illegal_transition_refused", _illegal)

    def _destroy() -> str:
        # keep_volume retains billable storage on cloud adapters.
        adapter.destroy(keep_volume=True, key="conf-destroy",
                        approval=approval("destroy"))
        assert adapter.state is LifecycleState.ABSENT
        adapter.destroy(keep_volume=True, key="conf-destroy-again",
                        approval=approval("destroy"))
        return "destroyed; repeat after absent succeeds"
    check("destroy_idempotent", _destroy)

    check("audit_trail",
          lambda: f"{len(adapter.audit_log)} audit entries"
          if adapter.audit_log else (_ for _ in ()).throw(
              AssertionError("empty audit log")))
    check("health_metrics",
          lambda: f"{adapter.health()['state']}/"
                  f"{adapter.metrics()['adapter']}")
    return results
