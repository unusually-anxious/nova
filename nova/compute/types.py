"""Shared types for the Linux Compute Backend layer (v1.2 Phase 1).

Three-layer architecture (blueprint section 3):
  (a) NOVA Core            -- policy, approvals, budgets, memory, audit
  (b) Linux Compute Backend -- this package: execution + containment
  (c) Model Inference Backend -- nova.core.inference_backend

Compute and inference are independently configurable/replaceable.  Nothing
in this package calls a model; nothing in the inference layer executes code.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

PROTOCOL_NAME = "nova-vm-protocol"
PROTOCOL_VERSION = "1.0.0"
TOOL_CATALOG_VERSION = "1.0.0"


class ComputeError(Exception):
    """Structured compute-layer error (blueprint Appendix C.9 taxonomy)."""

    def __init__(self, code: str, detail: str = "", retryable: bool = False,
                 op_state: str | None = None) -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail[:500]
        self.retryable = retryable
        self.op_state = op_state

    def to_dict(self) -> dict:
        return {"code": self.code, "retryable": self.retryable,
                "detail": self.detail, "op_state": self.op_state}


class BackendKind(str, enum.Enum):
    QEMU_KVM = "qemu-kvm"
    VIRTUALBOX = "virtualbox"
    CLOUD = "cloud-generic"
    TERMUX = "termux"
    LOCAL_AGENT = "local-agent"
    FAKE = "fake"


class IsolationTier(str, enum.Enum):
    """Ordered strongest-first; policy may set a floor (no silent downgrade)."""
    VM = "vm"                    # local hypervisor VM
    CLOUD_VM = "cloud-vm"        # provider VM
    SANDBOX = "sandbox"          # bubblewrap namespaces (Linux A1)
    CONTAINER = "container"      # inside-VM test env only, not outer boundary
    PROOT = "proot"              # Termux M2: NOT a security boundary
    NONE = "none"

    @property
    def rank(self) -> int:
        return {"vm": 4, "cloud-vm": 4, "sandbox": 3, "container": 2,
                "proot": 1, "none": 0}[self.value]


class LifecycleState(str, enum.Enum):
    ABSENT = "absent"
    PROVISIONING = "provisioning"
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    SNAPSHOTTING = "snapshotting"
    STOPPING = "stopping"
    FAILED = "failed"
    QUARANTINED = "quarantined"


# Legal lifecycle transitions (blueprint 4.5.1).  Anything else is refused.
LIFECYCLE_TRANSITIONS: dict[LifecycleState, frozenset] = {
    LifecycleState.ABSENT: frozenset({LifecycleState.PROVISIONING}),
    LifecycleState.PROVISIONING: frozenset(
        {LifecycleState.STOPPED, LifecycleState.FAILED}),
    LifecycleState.STOPPED: frozenset(
        {LifecycleState.STARTING, LifecycleState.ABSENT,
         LifecycleState.QUARANTINED}),
    LifecycleState.STARTING: frozenset(
        {LifecycleState.RUNNING, LifecycleState.FAILED}),
    LifecycleState.RUNNING: frozenset(
        {LifecycleState.PAUSED, LifecycleState.SNAPSHOTTING,
         LifecycleState.STOPPING, LifecycleState.FAILED,
         LifecycleState.QUARANTINED}),
    LifecycleState.PAUSED: frozenset(
        {LifecycleState.RUNNING, LifecycleState.STOPPING,
         LifecycleState.FAILED}),
    LifecycleState.SNAPSHOTTING: frozenset(
        {LifecycleState.RUNNING, LifecycleState.FAILED}),
    LifecycleState.STOPPING: frozenset(
        {LifecycleState.STOPPED, LifecycleState.FAILED}),
    LifecycleState.FAILED: frozenset(
        {LifecycleState.STOPPED, LifecycleState.ABSENT,
         LifecycleState.QUARANTINED}),
    LifecycleState.QUARANTINED: frozenset(
        {LifecycleState.STOPPED, LifecycleState.ABSENT}),
}


@dataclass(frozen=True)
class Capabilities:
    backend_kind: BackendKind
    isolation_tier: IsolationTier
    methods: tuple = ()
    features: tuple = ()
    limits: dict = field(default_factory=dict)
    snapshot_online: bool = False
    billable: bool = False
    host_os: str = "unknown"      # linux | windows | android | cloud | unknown
    protocol_versions: tuple = (PROTOCOL_VERSION,)
    tool_catalog_version: str = TOOL_CATALOG_VERSION

    def to_dict(self) -> dict:
        return {
            "backend_kind": self.backend_kind.value,
            "isolation_tier": self.isolation_tier.value,
            "methods": list(self.methods),
            "features": list(self.features),
            "limits": dict(self.limits),
            "snapshot_online": self.snapshot_online,
            "billable": self.billable,
            "host_os": self.host_os,
            "protocol_versions": list(self.protocol_versions),
            "tool_catalog_version": self.tool_catalog_version,
        }


@dataclass(frozen=True)
class CostEstimate:
    """Range estimate with assumptions; point estimates are prohibited."""
    low: float
    high: float
    currency: str = "USD"
    assumptions: tuple = ()
    price_source: str = "unverified"
    estimated_at: str = ""

    def __post_init__(self) -> None:
        if self.low < 0 or self.high < self.low:
            raise ValueError("invalid cost estimate range")

    def to_dict(self) -> dict:
        return {"low": self.low, "high": self.high,
                "currency": self.currency,
                "assumptions": list(self.assumptions),
                "price_source": self.price_source,
                "estimated_at": self.estimated_at}


@dataclass(frozen=True)
class ApprovalRecord:
    """Kai approval for a billable/destructive action (blueprint 4.7.4).

    Exact-bound + signed (v1.3 A7): ``params_hash`` is the canonical
    hash of the exact parameters, ``workspace_id`` the backend/
    workspace it authorises, ``max_cost_high`` the ceiling, and
    ``signature`` an HMAC by the local approver key (0600 file, see
    nova.approval_binding) over all of it.  Unsigned records, or
    records whose approver string was typed by the caller, are
    forgery and are rejected by validate_approval.  Mint records via
    nova.compute.budgets.mint_approval_record, never by hand.
    """
    approval_id: str
    action: str
    approver: str
    expires_at: str               # ISO-8601 UTC
    max_cost_high: float | None = None
    max_runtime_seconds: int | None = None
    spec_hash: str = ""
    workspace_id: str = ""
    params_hash: str = ""
    signature: str = ""
    # Single-use marking: set when the approval authorises an action.
    # Excluded from equality/repr; mutated via object.__setattr__
    # because the record is otherwise frozen.
    consumed_at: str | None = field(default=None, compare=False,
                                    repr=False)

    def signed_payload(self) -> dict:
        """Canonical payload covered by ``signature``."""
        return {"approval_id": self.approval_id, "action": self.action,
                "approver": self.approver, "expires_at": self.expires_at,
                "max_cost_high": self.max_cost_high,
                "max_runtime_seconds": self.max_runtime_seconds,
                "spec_hash": self.spec_hash,
                "workspace_id": self.workspace_id,
                "params_hash": self.params_hash}

    def to_dict(self) -> dict:
        return {**self.signed_payload(), "signature": self.signature,
                "consumed_at": self.consumed_at}


def spec_hash(spec: Any) -> str:
    """Canonical hash of a spec/params dict (exact binding, A7)."""
    from nova.approval_binding import canonical_params_hash
    return canonical_params_hash(spec)
