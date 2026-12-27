"""Compute-layer configuration: fail-closed validation (Appendix D).

Unknown keys are errors (a typo must not silently drop a safety
limit).  Secrets are referenced by name / ``env:VAR`` only; an inline
secret value anywhere in the tree is a validation error and the value
is never echoed in the message.  Cloud approval cannot be disabled.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .policy import PlacementPolicy
from .types import BackendKind, IsolationTier

SCHEMA_VERSION = 1
HOST_OSES = frozenset({"linux", "windows", "android", "cloud", "unknown"})
PRIVACY_CLASSES = frozenset({"standard", "local_only", "personal",
                             "secrets_adjacent"})
MOBILE_TIERS = {"M1": "M1", "M2": "M2", "M3": "M3",
                "control_plane": "M1", "proot_limited": "M2",
                "phone_cloud_hybrid": "M3"}

_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|access[_-]?key|secret|token|password|passwd|"
    r"credential|private[_-]?key)", re.IGNORECASE)
_REF_VALUE_RE = re.compile(r"^(env:[A-Z_][A-Z0-9_]*|secret_ref:[A-Za-z0-9_.-]+)$")
_HOSTNAME_RE = re.compile(
    r"^(\*\.)?[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(\.[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?)*$")
_BACKEND_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class ConfigError(ValueError):
    """Field-level config validation error (fail closed)."""


def _fail(path: str, message: str) -> None:
    raise ConfigError(f"{path}: {message}")


def scan_for_secrets(node: Any, path: str = "config") -> None:
    """Reject inline secret values; allow *_ref names and env: refs."""
    if isinstance(node, dict):
        for key, value in node.items():
            key_s = str(key)
            child = f"{path}.{key_s}"
            if _SECRET_KEY_RE.search(key_s):
                is_ref_key = key_s.lower().endswith(("_ref", "_reference"))
                if value is None:
                    pass
                elif isinstance(value, str) and (
                        _REF_VALUE_RE.match(value)
                        or (is_ref_key and value
                            and " " not in value and len(value) <= 128)):
                    pass
                else:
                    _fail(child, "inline secret values are forbidden; "
                                 "use a secret reference name or "
                                 "env:VAR_NAME")
            scan_for_secrets(value, child)
    elif isinstance(node, (list, tuple)):
        for i, item in enumerate(node):
            scan_for_secrets(item, f"{path}[{i}]")


def _check_unknown(data: dict, allowed: set, path: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        _fail(path, f"unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _as_dict(data: Any, path: str) -> dict:
    if data is None:
        return {}
    if not isinstance(data, dict):
        _fail(path, f"must be a mapping, got {type(data).__name__}")
    return data


def _bool(data: dict, key: str, default: bool, path: str) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        _fail(f"{path}.{key}", "must be true or false")
    return value


def _int_range(data: dict, key: str, default: int, lo: int, hi: int,
               path: str) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{path}.{key}", "must be an integer")
    if not lo <= value <= hi:
        _fail(f"{path}.{key}", f"must be in [{lo}, {hi}], got {value}")
    return value


def _number(data: dict, key: str, default: float | None, path: str,
            minimum: float = 0.0) -> float | None:
    value = data.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{path}.{key}", "must be a number")
    if not math.isfinite(float(value)):
        _fail(f"{path}.{key}", "must be finite")
    if value < minimum:
        _fail(f"{path}.{key}", f"must be >= {minimum}, got {value}")
    return float(value)


def _str(data: dict, key: str, default: str, path: str,
         required: bool = False) -> str:
    value = data.get(key, default)
    if not isinstance(value, str):
        _fail(f"{path}.{key}", "must be a string")
    if required and not value.strip():
        _fail(f"{path}.{key}", "must not be empty")
    return value


# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BackendConfig:
    kind: BackendKind
    name: str
    host_os: str = "unknown"
    workspace_root: str = ""
    vcpu: int = 2
    ram_mb: int = 4096
    disk_gb: int = 40
    egress_allowlist: tuple = ()
    shell_enabled: bool = False

    @classmethod
    def from_dict(cls, data: Any, path: str = "backend") -> "BackendConfig":
        data = _as_dict(data, path)
        _check_unknown(data, {"kind", "type", "name", "host_os",
                              "workspace_root", "vcpu", "vcpus", "ram_mb",
                              "ram_gb", "disk_gb", "resources",
                              "egress_allowlist", "shell_enabled"}, path)
        kind_raw = data.get("kind", data.get("type"))
        if kind_raw is None:
            _fail(f"{path}.kind", "is required")
        try:
            kind = BackendKind(kind_raw)
        except ValueError:
            _fail(f"{path}.kind",
                  f"must be one of {[k.value for k in BackendKind]}")
        resources = _as_dict(data.get("resources"), f"{path}.resources")
        _check_unknown(resources, {"vcpu", "vcpus", "ram_mb", "ram_gb",
                                   "disk_gb"}, f"{path}.resources")
        merged = {**resources, **{k: v for k, v in data.items()
                                  if k in ("vcpu", "vcpus", "ram_mb",
                                           "ram_gb", "disk_gb")}}
        if "vcpus" in merged and "vcpu" not in merged:
            merged["vcpu"] = merged["vcpus"]
        if "ram_gb" in merged and "ram_mb" not in merged:
            gb = merged["ram_gb"]
            if isinstance(gb, bool) or not isinstance(gb, (int, float)) \
                    or not math.isfinite(float(gb)) \
                    or not 0.25 <= float(gb) <= 256:
                _fail(f"{path}.ram_gb", "must be a finite number in "
                                        "[0.25, 256]")
            merged["ram_mb"] = int(gb * 1024)
        host_os = _str(data, "host_os", "unknown", path)
        if host_os not in HOST_OSES:
            _fail(f"{path}.host_os", f"must be one of {sorted(HOST_OSES)}")
        egress = data.get("egress_allowlist", [])
        if (not isinstance(egress, (list, tuple)) or len(egress) > 64
                or any(not isinstance(e, str) or len(e) > 253
                       or not _HOSTNAME_RE.match(e)
                       for e in egress)):
            _fail(f"{path}.egress_allowlist",
                  "must be a list of bare hostnames (no scheme/path)")
        name = _str(data, "name", "", path, required=True)
        if not _BACKEND_NAME_RE.match(name) or ".." in name:
            _fail(f"{path}.name",
                  "must match [A-Za-z0-9][A-Za-z0-9._-]{0,63} with "
                  "no '..' (it flows into disk paths/hypervisor argv)")
        workspace_root = _str(data, "workspace_root", "", path)
        if any(ord(c) < 32 for c in workspace_root):
            _fail(f"{path}.workspace_root", "must not contain controls")
        return cls(
            kind=kind,
            name=name,
            host_os=host_os,
            workspace_root=workspace_root,
            vcpu=_int_range(merged, "vcpu", 2, 1, 64, path),
            ram_mb=_int_range(merged, "ram_mb", 4096, 256, 262144, path),
            disk_gb=_int_range(merged, "disk_gb", 40, 1, 4096, path),
            egress_allowlist=tuple(egress),
            shell_enabled=_bool(data, "shell_enabled", False, path))

    def to_dict(self) -> dict:
        return {"kind": self.kind.value, "name": self.name,
                "host_os": self.host_os,
                "workspace_root": self.workspace_root,
                "resources": {"vcpu": self.vcpu, "ram_mb": self.ram_mb,
                              "disk_gb": self.disk_gb},
                "egress_allowlist": list(self.egress_allowlist),
                "shell_enabled": self.shell_enabled}


@dataclass(frozen=True)
class PolicyConfig:
    policy: PlacementPolicy = PlacementPolicy.LOCAL_PREFERRED
    min_tier: IsolationTier = IsolationTier.VM
    privacy: str = "standard"
    first_cloud_use_manual: bool = True
    forbid_tier_downgrade: bool = True

    @classmethod
    def from_dict(cls, data: Any, path: str = "policy") -> "PolicyConfig":
        data = _as_dict(data, path)
        _check_unknown(data, {"policy", "min_tier", "privacy",
                              "first_cloud_use_manual",
                              "forbid_tier_downgrade"}, path)
        raw_policy = data.get("policy", "LOCAL_PREFERRED")
        try:
            policy = PlacementPolicy(raw_policy)
        except ValueError:
            _fail(f"{path}.policy",
                  f"must be one of {[p.value for p in PlacementPolicy]}")
        raw_tier = data.get("min_tier", "vm")
        try:
            min_tier = IsolationTier(raw_tier)
        except ValueError:
            _fail(f"{path}.min_tier",
                  f"must be one of {[t.value for t in IsolationTier]}")
        privacy = _str(data, "privacy", "standard", path)
        if privacy not in PRIVACY_CLASSES:
            _fail(f"{path}.privacy",
                  f"must be one of {sorted(PRIVACY_CLASSES)}")
        return cls(policy=policy, min_tier=min_tier, privacy=privacy,
                   first_cloud_use_manual=_bool(
                       data, "first_cloud_use_manual", True, path),
                   forbid_tier_downgrade=_bool(
                       data, "forbid_tier_downgrade", True, path))

    def to_dict(self) -> dict:
        return {"policy": self.policy.value,
                "min_tier": self.min_tier.value, "privacy": self.privacy,
                "first_cloud_use_manual": self.first_cloud_use_manual,
                "forbid_tier_downgrade": self.forbid_tier_downgrade}


@dataclass(frozen=True)
class BudgetConfig:
    per_job_cap: float = 5.0
    daily_cap: float = 20.0
    monthly_cap: float = 200.0
    currency: str = "USD"
    idle_shutdown_seconds: int | None = 900
    max_runtime_seconds: int | None = 28800

    @classmethod
    def from_dict(cls, data: Any, path: str = "budgets") -> "BudgetConfig":
        data = _as_dict(data, path)
        _check_unknown(data, {"per_job_cap", "daily_cap", "monthly_cap",
                              "currency", "idle_shutdown_seconds",
                              "max_runtime_seconds"}, path)
        cfg = cls(
            per_job_cap=_number(data, "per_job_cap", 5.0, path),
            daily_cap=_number(data, "daily_cap", 20.0, path),
            monthly_cap=_number(data, "monthly_cap", 200.0, path),
            currency=_str(data, "currency", "USD", path, required=True),
            idle_shutdown_seconds=(
                None if data.get("idle_shutdown_seconds", 900) is None
                else _int_range(data, "idle_shutdown_seconds", 900,
                                60, 86400, path)),
            max_runtime_seconds=(
                None if data.get("max_runtime_seconds", 28800) is None
                else _int_range(data, "max_runtime_seconds", 28800,
                                60, 604800, path)))
        if not cfg.per_job_cap <= cfg.daily_cap <= cfg.monthly_cap:
            _fail(path, "caps must satisfy per_job <= daily <= monthly")
        if len(cfg.currency) != 3 or not cfg.currency.isalpha():
            _fail(f"{path}.currency", "must be a 3-letter currency code")
        return cfg

    def to_dict(self) -> dict:
        return {"per_job_cap": self.per_job_cap,
                "daily_cap": self.daily_cap,
                "monthly_cap": self.monthly_cap,
                "currency": self.currency,
                "idle_shutdown_seconds": self.idle_shutdown_seconds,
                "max_runtime_seconds": self.max_runtime_seconds}


@dataclass(frozen=True)
class WorkspaceConfig:
    root: str = ""
    disk_quota_gb: int = 20
    worktree_per_task: bool = True
    snapshots_keep: int = 5

    @classmethod
    def from_dict(cls, data: Any,
                  path: str = "workspace") -> "WorkspaceConfig":
        data = _as_dict(data, path)
        _check_unknown(data, {"root", "path", "disk_quota_gb",
                              "worktree_per_task", "snapshots_keep"}, path)
        root = data.get("root", data.get("path", ""))
        if not isinstance(root, str):
            _fail(f"{path}.root", "must be a string")
        return cls(root=root,
                   disk_quota_gb=_int_range(data, "disk_quota_gb", 20,
                                            1, 4096, path),
                   worktree_per_task=_bool(data, "worktree_per_task",
                                           True, path),
                   snapshots_keep=_int_range(data, "snapshots_keep", 5,
                                             0, 100, path))

    def to_dict(self) -> dict:
        return {"root": self.root, "disk_quota_gb": self.disk_quota_gb,
                "worktree_per_task": self.worktree_per_task,
                "snapshots_keep": self.snapshots_keep}


@dataclass(frozen=True)
class MobileConfig:
    tier: str = "M1"                      # M1 | M2 | M3
    proot_sensitive_ops_enabled: bool = False
    tier_disclosure: bool = True

    @classmethod
    def from_dict(cls, data: Any, path: str = "mobile") -> "MobileConfig":
        data = _as_dict(data, path)
        _check_unknown(data, {"tier", "mode",
                              "proot_sensitive_ops_enabled",
                              "tier_disclosure"}, path)
        raw = data.get("tier", data.get("mode", "M1"))
        if raw not in MOBILE_TIERS:
            _fail(f"{path}.tier",
                  f"must be one of {sorted(MOBILE_TIERS)}")
        sensitive = _bool(data, "proot_sensitive_ops_enabled", False, path)
        if sensitive:
            _fail(f"{path}.proot_sensitive_ops_enabled",
                  "enabling sensitive ops on proot (M2) requires an "
                  "explicit operator decision; it is not a config toggle")
        disclosure = _bool(data, "tier_disclosure", True, path)
        if not disclosure:
            _fail(f"{path}.tier_disclosure",
                  "tier disclosure is always on (no silent downgrade)")
        return cls(tier=MOBILE_TIERS[raw],
                   proot_sensitive_ops_enabled=sensitive,
                   tier_disclosure=disclosure)

    def to_dict(self) -> dict:
        return {"tier": self.tier,
                "proot_sensitive_ops_enabled":
                    self.proot_sensitive_ops_enabled,
                "tier_disclosure": self.tier_disclosure}


@dataclass(frozen=True)
class CloudConfig:
    provider: str | None = None           # None = fake adapter only
    region: str = ""
    size: str = ""
    approval_required: bool = True        # cannot be disabled
    max_hourly_usd: float | None = None
    credential_ref: str | None = None     # secret *name* only

    @classmethod
    def from_dict(cls, data: Any, path: str = "cloud") -> "CloudConfig":
        data = _as_dict(data, path)
        _check_unknown(data, {"provider", "region", "size",
                              "approval_required", "max_hourly_usd",
                              "credential_ref"}, path)
        approval = _bool(data, "approval_required", True, path)
        if approval is not True:
            _fail(f"{path}.approval_required",
                  "cloud approval cannot be disabled; every billable "
                  "action requires the operator's approval (blueprint 4.7.4)")
        provider = data.get("provider")
        if provider is not None and (not isinstance(provider, str)
                                     or not provider.strip()):
            _fail(f"{path}.provider", "must be a non-empty string or null")
        credential_ref = data.get("credential_ref")
        if credential_ref is not None and (
                not isinstance(credential_ref, str)
                or " " in credential_ref or len(credential_ref) > 128):
            _fail(f"{path}.credential_ref",
                  "must be a secret reference name, never a value")
        max_hourly = _number(data, "max_hourly_usd", None, path,
                             minimum=0.0)
        if max_hourly is not None and max_hourly == 0:
            _fail(f"{path}.max_hourly_usd", "must be > 0 when set")
        if provider is not None and max_hourly is None:
            _fail(f"{path}.max_hourly_usd",
                  "required when a real provider is configured "
                  "(hard hourly ceiling)")
        region = _str(data, "region", "", path)
        size = _str(data, "size", "", path)
        for what, value in (("provider", provider or ""),
                            ("region", region), ("size", size)):
            if value and not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
                _fail(f"{path}.{what}", "invalid characters/length")
        return cls(provider=provider,
                   region=region,
                   size=size,
                   approval_required=True,
                   max_hourly_usd=max_hourly,
                   credential_ref=credential_ref)

    def to_dict(self) -> dict:
        return {"provider": self.provider, "region": self.region,
                "size": self.size,
                "approval_required": self.approval_required,
                "max_hourly_usd": self.max_hourly_usd,
                "credential_ref": self.credential_ref}


@dataclass(frozen=True)
class ComputeConfig:
    schema_version: int = SCHEMA_VERSION
    backends: tuple = ()
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    budgets: BudgetConfig = field(default_factory=BudgetConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    mobile: MobileConfig = field(default_factory=MobileConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)

    @classmethod
    def from_dict(cls, data: Any) -> "ComputeConfig":
        if not isinstance(data, dict):
            _fail("config", "must be a mapping")
        scan_for_secrets(data)
        _check_unknown(data, {"schema_version", "backends", "policy",
                              "budgets", "workspace", "mobile", "cloud"},
                       "config")
        version = data.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            _fail("config.schema_version",
                  f"unsupported version {version!r}; expected "
                  f"{SCHEMA_VERSION} (migrations are explicit)")
        raw_backends = data.get("backends", [])
        if not isinstance(raw_backends, (list, tuple)):
            _fail("config.backends", "must be a list")
        backends = tuple(
            BackendConfig.from_dict(b, f"config.backends[{i}]")
            for i, b in enumerate(raw_backends))
        cfg = cls(
            schema_version=version, backends=backends,
            policy=PolicyConfig.from_dict(data.get("policy"),
                                          "config.policy"),
            budgets=BudgetConfig.from_dict(data.get("budgets"),
                                           "config.budgets"),
            workspace=WorkspaceConfig.from_dict(data.get("workspace"),
                                                "config.workspace"),
            mobile=MobileConfig.from_dict(data.get("mobile"),
                                          "config.mobile"),
            cloud=CloudConfig.from_dict(data.get("cloud"), "config.cloud"))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        names = [b.name for b in self.backends]
        if len(names) != len({n.casefold() for n in names}):
            _fail("config.backends", f"duplicate backend names: {names}")
        kinds = {b.kind for b in self.backends}
        if (self.mobile.tier == "M3"
                and BackendKind.CLOUD not in kinds
                and self.cloud.provider is None):
            _fail("config.mobile.tier",
                  "M3 (phone+cloud) requires a cloud backend or a "
                  "configured cloud provider")
        if self.cloud.approval_required is not True:
            _fail("config.cloud.approval_required",
                  "cloud approval cannot be disabled")

    def to_dict(self) -> dict:
        return {"schema_version": self.schema_version,
                "backends": [b.to_dict() for b in self.backends],
                "policy": self.policy.to_dict(),
                "budgets": self.budgets.to_dict(),
                "workspace": self.workspace.to_dict(),
                "mobile": self.mobile.to_dict(),
                "cloud": self.cloud.to_dict()}


def example_config_dict() -> dict:
    """A complete, valid example (fake cloud only; nothing billable)."""
    return {
        "schema_version": 1,
        "backends": [
            {"kind": "qemu-kvm", "name": "home-qemu", "host_os": "linux",
             "workspace_root": "/var/lib/nova/qemu",
             "resources": {"vcpu": 4, "ram_mb": 8192, "disk_gb": 80},
             "egress_allowlist": ["pypi.org", "github.com"],
             "shell_enabled": False},
            {"kind": "virtualbox", "name": "laptop-vbox",
             "host_os": "windows",
             "workspace_root": "C:\\Nova\\VMs",
             "resources": {"vcpu": 2, "ram_mb": 4096, "disk_gb": 40},
             "egress_allowlist": [], "shell_enabled": False},
            {"kind": "cloud-generic", "name": "cloud-burst",
             "host_os": "cloud", "workspace_root": "",
             "resources": {"vcpu": 4, "ram_mb": 8192, "disk_gb": 80},
             "egress_allowlist": ["pypi.org"], "shell_enabled": False},
            {"kind": "termux", "name": "phone", "host_os": "android",
             "workspace_root": "", "resources": {"vcpu": 1,
                                                 "ram_mb": 1024,
                                                 "disk_gb": 8},
             "egress_allowlist": [], "shell_enabled": False},
        ],
        "policy": {"policy": "LOCAL_PREFERRED", "min_tier": "vm",
                   "privacy": "standard",
                   "first_cloud_use_manual": True,
                   "forbid_tier_downgrade": True},
        "budgets": {"per_job_cap": 5.0, "daily_cap": 20.0,
                    "monthly_cap": 200.0, "currency": "USD",
                    "idle_shutdown_seconds": 900,
                    "max_runtime_seconds": 28800},
        "workspace": {"root": "~/work", "disk_quota_gb": 20,
                      "worktree_per_task": True, "snapshots_keep": 5},
        "mobile": {"tier": "M1", "proot_sensitive_ops_enabled": False,
                   "tier_disclosure": True},
        "cloud": {"provider": None, "region": "", "size": "",
                  "approval_required": True, "max_hourly_usd": None,
                  "credential_ref": "cloud-api"},
    }
