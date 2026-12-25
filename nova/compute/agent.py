"""nova-vm-agent core: transport-agnostic Agent (blueprint App. C).

The Agent independently enforces the path jail, program classification,
quotas, deadlines, grant scope, and approval tokens even if Core is buggy or
compromised (C.13).  It never calls a model, never mints approvals, and
cannot widen its own limits.  Transports: in-process dispatch (tests / fake
backend) and JSON-lines stdio (``serve_stdio`` / ``python -m
nova.compute.agent``); SSH/mTLS transports wrap the same handle() core.

Execution outcomes (non-zero exit, timeout, cancel) are *results* with a
terminal op state, not exceptions.  Policy/schema/auth failures are
ComputeErrors carried in the response envelope's ``error`` field.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from nova.coding.workspace import is_secret_env

from .protocol import (METHOD_CATALOG, SessionGrant, SessionGuard,
                       build_response, method_info, negotiate_version,
                       params_hash, validate_envelope)
from .types import (PROTOCOL_VERSION, BackendKind, Capabilities, ComputeError,
                    IsolationTier)

AGENT_VERSION = "1.2.0"
TERMINAL_STATES = ("succeeded", "failed", "cancelled_clean",
                   "interrupted_effect_may_have_occurred", "timed_out",
                   "policy_denied")
PROOT_DISCLOSURE = ("isolation_tier=proot: proot is NOT a security boundary; "
                    "shell.exec, fs.delete, unclassified proc.exec and "
                    "declared-command violations are always denied on "
                    "this tier (no step-up override)")
# Only a real hypervisor/provider VM contains arbitrary code.  Every
# other tier (container/proot/none -- i.e. the local-agent tier) gets
# declared-command classification on proc.exec (finding E10): inline
# interpreter code, installer modules, git config-injection bypasses
# and shell-metachar programs are refused unless a single-use step-up
# approval token is presented (proot: refused outright, see above).
VM_TIERS = frozenset({IsolationTier.VM, IsolationTier.CLOUD_VM})


def _non_vm_disclosure(tier: IsolationTier) -> str:
    return (f"isolation_tier={tier.value}: not a VM boundary; "
            "proc.exec is limited to declared commands (no inline "
            "interpreter code / installer modules / git -c bypasses) "
            "without a single-use step-up approval token")

# Small explicit argv allowlist (C.13.2).  ls/cat deliberately absent: file
# access goes through jailed fs.* methods, not programs.
PROGRAM_CATEGORIES = {
    "echo": "read", "true": "read", "false": "read", "pwd": "read",
    "whoami": "read",
    "python3": "build", "python": "build",
    "pytest": "test",
}
_GIT_READ = {"status", "diff", "log", "blame", "show", "rev-parse",
             "ls-files", "branch"}  # bare `branch` lists; flags checked below
_GIT_BUILD = {"add", "commit", "checkout", "switch", "restore", "stash",
              "merge", "rebase", "init", "rm", "mv"}
_NETWORK_PROGRAMS = {"curl", "wget"}


@dataclass
class AgentLimits:
    max_concurrent_ops: int = 4
    default_deadline_ms: int = 30_000
    max_deadline_ms: int = 60_000
    max_read_bytes: int = 262_144
    max_write_bytes: int = 1_048_576
    max_output_bytes: int = 65_536     # per stream, head+tail
    max_tree_entries: int = 1_000

    def to_dict(self) -> dict:
        return dict(vars(self))


@dataclass
class _Op:
    op_id: str
    method: str
    state: str = "in_progress"
    mutating: bool = False
    category: str = ""
    result: Optional[dict] = None
    error: Optional[dict] = None
    proc: Any = None
    thread: Optional[threading.Thread] = None
    cancel_requested: bool = False
    idempotency_key: Optional[str] = None
    started_at: float = field(default_factory=time.time)


# git global options that redirect the repo or inject config: never
# classified read/build (unclassified => approval required).
_GIT_GLOBAL_REFUSED = frozenset({
    "-c", "--config-env", "--git-dir", "--work-tree", "-C",
    "--exec-path", "--namespace", "--super-prefix",
})
_GIT_GLOBAL_VALUE_OPTS = frozenset({
    "--git-dir", "--work-tree", "--namespace", "--exec-path",
    "--super-prefix", "--config-env", "-C", "-c",
})
_GIT_GLOBAL_FLAGS = frozenset({
    "-p", "--paginate", "-P", "--no-pager", "--bare",
    "--literal-pathspecs", "--glob-pathspecs", "--noglob-pathspecs",
    "--icase-pathspecs", "--no-optional-locks", "--no-replace-objects",
})
# Flags that make a nominally read-only git subcommand write, execute
# helpers, or read outside the repo.
_GIT_READ_REFUSED_FLAGS = frozenset({
    "--output", "--ext-diff", "--textconv", "--no-index",
    "--open-files-in-pager", "-O", "--contents", "--delete", "-d",
    "-D", "--move", "--copy",
    "--edit-description", "--set-upstream-to",
    "--unset-upstream", "--track", "--no-track", "--force",
    "--create-reflog", "--recurse-submodules",
})


def _classify_git(args: list) -> Optional[str]:
    """Category for a git argv (args after ``git``), or None.

    Global options are parsed so ``git -c k=v log`` / ``git
    --git-dir=<outside> log`` cannot masquerade as plain reads, and
    mutating/output flags demote read subcommands to unclassified.
    """
    i = 0
    sub = None
    while i < len(args):
        arg = args[i]
        if not isinstance(arg, str):
            return None
        if not arg.startswith("-"):
            sub = arg
            i += 1
            break
        name = arg.split("=", 1)[0]
        if name in _GIT_GLOBAL_REFUSED or \
                (arg.startswith(("-c", "-C")) and len(arg) > 2):
            # Config injection / repo redirection.  push stays
            # sensitive (approval-gated) rather than unclassified.
            rest = [a for a in args[i:] if not a.startswith("-")]
            return "sensitive" if rest and rest[-1] == "push" else None
        if name in _GIT_GLOBAL_VALUE_OPTS:
            i += 1 if "=" in arg else 2
            continue
        if name in _GIT_GLOBAL_FLAGS:
            i += 1
            continue
        return None  # unknown global option: fail closed
    if sub is None:
        return None
    if sub == "push":
        return "sensitive"
    rest = args[i:]
    if sub in _GIT_READ:
        for arg in rest:
            if not isinstance(arg, str):
                return None
            name = arg.split("=", 1)[0]
            if name in _GIT_READ_REFUSED_FLAGS or \
                    (arg.startswith("--delete") or
                     arg.startswith("--output") or
                     arg.startswith("--set-upstream")):
                return None
            # Combined short flags, e.g. branch -Df, log -O<cmd>.
            if arg.startswith("-O") and len(arg) > 1:
                return None  # grep --open-files-in-pager=<cmd>
            if re.fullmatch(r"-[A-Za-z]+", arg) and sub == "branch" \
                    and any(f in arg[1:] for f in "dDmMcCfu"):
                return None
            # rev:absolute-path / pathspec magic reads outside the repo.
            if re.match(r"^[^:\s]+:/", arg) or arg.startswith(":/") \
                    or arg.startswith(":("):
                return None
        return "read"
    if sub in _GIT_BUILD:
        return "build"
    return None


def classify_program(argv: list) -> tuple:
    """Return (program, category); category None = unclassified.

    Categories: read | build | test | network | sensitive | None.
    git is classified by subcommand; push is sensitive (never plain-allowed).
    """
    if not argv or not isinstance(argv[0], str) or not argv[0]:
        raise ComputeError("SCHEMA_INVALID", "argv must be a non-empty list")
    program = os.path.basename(argv[0]).lower()
    if program.endswith(".exe"):
        program = program[:-4]
    if re.fullmatch(r"python3(\.\d+)?", program):
        program = "python3"
    if program in _NETWORK_PROGRAMS:
        return program, "network"
    if program == "git":
        return program, _classify_git(argv[1:])
    return program, PROGRAM_CATEGORIES.get(program)


# ----------------------------------------------------------------------
# Declared-command classification for non-VM tiers (E10).  Harmonised
# with nova.coding.runners.Runners.run_declared (allowlisted programs,
# no shell metacharacters in argv[0], no env-assignment tricks, no
# inline-code flags, no git bypass subcommands); implemented here
# because the runners' checks are bound to a Runners instance and
# raise CodingError, and the compute layer must not depend on the
# coding loop.  Keep the two rule sets in sync.
# ----------------------------------------------------------------------

# Modules that install code / bootstrap servers via ``python -m``.
_PYTHON_FORBIDDEN_MODULES = frozenset({
    "pip", "ensurepip", "venv", "virtualenv", "zipapp", "compileall",
    "http.server", "webbrowser", "antigravity",
})
# git subcommands that must go through GitOps guards, not proc.exec.
_GIT_DECLARED_FORBIDDEN = frozenset({
    "push", "config", "clean", "reset", "checkout", "switch", "restore",
})
# git flags that execute a helper command / use an ext transport.
_GIT_EXEC_FLAGS = ("--upload-pack", "--receive-pack", "--exec")
# curl/wget flags that write files, read config, or upload local data.
_NETWORK_WRITE_FLAGS = frozenset({
    "-o", "-O", "--output", "--output-document", "-K", "--config",
    "-T", "--upload-file", "--post-file", "--post-data", "-d",
    "--data", "--data-binary", "-F", "--form",
})


def _outside_jail_arg(arg: str) -> bool:
    """True if an arg names a path outside the workspace jail."""
    value = arg.split("=", 1)[-1] if "=" in arg else arg
    if os.path.isabs(value) or re.match(r"^[A-Za-z]:[\\/]", value) \
            or value.startswith("\\\\") or value.startswith("~/"):
        return True
    return ".." in re.split(r"[/\\]", value)


def _python_declared_violation(args: list) -> Optional[str]:
    """Inline-code / installer-module check (mirrors runners)."""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            # Script path follows; it must stay inside the jail.
            if i + 1 < len(args) and _outside_jail_arg(args[i + 1]):
                return "python script path is outside the workspace jail"
            return None
        if arg == "-":
            return "python reading a script from stdin is inline code"
        if not arg.startswith("-"):
            if _outside_jail_arg(arg):
                return "python script path is outside the workspace jail"
            return None  # script inside jail; rest is script argv
        if arg.startswith("--"):
            return None  # long interpreter flags carry no inline code
        cluster = arg[1:]
        j = 0
        while j < len(cluster):
            flag = cluster[j]
            if flag == "c":
                return "python -c inline code is not a declared command"
            if flag == "i":
                return "python -i interactive mode is not a declared command"
            if flag == "m":
                module = cluster[j + 1:]
                if not module and i + 1 < len(args):
                    module = args[i + 1]
                root = module.split(".")[0]
                if root in _PYTHON_FORBIDDEN_MODULES \
                        or module in _PYTHON_FORBIDDEN_MODULES:
                    return (f"python -m {module} must go through the "
                            "dependency gate, not proc.exec")
                # Module argv follows; path args must stay in the jail
                # for the test runner (it executes what it collects).
                if root == "pytest":
                    return _pytest_declared_violation(args[i + 2:])
                return None
            if flag in "WX":
                # -W/-X consume the rest of the cluster, or the next
                # argv element if the cluster ends here -- otherwise
                # ``python -X dev -c code`` would hide the -c behind
                # the -X value.
                if j == len(cluster) - 1:
                    i += 1
                j = len(cluster)
                break
            j += 1
        i += 1
    return None


def _pytest_declared_violation(args: list) -> Optional[str]:
    for idx, arg in enumerate(args):
        name = arg.split("=", 1)[0]
        if name in ("-o", "--override-ini", "--pythonpath") \
                or (arg.startswith("-o") and len(arg) > 2):
            return f"pytest {name} can inject code/config"
        if arg.startswith("-p") and len(arg) > 2 \
                and not arg[2:].startswith("no:"):
            return "pytest -p loads an arbitrary plugin module"
        if arg == "-p" and not (idx + 1 < len(args)
                                and args[idx + 1].startswith("no:")):
            return "pytest -p loads an arbitrary plugin module"
        if _outside_jail_arg(arg):
            return "pytest path is outside the workspace jail"
    return None


def declared_command_violation(argv: list) -> Optional[str]:
    """Reason ``argv`` is not a declared command, or None if it is.

    Applied to proc.exec on non-VM tiers only; VM tiers keep the
    existing category classification unchanged.  A violation is not
    a hard ban on local tiers: it escalates to a single-use step-up
    approval token (proot excepted -- always denied there).
    """
    if not argv or not isinstance(argv[0], str) or not argv[0]:
        return "argv must be a non-empty list"
    raw_program = argv[0]
    if re.search(r"[;&|<>$`\\\n\r*?~(){}!#]", raw_program) \
            or "=" in raw_program:
        return (f"program {raw_program!r} contains shell metacharacters "
                "or an env-assignment")
    if "/" in raw_program:
        # A path-qualified program can masquerade as an allowlisted
        # name (e.g. a workspace-planted ./python3); declared
        # commands name the program and let PATH resolve it.
        return (f"path-qualified program {raw_program!r} is not a "
                "declared command")
    program, _category = classify_program(argv)
    args = argv[1:]
    if program in ("python", "python3"):
        if args and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", args[0]):
            return f"env-assignment style argument {args[0]!r}"
        return _python_declared_violation(args)
    if program == "pytest":
        return _pytest_declared_violation(args)
    if program == "git":
        # _classify_git already demotes -c/--git-dir/etc. to
        # unclassified; on non-VM tiers name it as a violation so
        # the refusal is explicit and tier-labelled.
        for arg in args:
            if not arg.startswith("-"):
                break
            name = arg.split("=", 1)[0]
            if name in _GIT_GLOBAL_REFUSED or \
                    (arg.startswith(("-c", "-C")) and len(arg) > 2):
                return (f"git global option {name} is config injection / "
                        "jail redirection")
        sub = next((a for a in args if not a.startswith("-")), None)
        if sub in _GIT_DECLARED_FORBIDDEN:
            return f"git {sub} must go through GitOps, not proc.exec"
        for arg in args:
            name = arg.split("=", 1)[0]
            if name in _GIT_EXEC_FLAGS or arg.startswith("ext::"):
                return f"git {name} executes a helper command"
        return None
    if program in _NETWORK_PROGRAMS:
        for arg in args:
            name = arg.split("=", 1)[0]
            if name in _NETWORK_WRITE_FLAGS or (
                    len(arg) > 2 and arg[:2] in ("-o", "-O", "-K", "-T")):
                return (f"{program} {name} writes/uploads "
                        "files; not a declared read")
        return None
    return None


def scrub_env(base: Optional[dict] = None) -> dict:
    """Child env with secrets and proxy credentials removed (C.13.3/4)."""
    env = {k: v for k, v in (base if base is not None else os.environ).items()
           if not is_secret_env(k, v)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NOVA_AGENT"] = "1"
    return env


def _truncate_head_tail(text: str, cap: int) -> tuple:
    raw = text.encode("utf-8", "replace")
    if len(raw) <= cap:
        return text, False
    head = cap // 2
    tail = cap - head
    marker = f"\n...[truncated {len(raw) - cap} bytes]...\n"
    out = (raw[:head].decode("utf-8", "replace") + marker
           + raw[-tail:].decode("utf-8", "replace"))
    return out, True


class _BoundedBuffer:
    """Keeps head+tail of a stream without buffering it unboundedly (C.7)."""

    def __init__(self, cap: int) -> None:
        self.cap = max(cap, 64)
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0
        self._lock = threading.Lock()

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            self.total += len(chunk)
            half = self.cap // 2
            if len(self.head) < half:
                take = min(half - len(self.head), len(chunk))
                self.head += chunk[:take]
                chunk = chunk[take:]
            if chunk:
                self.tail += chunk
                overflow = len(self.tail) - (self.cap - half)
                if overflow > 0:
                    del self.tail[:overflow]

    def text(self) -> tuple:
        with self._lock:
            truncated = self.total > self.cap
            if not truncated:
                return bytes(self.head + self.tail).decode(
                    "utf-8", "replace"), False
            marker = f"\n...[truncated {self.total - self.cap} bytes]...\n"
            return (bytes(self.head).decode("utf-8", "replace") + marker
                    + bytes(self.tail).decode("utf-8", "replace")), True


class Agent:
    """One workspace, one session guard, hash-chained audit (C.11)."""

    def __init__(self, workspace_root, token: str,
                 capabilities: Optional[Capabilities] = None,
                 limits: Optional[AgentLimits] = None,
                 egress_allowlist=(), shell_enabled: bool = False,
                 tier: IsolationTier = IsolationTier.NONE,
                 grant: Optional[SessionGrant] = None,
                 approval_secret: Optional[str] = None,
                 workspace_id: str = "default",
                 audit_path=None,
                 backend_kind: BackendKind = BackendKind.LOCAL_AGENT,
                 host_os: str = "linux",
                 protocol_versions=(PROTOCOL_VERSION,)) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.tier = IsolationTier(tier)
        self.shell_enabled = bool(shell_enabled)
        self.limits = limits or AgentLimits()
        self.egress_allowlist = tuple(h.lower() for h in egress_allowlist)
        self.workspace_id = workspace_id
        self.protocol_versions = tuple(protocol_versions)
        self.guard = SessionGuard(token, grant=grant,
                                  approval_secret=approval_secret)
        self._capabilities = capabilities or Capabilities(
            backend_kind=backend_kind, isolation_tier=self.tier,
            methods=tuple(METHOD_CATALOG),
            features=("argv-exec", "idempotency", "audit-hash-chain"),
            limits=self.limits.to_dict(), host_os=host_os,
            protocol_versions=self.protocol_versions)
        self._authenticated = False
        self._started_at = time.time()
        self._ops: dict = {}
        self._ops_lock = threading.Lock()
        self._semaphore = threading.BoundedSemaphore(
            max(1, self.limits.max_concurrent_ops))
        self.audit_log: list = []
        self._audit_lock = threading.Lock()
        self._audit_path = Path(audit_path) if audit_path else None

    # ------------------------------------------------------------------
    # Handshake / capabilities
    # ------------------------------------------------------------------
    def capabilities_dict(self) -> dict:
        caps = self._capabilities.to_dict()
        caps["isolation_tier"] = self.tier.value
        caps["methods"] = [METHOD_CATALOG[name].to_dict()
                           for name in METHOD_CATALOG]
        caps["limits"] = self.limits.to_dict()
        caps["shell_enabled"] = self.shell_enabled
        caps["egress_allowlist"] = list(self.egress_allowlist)
        caps["workspace_id"] = self.workspace_id
        if self.tier not in VM_TIERS:
            caps["disclosure"] = (PROOT_DISCLOSURE
                                  if self.tier is IsolationTier.PROOT
                                  else _non_vm_disclosure(self.tier))
        return caps

    def handle_hello(self, msg: dict) -> dict:
        """Verify token + negotiate version; returns hello_ack (C.4).

        Raises ComputeError(AUTH_FAILED | VERSION_MISMATCH); failures are
        audited with the same fidelity as successes (C.11).
        """
        try:
            if not isinstance(msg, dict) or msg.get("kind") != "hello":
                raise ComputeError("SCHEMA_INVALID", "expected hello")
            self.guard.authenticate(msg.get("token"))
            selected = negotiate_version(msg.get("protocol_versions"),
                                         self.protocol_versions)
        except ComputeError as exc:
            self._audit(method="hello", params={}, decision="denied",
                        outcome="error", error_code=exc.code)
            raise
        grant = SessionGrant.from_dict(msg.get("session_grant"))
        # Intersect, never replace: hello can only narrow the
        # agent-configured grant.
        self.guard.add_session_grant(grant)
        self._authenticated = True
        ack = {"kind": "hello_ack", "protocol_version": selected,
               "agent_version": AGENT_VERSION,
               "backend_type": self._capabilities.backend_kind.value,
               "isolation_tier": self.tier.value,
               "tool_catalog_version":
                   self._capabilities.tool_catalog_version,
               "capabilities": self.capabilities_dict(),
               "limits": self.limits.to_dict(),
               "session_epoch": self.guard.session_epoch,
               "nonce_echo": msg.get("nonce"),
               "grant_id": self.guard.grant_id}
        if self.tier not in VM_TIERS:
            ack["disclosure"] = (PROOT_DISCLOSURE
                                 if self.tier is IsolationTier.PROOT
                                 else _non_vm_disclosure(self.tier))
        self._audit(method="hello", params={}, decision="allowed",
                    outcome="ok")
        return ack

    def authenticate(self, token: str) -> None:
        self.guard.authenticate(token)
        self._authenticated = True

    # ------------------------------------------------------------------
    # Audit (append-only, hash-chained, params_hash only)
    # ------------------------------------------------------------------
    def _audit(self, method: str, params: dict, decision: str, outcome: str,
               request_id=None, job_id=None, op_id=None, error_code=None,
               exit_status=None) -> dict:
        with self._audit_lock:
            prev = self.audit_log[-1]["hash"] if self.audit_log else "0" * 64
            record = {
                "ts": time.time(), "side": "agent",
                "session_epoch": self.guard.session_epoch,
                "job_id": job_id, "op_id": op_id, "request_id": request_id,
                "method": method,
                "risk_class": METHOD_CATALOG[method].risk_class
                if method in METHOD_CATALOG else None,
                "params_hash": params_hash(params),
                "decision": decision, "outcome": outcome,
                "error_code": error_code, "exit_status": exit_status,
                "prev_hash": prev,
            }
            blob = json.dumps(record, sort_keys=True).encode("utf-8")
            record["hash"] = hashlib.sha256(
                prev.encode("ascii") + blob).hexdigest()
            self.audit_log.append(record)
            if self._audit_path is not None:
                self._audit_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._audit_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, sort_keys=True) + "\n")
            return record

    # ------------------------------------------------------------------
    # Egress (default-deny allowlist; exact or *.suffix)
    # ------------------------------------------------------------------
    def egress_allowed(self, host: str) -> bool:
        host = (host or "").strip().lower().split(":")[0]
        if not host:
            return False
        for entry in self.egress_allowlist:
            if entry.startswith("*."):
                if host == entry[2:] or host.endswith(entry[1:]):
                    return True
            elif host == entry:
                return True
        return False

    # ------------------------------------------------------------------
    # Path jail (C.13.1): resolved-path check, symlink escapes denied
    # ------------------------------------------------------------------
    def _resolve(self, rel: Any) -> Path:
        if not isinstance(rel, str) or not rel or "\x00" in rel:
            raise ComputeError("SCHEMA_INVALID", "path must be a non-empty string")
        if os.path.isabs(rel) or re.match(r"^[A-Za-z]:[\\/]", rel) \
                or rel.startswith("\\\\"):
            raise ComputeError("POLICY_DENIED",
                               "absolute paths are outside the jail")
        if ".." in re.split(r"[/\\]", rel):
            # Reject .. outright, both separators, even if it would resolve
            # back inside (Windows-host agents treat \ as a separator).
            raise ComputeError("POLICY_DENIED",
                               "'..' path components are outside the jail")
        candidate = (self.workspace_root / rel).resolve()
        root = str(self.workspace_root)
        if os.path.commonpath([root, str(candidate)]) != root:
            raise ComputeError("POLICY_DENIED",
                               f"path {rel!r} escapes the workspace jail")
        return candidate

    def _rel(self, path: Path) -> str:
        return str(path.relative_to(self.workspace_root)) or "."

    # ------------------------------------------------------------------
    # Main dispatch
    # ------------------------------------------------------------------
    def handle(self, envelope: dict, auth_token: Optional[str] = None) -> dict:
        """Dispatch one request envelope; always returns a response envelope."""
        request = envelope if isinstance(envelope, dict) else {}
        method = request.get("method") or "unknown"
        params = request.get("params") if isinstance(
            request.get("params"), dict) else {}
        deadline = self._clamp_deadline(request.get("deadline_ms"))
        try:
            validate_envelope(envelope, expect_kind="request")
            if auth_token is not None:
                self.guard.authenticate(auth_token)
                self._authenticated = True
            elif not self._authenticated:
                raise ComputeError("AUTH_FAILED",
                                   "session not authenticated (hello first)")
            self.guard.check_seq(request.get("seq"))
            self.guard.check_grant(
                method, job_id=request.get("job_id"),
                workspace_id=params.get("workspace_id", self.workspace_id),
                quota_class=request.get("quota_class") or "read")
            recorded = self.guard.check_idempotency(
                request.get("idempotency_key"), method, params)
            if recorded is not None:
                self._audit(method, params, "allowed", "idempotent_replay",
                            request.get("request_id"), request.get("job_id"),
                            request.get("op_id"))
                replay = dict(recorded)
                replay["request_id"] = request.get("request_id")
                replay["seq"] = request.get("seq")
                replay["idempotent_replay"] = True
                return replay
            # Tier gates run before approval consumption so a doomed request
            # never burns a single-use token.
            self._tier_gate(method, params)
            self.guard.require_approval_if_sensitive(
                method, request.get("approval_token"),
                job_id=request.get("job_id"))
            result = self._dispatch(method, params, request, deadline)
        except ComputeError as exc:
            self._audit(method if isinstance(method, str) else "unknown",
                        params, "denied", "error",
                        request.get("request_id"), request.get("job_id"),
                        request.get("op_id"), error_code=exc.code)
            return build_response(request, error=exc.to_dict(),
                                  deadline_ms=deadline)
        except Exception as exc:  # agent bug: preserve evidence, fail closed
            err = ComputeError("INTERNAL", f"{type(exc).__name__}: {exc}")
            self._audit(method, params, "denied", "error",
                        request.get("request_id"), request.get("job_id"),
                        request.get("op_id"), error_code=err.code)
            return build_response(request, error=err.to_dict(),
                                  deadline_ms=deadline)
        response = build_response(request, result=result,
                                  deadline_ms=deadline)
        # Record only committed outcomes: a pre-effect denial must not block
        # a corrected retry under the same key.
        self.guard.record_idempotency(request.get("idempotency_key"),
                                      method, params, response)
        self._audit(method, params, "allowed",
                    str(result.get("state", "ok")) if isinstance(result, dict)
                    else "ok",
                    request.get("request_id"), request.get("job_id"),
                    request.get("op_id"),
                    exit_status=result.get("exit_code")
                    if isinstance(result, dict) else None)
        return response

    def _clamp_deadline(self, requested: Any) -> int:
        if not isinstance(requested, int) or isinstance(requested, bool) \
                or requested <= 0:
            requested = self.limits.default_deadline_ms
        return min(requested, self.limits.max_deadline_ms)

    @property
    def _is_vm_tier(self) -> bool:
        return self.tier in VM_TIERS

    def _tier_gate(self, method: str, params: dict) -> None:
        if self.tier is IsolationTier.PROOT and method in (
                "shell.exec", "fs.delete"):
            raise ComputeError(
                "POLICY_DENIED",
                f"{method} always denied on isolation_tier=proot "
                "(not a security boundary; no step-up override)")
        if method == "shell.exec" and not self.shell_enabled:
            # Policy denial before approval consumption: a disabled
            # shell is denied outright, approval or not.  On non-VM
            # tiers an enabled shell still needs the sensitive-method
            # single-use approval token (step-up) checked in handle().
            raise ComputeError(
                "POLICY_DENIED",
                "shell.exec disabled by agent policy on "
                f"isolation_tier={self.tier.value}")

    def _dispatch(self, method: str, params: dict, request: dict,
                  deadline_ms: int) -> dict:
        handler = {
            "health.ping": lambda: {"pong": True, "agent_version":
                                    AGENT_VERSION, "tier": self.tier.value},
            "health.status": self._health_status,
            "capabilities.get": lambda: {"capabilities":
                                         self.capabilities_dict()},
            "fs.tree": lambda: self._fs_tree(params),
            "fs.read": lambda: self._fs_read(params),
            "fs.write": lambda: self._fs_write(params),
            "fs.delete": lambda: self._fs_delete(params),
            "proc.exec": lambda: self._exec(params, request, deadline_ms,
                                            shell=False),
            "shell.exec": lambda: self._exec(params, request, deadline_ms,
                                             shell=True),
            "op.cancel": lambda: self._op_cancel(params),
            "op.status": lambda: self._op_status(params),
            "op.reconcile": lambda: self._op_reconcile(params),
            "metrics.get": self._metrics,
        }.get(method)
        if handler is None:  # unreachable: catalog checked in validate
            raise ComputeError("METHOD_NOT_SUPPORTED", method)
        return handler()

    # ------------------------------------------------------------------
    # health / metrics
    # ------------------------------------------------------------------
    def _health_status(self) -> dict:
        with self._ops_lock:
            running = sum(1 for op in self._ops.values()
                          if op.state == "in_progress")
        status = {"status": "ok", "agent_version": AGENT_VERSION,
                  "uptime_s": round(time.time() - self._started_at, 3),
                  "tier": self.tier.value, "running_ops": running,
                  "workspace_id": self.workspace_id,
                  "shell_enabled": self.shell_enabled}
        if self.tier not in VM_TIERS:
            status["disclosure"] = (PROOT_DISCLOSURE
                                    if self.tier is IsolationTier.PROOT
                                    else _non_vm_disclosure(self.tier))
        return status

    def _metrics(self) -> dict:
        with self._ops_lock:
            by_state: dict = {}
            for op in self._ops.values():
                by_state[op.state] = by_state.get(op.state, 0) + 1
        return {"ops_by_state": by_state, "audit_records": len(self.audit_log),
                "uptime_s": round(time.time() - self._started_at, 3),
                "limits": self.limits.to_dict()}

    # ------------------------------------------------------------------
    # fs.* (jailed)
    # ------------------------------------------------------------------
    def _fs_tree(self, params: dict) -> dict:
        root = self._resolve(params.get("path", "."))
        if not root.exists():
            raise ComputeError("NOT_FOUND", f"no such path {params.get('path')!r}")
        if not root.is_dir():
            raise ComputeError("SCHEMA_INVALID", "fs.tree path is not a directory")
        max_depth = min(int(params.get("max_depth", 4)), 10)
        entries: list = []
        truncated = False

        def walk(directory: Path, depth: int) -> None:
            nonlocal truncated
            for child in sorted(directory.iterdir(), key=lambda p: p.name):
                if len(entries) >= self.limits.max_tree_entries:
                    truncated = True
                    return
                if child.is_symlink():
                    kind = "symlink"
                elif child.is_dir():
                    kind = "dir"
                else:
                    kind = "file"
                entries.append({
                    "path": self._rel(child), "type": kind,
                    "size": child.stat().st_size if kind == "file" else None})
                if kind == "dir" and depth < max_depth:
                    walk(child, depth + 1)

        walk(root, 1)
        return {"path": self._rel(root), "entries": entries,
                "truncated": truncated}

    def _fs_read(self, params: dict) -> dict:
        path = self._resolve(params.get("path"))
        if not path.exists():
            raise ComputeError("NOT_FOUND", f"no such file {params.get('path')!r}")
        if path.is_dir():
            raise ComputeError("SCHEMA_INVALID", "fs.read path is a directory")
        offset = max(0, int(params.get("offset", 0)))
        cap = min(int(params.get("max_bytes", self.limits.max_read_bytes)),
                  self.limits.max_read_bytes)
        if cap <= 0:
            raise ComputeError("SCHEMA_INVALID", "max_bytes must be positive")
        size = path.stat().st_size
        with open(path, "rb") as fh:
            fh.seek(offset)
            raw = fh.read(cap)
        truncated = offset + len(raw) < size
        return {"path": self._rel(path), "content":
                raw.decode("utf-8", "replace"),
                "binary": b"\x00" in raw, "size": size, "offset": offset,
                "bytes_read": len(raw), "truncated": truncated,
                "sha256": hashlib.sha256(raw).hexdigest()}

    def _fs_write(self, params: dict) -> dict:
        path = self._resolve(params.get("path"))
        if path == self.workspace_root:
            raise ComputeError("SCHEMA_INVALID", "cannot write the workspace root")
        content = params.get("content")
        if not isinstance(content, str):
            raise ComputeError("SCHEMA_INVALID", "content must be a string")
        raw = content.encode("utf-8")
        if len(raw) > self.limits.max_write_bytes:
            raise ComputeError("QUOTA_EXCEEDED",
                               f"write of {len(raw)} bytes exceeds cap "
                               f"{self.limits.max_write_bytes}")
        if path.exists() and path.is_dir():
            raise ComputeError("SCHEMA_INVALID", "fs.write path is a directory")
        parent = path.parent
        if params.get("create_parents", True):
            parent.mkdir(parents=True, exist_ok=True)
            # Re-check after mkdir: a pre-existing symlink parent was already
            # caught by _resolve; this guards the created chain.
            self._resolve(self._rel(parent) if parent != self.workspace_root
                          else ".")
        elif not parent.is_dir():
            raise ComputeError("NOT_FOUND", "parent directory does not exist")
        tmp = parent / f".nova-tmp-{uuid.uuid4().hex}"
        try:
            with open(tmp, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)  # atomic within the same directory
        finally:
            if tmp.exists():
                tmp.unlink()
        return {"path": self._rel(path), "bytes_written": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()}

    def _fs_delete(self, params: dict) -> dict:
        path = self._resolve(params.get("path"))
        if path == self.workspace_root:
            raise ComputeError("POLICY_DENIED", "cannot delete the workspace root")
        if not path.exists() and not path.is_symlink():
            raise ComputeError("NOT_FOUND", f"no such path {params.get('path')!r}")
        if path.is_dir() and not path.is_symlink():
            if params.get("recursive"):
                import shutil
                shutil.rmtree(path)
            else:
                try:
                    path.rmdir()
                except OSError:
                    raise ComputeError(
                        "SCHEMA_INVALID",
                        "directory not empty; pass recursive=true")
        else:
            path.unlink()
        return {"path": params.get("path"), "deleted": True}

    # ------------------------------------------------------------------
    # proc.exec / shell.exec
    # ------------------------------------------------------------------
    def _exec(self, params: dict, request: dict, deadline_ms: int,
              shell: bool) -> dict:
        if shell:
            if not self.shell_enabled:
                raise ComputeError("POLICY_DENIED",
                                   "shell.exec disabled by agent policy")
            command = params.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ComputeError("SCHEMA_INVALID",
                                   "shell.exec requires a command string")
            argv, category = [command], "sensitive"
        else:
            argv = params.get("argv")
            if not isinstance(argv, list) or not argv or not all(
                    isinstance(a, str) for a in argv):
                raise ComputeError("SCHEMA_INVALID",
                                   "proc.exec requires argv: list[str]")
            program, category = classify_program(argv)
            category = self._classify_gate(program, category, argv, request)
        cwd = self._resolve(params.get("cwd", "."))
        if not cwd.is_dir():
            raise ComputeError("SCHEMA_INVALID", "cwd is not a directory")
        if not self._semaphore.acquire(blocking=False):
            raise ComputeError("QUOTA_EXCEEDED",
                               "max_concurrent_ops reached")
        op = _Op(op_id=request.get("op_id") or uuid.uuid4().hex,
                 method="shell.exec" if shell else "proc.exec",
                 mutating=category != "read", category=category or "",
                 idempotency_key=request.get("idempotency_key"))
        with self._ops_lock:
            self._ops[op.op_id] = op
        thread = threading.Thread(
            target=self._run_op, args=(op, argv, cwd, deadline_ms, shell),
            daemon=True, name=f"nova-op-{op.op_id[:8]}")
        op.thread = thread
        thread.start()
        if params.get("async"):
            return {"op_id": op.op_id, "state": "in_progress",
                    "category": category}
        thread.join()
        return dict(op.result or {"op_id": op.op_id, "state": op.state})

    def _step_up(self, request: dict, reason: str) -> None:
        """Consume a single-use step-up approval token, tier-labelled.

        Raises APPROVAL_REQUIRED/APPROVAL_EXPIRED (fail closed, incl.
        when no approval secret is configured) if the token is
        absent, invalid, expired, wrong-scope, or already used.
        """
        try:
            self.guard.check_approval("proc.exec",
                                      request.get("approval_token"),
                                      job_id=request.get("job_id"))
        except ComputeError as exc:
            raise ComputeError(
                exc.code,
                f"isolation_tier={self.tier.value}: {reason}; explicit "
                f"single-use step-up approval required ({exc.detail})",
                retryable=exc.retryable) from None

    def _classify_gate(self, program: str, category: Optional[str],
                       argv: list, request: dict) -> str:
        """Category + (non-VM) declared-command gate for proc.exec.

        VM tiers: unchanged category behaviour.  Non-VM tiers: a
        declared-command violation (inline code, installer module,
        git -c bypass, shell-metachar program, ...) escalates to a
        single-use step-up approval token -- except proot, where it
        is always denied.  The token is consumed exactly once even
        when the program is also unclassified/sensitive.
        """
        violation = (None if self._is_vm_tier
                     else declared_command_violation(argv))
        if violation is not None and self.tier is IsolationTier.PROOT:
            raise ComputeError(
                "POLICY_DENIED",
                f"isolation_tier=proot: {violation}; always denied on "
                "proot (not a security boundary; no step-up override)")
        if category == "network":
            # Egress first: a doomed request must not burn the
            # single-use step-up token.
            host = self._extract_host(argv)
            if host is None or not self.egress_allowed(host):
                raise ComputeError(
                    "POLICY_DENIED",
                    f"egress to {host!r} not in allowlist (default-deny) "
                    f"on isolation_tier={self.tier.value}")
            if violation is not None:
                self._step_up(request, violation)
                return "network-approved"
            return category
        if category in ("read", "build", "test"):
            if violation is not None:
                self._step_up(request, violation)
                return f"{category}-approved"
            return category
        # unclassified or sensitive (e.g. git push)
        if self.tier is IsolationTier.PROOT:
            raise ComputeError(
                "POLICY_DENIED",
                f"isolation_tier=proot: unclassified program {program!r} "
                "always denied on proot")
        reason = violation or (
            f"unclassified/sensitive program {program!r}")
        self._step_up(request, reason)
        return category or "unclassified-approved"

    @staticmethod
    def _extract_host(argv: list) -> Optional[str]:
        for arg in argv[1:]:
            match = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://([^/@:]+)", arg)
            if match:
                return match.group(1).lower()
        return None

    def _run_op(self, op: _Op, argv: list, cwd: Path, deadline_ms: int,
                shell: bool) -> None:
        started = time.monotonic()
        stdout_buf = _BoundedBuffer(self.limits.max_output_bytes)
        stderr_buf = _BoundedBuffer(self.limits.max_output_bytes)
        exit_code = None
        state = "failed"
        detail = ""
        try:
            env = scrub_env()
            if not self._is_vm_tier:
                # Env-borne code/config injection must not bypass the
                # declared-command gate (e.g. GIT_CONFIG_* is git -c
                # by another name; PYTHONSTARTUP/PYTHONPATH inject
                # interpreter code; LD_PRELOAD injects native code).
                for key in list(env):
                    if key.startswith(("GIT_CONFIG", "DYLD_")) or key in (
                            "PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME",
                            "LD_PRELOAD", "LD_LIBRARY_PATH", "NODE_OPTIONS",
                            "GIT_DIR", "GIT_WORK_TREE", "GIT_EXEC_PATH",
                            "GIT_TEMPLATE_DIR", "GIT_SSH", "GIT_SSH_COMMAND",
                            "GIT_EXTERNAL_DIFF", "GIT_PAGER", "PAGER"):
                        del env[key]
            popen_kw: dict = dict(cwd=str(cwd), env=env,
                                  stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, shell=shell)
            if os.name == "posix":
                popen_kw["start_new_session"] = True  # own process group
            try:
                proc = subprocess.Popen(argv[0] if shell else argv, **popen_kw)
            except FileNotFoundError:
                detail = f"program not found: {argv[0]}"
                proc = None
            if proc is not None:
                op.proc = proc
                if op.cancel_requested:
                    self._kill_group(proc)
                readers = [
                    threading.Thread(target=self._pump,
                                     args=(proc.stdout, stdout_buf),
                                     daemon=True),
                    threading.Thread(target=self._pump,
                                     args=(proc.stderr, stderr_buf),
                                     daemon=True)]
                for reader in readers:
                    reader.start()
                try:
                    exit_code = proc.wait(timeout=deadline_ms / 1000.0)
                    state = "succeeded" if exit_code == 0 else "failed"
                except subprocess.TimeoutExpired:
                    self._kill_group(proc)
                    exit_code = proc.wait()
                    state = "timed_out"
                for reader in readers:
                    reader.join(timeout=1.0)
                if op.cancel_requested:
                    state = ("cancelled_clean" if not op.mutating else
                             "interrupted_effect_may_have_occurred")
        except Exception as exc:  # never let the op thread die silently
            detail = f"{type(exc).__name__}: {exc}"
            state = "failed"
        finally:
            self._semaphore.release()
        stdout, out_trunc = stdout_buf.text()
        stderr, err_trunc = stderr_buf.text()
        op.state = state
        op.result = {
            "op_id": op.op_id, "state": state, "exit_code": exit_code,
            "stdout": stdout, "stderr": stderr,
            "stdout_truncated": out_trunc, "stderr_truncated": err_trunc,
            "truncated": out_trunc or err_trunc,
            "stdout_bytes": stdout_buf.total,
            "stderr_bytes": stderr_buf.total,
            "category": op.category, "detail": detail,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "deadline_ms": deadline_ms,
        }

    @staticmethod
    def _pump(stream, buffer: _BoundedBuffer) -> None:
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    return
                buffer.feed(chunk)
        except (OSError, ValueError):
            return

    @staticmethod
    def _kill_group(proc) -> None:
        """SIGTERM the whole group, bounded grace, then SIGKILL (C.8)."""
        if proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=0.5)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # op.cancel / status / reconcile / emergency stop (C.8)
    # ------------------------------------------------------------------
    def _get_op(self, op_id: Any) -> _Op:
        with self._ops_lock:
            op = self._ops.get(op_id)
        if op is None:
            raise ComputeError("NOT_FOUND", f"unknown op_id {op_id!r}")
        return op

    def _cancel_op(self, op: _Op) -> str:
        if op.state != "in_progress":
            return op.state  # cancellation is idempotent
        op.cancel_requested = True
        # The op thread may not have spawned the process yet; _run_op also
        # checks cancel_requested right after Popen.
        for _ in range(50):
            if op.proc is not None or op.state != "in_progress":
                break
            time.sleep(0.01)
        if op.proc is not None:
            self._kill_group(op.proc)
        if op.thread is not None:
            op.thread.join(timeout=3.0)
        if op.state == "in_progress":  # thread wedged; report honestly
            op.state = "interrupted_effect_may_have_occurred"
        return op.state

    def _op_cancel(self, params: dict) -> dict:
        op = self._get_op(params.get("op_id") or params.get("target_op_id"))
        return {"op_id": op.op_id, "state": self._cancel_op(op)}

    def _op_status(self, params: dict) -> dict:
        op = self._get_op(params.get("op_id"))
        out = {"op_id": op.op_id, "state": op.state, "method": op.method,
               "category": op.category}
        if op.result is not None:
            out["result"] = op.result
        return out

    def _op_reconcile(self, params: dict) -> dict:
        op = None
        if params.get("op_id"):
            with self._ops_lock:
                op = self._ops.get(params["op_id"])
        elif params.get("idempotency_key"):
            key = params["idempotency_key"]
            with self._ops_lock:
                op = next((o for o in self._ops.values()
                           if o.idempotency_key == key), None)
            if op is None and self.guard.idempotency_record(key) is not None:
                return {"state": "committed",
                        "evidence": {"idempotency_key": key}}
        else:
            raise ComputeError("SCHEMA_INVALID",
                               "op.reconcile requires op_id or idempotency_key")
        if op is None:
            return {"state": "not_seen", "evidence": {}}
        state = {"in_progress": "in_progress", "succeeded": "committed",
                 "failed": "failed", "timed_out": "failed",
                 "policy_denied": "failed",
                 "cancelled_clean": "failed"}.get(op.state, "unknown")
        evidence = {"op_id": op.op_id, "op_state": op.state}
        if op.result:
            evidence["exit_status"] = op.result.get("exit_code")
        return {"state": state, "evidence": evidence}

    def emergency_stop(self) -> dict:
        """Cancel every in-flight op (process-group kill); audited (C.8)."""
        with self._ops_lock:
            running = [op for op in self._ops.values()
                       if op.state == "in_progress"]
        cancelled = [{"op_id": op.op_id, "state": self._cancel_op(op)}
                     for op in running]
        self._audit("op.cancel", {"emergency_stop": True}, "allowed",
                    "emergency_stop")
        return {"cancelled": cancelled}


def verify_audit_chain(records: list) -> bool:
    prev = "0" * 64
    for record in records:
        if record.get("prev_hash") != prev:
            return False
        body = {k: v for k, v in record.items() if k != "hash"}
        blob = json.dumps(body, sort_keys=True).encode("utf-8")
        if hashlib.sha256(prev.encode("ascii") + blob).hexdigest() \
                != record.get("hash"):
            return False
        prev = record["hash"]
    return True


# ----------------------------------------------------------------------
# stdio transport + entry point
# ----------------------------------------------------------------------

def serve_stdio(agent: Agent, stdin=None, stdout=None) -> int:
    """JSON-lines loop: hello first, then request/response per line."""
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply = {"kind": "error", "error": ComputeError(
                "SCHEMA_INVALID", "line is not JSON").to_dict()}
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
            continue
        if isinstance(msg, dict) and msg.get("kind") == "hello":
            try:
                reply = agent.handle_hello(msg)
            except ComputeError as exc:
                reply = {"kind": "error", "error": exc.to_dict()}
        elif isinstance(msg, dict) and msg.get("kind") == "emergency_stop":
            # Authenticated sessions only; kills in-flight process groups.
            if agent._authenticated:
                reply = {"kind": "emergency_stop_ack",
                         **agent.emergency_stop()}
            else:
                reply = {"kind": "error", "error": ComputeError(
                    "AUTH_FAILED", "not authenticated").to_dict()}
        else:
            reply = agent.handle(msg)
        stdout.write(json.dumps(reply) + "\n")
        stdout.flush()
    agent.emergency_stop()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nova-vm-agent")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--token-env", required=True,
                        help="env var holding the session token "
                             "(token itself never goes on argv)")
    parser.add_argument("--shell-enabled", action="store_true")
    # Fail closed: a bare local launch is the local (none) tier, not
    # a VM.  A deployment inside a real VM must say so explicitly
    # (--tier vm / cloud-vm), as SubprocessAgentClient does.
    parser.add_argument("--tier", default=IsolationTier.NONE.value,
                        choices=[t.value for t in IsolationTier])
    parser.add_argument("--egress", action="append", default=[],
                        help="allowlisted egress host (repeatable)")
    parser.add_argument("--audit-path", default=None)
    parser.add_argument("--workspace-id", default="default")
    parser.add_argument(
        "--approval-secret-env", default=None,
        help="env var holding the approval secret (distinct from the "
             "session token); unset = approval-gated ops denied")
    args = parser.parse_args(argv)
    token = os.environ.get(args.token_env)
    if not token:
        print(f"nova-vm-agent: token env var {args.token_env} unset/empty",
              file=sys.stderr)
        return 2
    approval_secret = (os.environ.get(args.approval_secret_env)
                       if args.approval_secret_env else None)
    agent = Agent(args.workspace, token, shell_enabled=args.shell_enabled,
                  approval_secret=approval_secret,
                  tier=IsolationTier(args.tier),
                  egress_allowlist=tuple(args.egress),
                  audit_path=args.audit_path, workspace_id=args.workspace_id)
    return serve_stdio(agent)


if __name__ == "__main__":
    raise SystemExit(main())
