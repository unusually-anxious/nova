"""A1 OS sandbox: bubblewrap backend (Linux) with honest tier labels.

Tiers, strongest first: VM/cloud-VM (hypervisor) > sandbox
(bubblewrap user+mount+pid+ipc+uts+net namespaces, workspace-only
writable bind, system dirs read-only, no network unless explicitly
allowlisted) > container > proot (Termux, NOT a security boundary)
> none (classification gate only).

No silent downgrade: callers choose policy "on" (fail closed when
bubblewrap is unavailable), "auto" (sandbox when available, else
gate-only and *labelled* gate-only), or "off" (gate-only, labelled).
Windows/Termux have no bubblewrap: they report gate/proot honestly;
the VM adapters remain the strong tier there.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

_SYSTEM_DIRS = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc")
_probe_cache: dict = {}


@dataclass
class SandboxResult:
    argv: list
    cwd: str
    env: dict
    tier: str            # "sandbox" | "gate-only"
    egress_mode: str     # "netns-blocked" | "proxy-cooperative" | "unrestricted-gate"
    disclosure: str


def bubblewrap_path() -> Optional[str]:
    if sys.platform != "linux":
        return None
    return shutil.which("bwrap")


def sandbox_available() -> bool:
    """Probe (cached): bwrap exists AND unprivileged namespaces work."""
    key = "available"
    if key in _probe_cache:
        return _probe_cache[key]
    ok = False
    bwrap = bubblewrap_path()
    if bwrap:
        true_bin = shutil.which("true") or "/usr/bin/true"
        try:
            proc = subprocess.run(
                [bwrap, "--unshare-user", "--unshare-net",
                 "--unshare-pid", "--die-with-parent",
                 "--ro-bind", "/usr", "/usr",
                 "--ro-bind", "/lib", "/lib",
                 "--ro-bind", "/lib64", "/lib64",
                 "--tmpfs", "/tmp", true_bin],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10)
            ok = proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    _probe_cache[key] = ok
    return ok


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _dir_bind_forbidden(src: Path, protected) -> bool:
    """A directory bind is refused when it is, or is an ancestor of,
    a protected tree ($HOME, the workspace, or a caller-supplied
    data dir): binding it would expose that whole tree (M2)."""
    return any(src == root or src in root.parents for root in protected)


def _map_program(argv0: str, workspace: Path, protected_paths=()) -> tuple:
    """Return (in-sandbox program path, extra ro-binds, notes).

    Extra binds are minimal (M2): the single program file, or the
    venv interpreter prefix when the program lives in the running
    venv (stdlib/site-packages/shebangs resolve identically). The
    program's parent directory is never bound: a tool at ~/tool or
    ~/.local/bin/foo must not expose all of $HOME / its siblings.
    Directory binds of $HOME, the workspace, a supplied data dir,
    or any ancestor of those are refused (single-file fallback).
    """
    resolved = shutil.which(argv0) if "/" not in argv0 else argv0
    if not resolved:
        return argv0, [], []
    p = Path(resolved)
    real = p.resolve()
    workspace = workspace.resolve()
    try:
        rel = real.relative_to(workspace)
        return "/workspace/" + str(rel), [], []
    except ValueError:
        pass
    protected = [Path.home().resolve(), workspace]
    protected += [Path(x).resolve() for x in protected_paths]
    notes = []
    # Venv interpreter/console script: bind the venv prefix only.
    # Checked on the unresolved path: venv python is usually a
    # symlink into a system dir, and resolving it would lose the venv.
    prefix = Path(sys.prefix)
    if sys.prefix != sys.base_prefix and p != prefix and (
            _within(p, prefix) or _within(real, prefix.resolve())):
        if _dir_bind_forbidden(prefix.resolve(), protected):
            notes.append(
                f"venv prefix bind {prefix} refused (would expose "
                "$HOME/workspace/data dir); single program file only")
        else:
            return str(p), [(str(prefix), str(prefix))], notes
    for d in _SYSTEM_DIRS:
        if _within(p, Path(d)):
            return str(p), [], notes
        if _within(real, Path(d)):
            return str(real), [], notes
    if not p.is_file():
        # Missing/dir program: bind nothing; exec fails honestly.
        return str(p), [], notes
    # Single program file (bind the symlink target at the program's
    # path so the in-sandbox path is a real file, not a dangling link).
    return str(p), [(str(real), str(p))], notes


def wrap_argv(argv: Sequence[str], workspace, cwd, env: dict,
              network: bool = False,
              proxy_url: Optional[str] = None,
              protected_paths=()) -> SandboxResult:
    """Wrap argv in bubblewrap. Caller must check availability."""
    bwrap = bubblewrap_path()
    if not bwrap:
        raise RuntimeError("bubblewrap unavailable")
    workspace = Path(workspace).resolve()
    cwd = Path(cwd).resolve()
    try:
        cwd_rel = cwd.relative_to(workspace)
        sandbox_cwd = "/workspace" + ("/" + str(cwd_rel)
                                       if str(cwd_rel) != "." else "")
    except ValueError:
        sandbox_cwd = "/workspace"
    program, extra_binds, bind_notes = _map_program(
        str(argv[0]), workspace, protected_paths=protected_paths)
    def _translate(arg: str) -> str:
        # Host workspace paths in argv (venv target, git hooks dir,
        # -c core.hooksPath=...) must point at the /workspace bind.
        prefix = str(workspace)
        if arg == prefix:
            return "/workspace"
        if arg.startswith(prefix + "/"):
            return "/workspace" + arg[len(prefix):]
        if "=" + prefix + "/" in arg:
            head, _, tail = arg.partition("=" + prefix + "/")
            return head + "=/workspace/" + tail
        return arg
    inner = [program] + [_translate(str(a)) for a in argv[1:]]

    cmd = [bwrap, "--unshare-user", "--unshare-pid", "--unshare-ipc",
           "--unshare-uts", "--die-with-parent", "--new-session"]
    if not network:
        cmd.append("--unshare-net")
    for d in _SYSTEM_DIRS:
        if os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    # tmpfs /tmp BEFORE extra binds/workspace: a venv or workspace
    # under /tmp must not be hidden by the tmpfs overmount.
    cmd += ["--dev", "/dev", "--tmpfs", "/tmp"]
    for src, dst in extra_binds:
        if os.path.exists(src):
            cmd += ["--ro-bind", src, dst]
    cmd += ["--bind", str(workspace), "/workspace",
            "--chdir", sandbox_cwd, "--clearenv"]
    child_env = dict(env)
    child_env["HOME"] = "/tmp"
    child_env["TMPDIR"] = "/tmp"
    child_env["PATH"] = child_env.get(
        "PATH", "/usr/local/bin:/usr/bin:/bin")
    if network and proxy_url:
        for var in ("http_proxy", "https_proxy", "HTTP_PROXY",
                    "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            child_env[var] = proxy_url
        child_env["NO_PROXY"] = ""
        child_env["no_proxy"] = ""
    for k, v in child_env.items():
        cmd += ["--setenv", k, str(v)]
    cmd += ["--"] + inner
    egress = "proxy-cooperative" if network else "netns-blocked"
    binds_text = ("; extra read-only binds: " + ", ".join(
        src if src == dst else f"{src} -> {dst}"
        for src, dst in extra_binds) if extra_binds
        else "; no extra binds")
    if bind_notes:
        binds_text += "; " + "; ".join(bind_notes)
    disclosure = (
        "isolation_tier=sandbox (bubblewrap namespaces; workspace "
        "writable at /workspace, system read-only, "
        + ("network via allowlist proxy only for proxy-aware tools; "
           "raw sockets are NOT blocked in this mode"
           if network else
           "network namespace isolated: no egress")
        + binds_text + ")")
    return SandboxResult(argv=cmd, cwd=str(workspace), env={},
                         tier="sandbox", egress_mode=egress,
                         disclosure=disclosure)


def gate_only_result(argv, cwd, env) -> SandboxResult:
    return SandboxResult(
        argv=[str(a) for a in argv], cwd=str(cwd), env=dict(env),
        tier="gate-only", egress_mode="unrestricted-gate",
        disclosure=("isolation_tier=gate-only: classification gate, "
                    "NOT a sandbox; command runs as host user with "
                    "host network"))


def apply_policy(policy: str, argv, workspace, cwd, env,
                 network: bool = False,
                 proxy_url: Optional[str] = None,
                 protected_paths=()) -> SandboxResult:
    """policy: on|auto|off. 'on' raises RuntimeError if unavailable.

    protected_paths: extra trees (e.g. the data dir) whose ancestors
    must never be directory-bound into the sandbox (M2); $HOME and
    the workspace are always protected.
    """
    policy = (policy or "auto").lower()
    if policy == "off":
        return gate_only_result(argv, cwd, env)
    if sandbox_available():
        return wrap_argv(argv, workspace, cwd, env, network=network,
                         proxy_url=proxy_url,
                         protected_paths=protected_paths)
    if policy == "on":
        raise RuntimeError(
            "sandbox policy=on but bubblewrap namespaces unavailable "
            f"on this host (platform={sys.platform}); refusing to "
            "run unsandboxed (no silent downgrade)")
    return gate_only_result(argv, cwd, env)


def policy_from_env(default: str = "auto") -> str:
    value = os.environ.get("NOVA_SANDBOX", default).strip().lower()
    return value if value in ("on", "auto", "off") else default
