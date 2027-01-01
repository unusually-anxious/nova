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

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

_SYSTEM_DIRS = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc")
_probe_cache: dict = {}
_python_layout_cache: dict = {}
_PYTHON_NAME = re.compile(r"python(\d+(\.\d+)?)?[a-z]*$", re.IGNORECASE)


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


def _in_system_dirs(path: Path) -> bool:
    return any(_within(path, Path(d)) for d in _SYSTEM_DIRS)


def _is_python_name(name: str) -> bool:
    stem = name[:-4] if name.lower().endswith(".exe") else name
    return bool(_PYTHON_NAME.fullmatch(stem))


def _is_elf(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"\x7fELF"
    except OSError:
        return False


def _shebang_interpreter(path: Path) -> Optional[Path]:
    """Resolve a script's #! interpreter, including /usr/bin/env."""
    try:
        with open(path, "rb") as fh:
            first = fh.readline(256)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    try:
        line = first[2:].decode("utf-8", "replace").strip()
    except Exception:
        return None
    if not line:
        return None
    parts = line.split()
    interp = parts[0]
    if Path(interp).name == "env":
        args = parts[1:]
        if args and args[0] == "-S":
            args = args[1:]
        if not args:
            return None
        found = shutil.which(args[0])
        return Path(found) if found else Path(args[0])
    return Path(interp)


def _python_interpreter_for(program: Path, real: Path) -> Optional[Path]:
    """Return the Python interpreter this program is or resolves to."""
    if _is_python_name(program.name) or _is_python_name(real.name):
        return real if real.is_file() else program
    target = real if real.is_file() else program
    shebang = _shebang_interpreter(target)
    if shebang is None:
        return None
    try:
        shebang_real = shebang.resolve()
    except OSError:
        shebang_real = shebang
    if _is_python_name(shebang.name) or _is_python_name(shebang_real.name):
        return shebang_real if shebang_real.is_file() else shebang
    return None


def _prefix_from_interpreter(interpreter: Path) -> Optional[Path]:
    try:
        real = interpreter.resolve()
    except OSError:
        real = interpreter
    for candidate in (real, interpreter):
        if candidate.parent.name.lower() in ("bin", "scripts"):
            return candidate.parent.parent
    return None


def _query_python_layout(interpreter: Path) -> dict:
    """Ask an ELF interpreter for prefix/lib/stdlib paths (cached)."""
    try:
        key = str(interpreter.resolve())
    except OSError:
        key = str(interpreter)
    if key in _python_layout_cache:
        return _python_layout_cache[key]
    layout: dict = {}
    if interpreter.is_file() and _is_elf(interpreter):
        try:
            proc = subprocess.run(
                [str(interpreter), "-c",
                 "import json,sys,sysconfig;"
                 "print(json.dumps({"
                 "'prefix': sys.prefix,"
                 "'base_prefix': sys.base_prefix,"
                 "'exec_prefix': sys.exec_prefix,"
                 "'LIBDIR': sysconfig.get_config_var('LIBDIR') or '',"
                 "'stdlib': sysconfig.get_path('stdlib') or '',"
                 "'platstdlib': sysconfig.get_path('platstdlib') or ''"
                 "}))"],
                capture_output=True, text=True, timeout=8)
            if proc.returncode == 0 and proc.stdout.strip():
                layout = json.loads(proc.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError,
                ValueError):
            layout = {}
    _python_layout_cache[key] = layout
    return layout


def _running_python_layout() -> dict:
    import sysconfig
    return {
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "exec_prefix": sys.exec_prefix,
        "LIBDIR": sysconfig.get_config_var("LIBDIR") or "",
        "stdlib": sysconfig.get_path("stdlib") or "",
        "platstdlib": sysconfig.get_path("platstdlib") or "",
    }


def _derived_python_layout(interpreter: Path) -> dict:
    prefix = _prefix_from_interpreter(interpreter)
    if prefix is None:
        return {}
    libdir = prefix / "lib"
    stdlib = ""
    if libdir.is_dir():
        for child in sorted(libdir.glob("python*")):
            if child.is_dir():
                stdlib = str(child)
                break
    return {
        "prefix": str(prefix),
        "base_prefix": str(prefix),
        "exec_prefix": str(prefix),
        "LIBDIR": str(libdir) if libdir.is_dir() else "",
        "stdlib": stdlib,
        "platstdlib": stdlib,
    }


def _layout_belongs_to_interpreter(layout: dict, interpreter: Path) -> bool:
    """True when sysconfig paths describe this interpreter's install.

    A copied binary may still report the original prefix (hostedtoolcache
    on CI). Those paths must not replace the prefix of the program
    actually being mapped.
    """
    try:
        real = interpreter.resolve()
    except OSError:
        real = interpreter
    for key in ("base_prefix", "prefix", "exec_prefix"):
        value = layout.get(key) or ""
        if not value:
            continue
        root = Path(value)
        if _within(real, root) or _within(interpreter, root):
            return True
    return False


def _layout_for_interpreter(interpreter: Path) -> dict:
    try:
        real = interpreter.resolve()
    except OSError:
        real = interpreter
    try:
        running = Path(sys.executable).resolve()
    except OSError:
        running = Path(sys.executable)
    if real == running or interpreter == Path(sys.executable):
        return _running_python_layout()
    layout = _query_python_layout(real if real.is_file() else interpreter)
    if layout and _layout_belongs_to_interpreter(layout, interpreter):
        return layout
    return _derived_python_layout(interpreter)


def _dedupe_binds(binds):
    seen = set()
    out = []
    for src, dst in binds:
        key = (src, dst)
        if key in seen:
            continue
        seen.add(key)
        out.append((src, dst))
    return out


def _covered_by_binds(path: Path, binds) -> bool:
    """True when the invoked path itself is present via a bind dest.

    Resolving the path is not enough: a prefix symlink such as
    .../cpython-3.12-linux-gnu -> .../cpython-3.12.16-... must be
    bound at the symlink path too, or execvp of the unresolved
    interpreter fails even though the real prefix is mounted.
    """
    for _src, dst in binds:
        dest = Path(dst)
        if path == dest or _within(path, dest):
            return True
    return False


def _safe_dir_binds(path: Path, protected, notes, label: str):
    """Read-only directory binds for path, honouring M2 refusals.

    Binds the resolved directory at its real path and, when the
    supplied path is a symlink, also at the symlink path so argv
    and sys.executable keep resolving inside the sandbox.
    """
    if not path or not str(path):
        return []
    try:
        raw = Path(path)
    except (TypeError, ValueError):
        return []
    if not raw.exists():
        return []
    try:
        resolved = raw.resolve()
    except OSError:
        resolved = raw
    if not resolved.is_dir():
        return []
    if _in_system_dirs(resolved) and _in_system_dirs(raw):
        return []
    binds = []
    for dest in dict.fromkeys([resolved, raw]):
        if _dir_bind_forbidden(dest, protected) or _dir_bind_forbidden(
                resolved, protected):
            notes.append(
                f"{label} bind {dest} refused (would expose "
                "$HOME/workspace/data dir)")
            continue
        binds.append((str(resolved), str(dest)))
    return binds


def _python_runtime_binds(interpreter: Path, protected, extra_paths=()) -> tuple:
    """Read-only binds for a non-system Python runtime (M2-safe).

    Prefers the self-contained base prefix (hostedtoolcache, uv,
    pyenv). If that prefix cannot be bound, falls back to LIBDIR
    and the stdlib/platstdlib directories. Never binds $HOME, the
    workspace, a supplied data dir, or an ancestor of those.
    """
    notes: list = []
    binds: list = []
    layout = _layout_for_interpreter(interpreter)
    prefixes = []
    derived = _prefix_from_interpreter(interpreter)
    if derived is not None:
        prefixes.append(derived)
    for hinted in (interpreter, *extra_paths):
        if not hinted:
            continue
        hinted = Path(hinted)
        derived_hint = _prefix_from_interpreter(hinted)
        if derived_hint is not None:
            prefixes.append(derived_hint)
        try:
            unresolved_parent = hinted.parent
            if unresolved_parent.name.lower() in ("bin", "scripts"):
                prefixes.append(unresolved_parent.parent)
        except Exception:
            pass
    if _layout_belongs_to_interpreter(layout, interpreter):
        for key in ("base_prefix", "prefix", "exec_prefix"):
            value = layout.get(key) or ""
            if value:
                prefixes.append(Path(value))

    seen_prefixes = []
    prefix_bound = False
    for prefix in prefixes:
        marker = str(prefix)
        if marker in seen_prefixes:
            continue
        seen_prefixes.append(marker)
        extra = _safe_dir_binds(
            prefix, protected, notes, "python runtime prefix")
        if extra:
            binds.extend(extra)
            prefix_bound = True

    if not prefix_bound:
        fallbacks = []
        libdir = layout.get("LIBDIR") or ""
        if libdir:
            fallbacks.append(("python LIBDIR", Path(libdir)))
        elif derived is not None and (derived / "lib").is_dir():
            fallbacks.append(("python LIBDIR", derived / "lib"))
        for key, label in (("stdlib", "python stdlib"),
                           ("platstdlib", "python platstdlib")):
            value = layout.get(key) or ""
            if value:
                fallbacks.append((label, Path(value)))
        if derived is not None:
            # Common layout: <prefix>/lib/pythonX.Y
            lib = derived / "lib"
            if lib.is_dir():
                for child in sorted(lib.glob("python*")):
                    if child.is_dir():
                        fallbacks.append(("python stdlib", child))
        for label, path in fallbacks:
            extra = _safe_dir_binds(path, protected, notes, label)
            if extra:
                binds.extend(extra)
        if not binds:
            notes.append(
                "python runtime bind fell back to the interpreter "
                "file only")
    return _dedupe_binds(binds), notes


def _venv_base_interpreter(venv_program: Path) -> Optional[Path]:
    """Base interpreter for a venv program, if it can be found."""
    try:
        real = venv_program.resolve()
    except OSError:
        real = venv_program
    venv_prefix = Path(sys.prefix).resolve()
    if real.is_file() and not _within(real, venv_prefix):
        if _is_python_name(real.name):
            # Keep the venv's recorded interpreter path when it is a
            # symlink chain; resolving immediately would drop prefix
            # aliases the venv binaries still point at.
            try:
                if venv_program.is_symlink():
                    target = Path(os.readlink(venv_program))
                    if not target.is_absolute():
                        target = venv_program.parent / target
                    if _is_python_name(target.name):
                        return target
            except OSError:
                pass
            return real
    # Honour sys.base_prefix first so tests can point it at a
    # simulated install; _base_executable is the live fallback.
    for name in ("python3", "python", Path(sys.executable).name):
        cand = Path(sys.base_prefix) / "bin" / name
        if cand.is_file():
            return cand.resolve()
        cand = Path(sys.base_prefix) / name
        if cand.is_file() and _is_python_name(cand.name):
            return cand.resolve()
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    if cfg.is_file():
        try:
            for line in cfg.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("home"):
                    _, _, home = line.partition("=")
                    home_dir = Path(home.strip())
                    for name in ("python3", "python",
                                 Path(sys.executable).name):
                        cand = home_dir / name
                        if cand.is_file():
                            return cand.resolve()
        except OSError:
            pass
    base_exe = getattr(sys, "_base_executable", None)
    if base_exe:
        candidate = Path(base_exe)
        if candidate.is_file():
            return candidate.resolve()
    return None


def _map_program(argv0: str, workspace: Path, protected_paths=()) -> tuple:
    """Return (in-sandbox program path, extra ro-binds, notes).

    Extra binds are minimal (M2): the single program file, the
    venv interpreter prefix when the program lives in the running
    venv (stdlib/site-packages/shebangs resolve identically), and
    the Python runtime (prefix / libpython / stdlib) when the
    interpreter lives outside the system dirs. The program's
    parent directory is never bound: a tool at ~/tool or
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
    binds: list = []
    in_venv = False
    # Venv interpreter/console script: bind the venv prefix only.
    # Checked on the unresolved path: venv python is usually a
    # symlink into a system dir, and resolving it would lose the venv.
    prefix = Path(sys.prefix)
    if sys.prefix != sys.base_prefix and p != prefix and (
            _within(p, prefix) or _within(real, prefix.resolve())):
        in_venv = True
        if _dir_bind_forbidden(prefix.resolve(), protected):
            notes.append(
                f"venv prefix bind {prefix} refused (would expose "
                "$HOME/workspace/data dir); single program file only")
        else:
            binds.append((str(prefix), str(prefix)))
    elif _in_system_dirs(p) or _in_system_dirs(real):
        return (str(p) if _in_system_dirs(p) else str(real)), [], notes

    interpreter = _python_interpreter_for(p, real)
    if in_venv:
        base_interp = _venv_base_interpreter(p)
        if base_interp is not None:
            interpreter = base_interp
        elif interpreter is None and _is_python_name(p.name):
            interpreter = real

    runtime_binds: list = []
    if interpreter is not None:
        try:
            interp_real = interpreter.resolve()
        except OSError:
            interp_real = interpreter
        if not _in_system_dirs(interp_real) and not _in_system_dirs(
                interpreter):
            extra_paths = [p, real, interpreter]
            cfg = Path(sys.prefix) / "pyvenv.cfg"
            if in_venv and cfg.is_file():
                try:
                    for line in cfg.read_text(encoding="utf-8").splitlines():
                        if line.lower().startswith("home"):
                            _, _, home = line.partition("=")
                            extra_paths.append(Path(home.strip()) / "python3")
                except OSError:
                    pass
            runtime_binds, runtime_notes = _python_runtime_binds(
                interpreter, protected, extra_paths=extra_paths)
            notes.extend(runtime_notes)

    if in_venv and binds:
        return str(p), _dedupe_binds(binds + runtime_binds), notes

    if _in_system_dirs(p):
        return str(p), _dedupe_binds(runtime_binds), notes
    if _in_system_dirs(real) and interpreter is None:
        return str(real), [], notes
    if not p.is_file():
        # Missing/dir program: bind nothing; exec fails honestly.
        return str(p), _dedupe_binds(runtime_binds), notes
    # Single program file (bind the symlink target at the program's
    # path so the in-sandbox path is a real file, not a dangling link).
    file_bind = [] if _covered_by_binds(p, runtime_binds) else [
        (str(real), str(p))]
    return str(p), _dedupe_binds(file_bind + runtime_binds), notes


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
