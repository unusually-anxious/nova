"""Chat-accessible execution tools: run_command / run_tests.

Kai's directive (2026-12-31): NOVA in chat could write files but had
no way to run them, so she could not show real test output.  These
tools close that gap through the existing boundaries, inventing no
new policy:

* argv-only, classified by ``nova.command_classifier`` (the single
  shared declared-command gate).  Shells, inline code (``python -c``)
  and sensitive commands (e.g. ``git push``) are refused here.
  Network (curl/wget declared reads) and pip-install commands are
  allowed ONLY with Kai's explicit per-action approval of the exact
  argv (Kai 2026-12-31 loosening): they queue as sensitive, the
  approval shows argv/category/egress implications, no approval =
  no run, and they can never be session- or batch-approved.  Pip
  installs land in the project-local ``.nova_packages`` directory,
  never system-wide.  A configured egress allowlist still applies.
* cwd jailed inside the FileManager project workspace.
* A1 sandbox when available (``NOVA_SANDBOX`` policy, default auto):
  bubblewrap namespaces, workspace-only writes, network namespace
  isolated (egress blocked).  Without bubblewrap (Termux/Windows)
  the result is labelled gate-only -- never presented as a sandbox.
  ``NOVA_SANDBOX=on`` fails closed, as everywhere else.
* Secret-scrubbed allowlisted environment, timeout with process-group
  kill, capped stdout/stderr (tail kept, truncation disclosed).
* Registered medium risk: user_delegated chat calls run, agent calls
  follow the existing autonomy gate, sensitive classification never
  reaches execution.  Registry audit + file audit both record runs.
* Results carry the real exit code and output so the model can debug
  and quote Kai real output instead of fabricating it.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from nova.coding.workspace import neutralise_git_argv, scrubbed_env
from nova.command_classifier import classify_declared
from nova.compute.sandbox import apply_policy, policy_from_env
from nova.core.tools import ToolError as _ToolError
from nova.files import FileError
from urllib.parse import urlparse

MAX_TIMEOUT_SECONDS = 180.0
DEFAULT_TIMEOUT_SECONDS = 120.0
_OUTPUT_CAP = 8000          # chars returned per stream (tail)
_CAPTURE_CAP = 262144       # bytes retained per stream while running
_KILL_AFTER_BYTES = 8 * 1024 * 1024  # flood guard per stream


class ExecToolError(_ToolError):
    pass


def _capped_reader(stream, sink: dict, proc) -> None:
    total = 0
    chunks: list[bytes] = []
    kept = 0
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if kept < _CAPTURE_CAP:
                chunks.append(chunk[: _CAPTURE_CAP - kept])
                kept += len(chunks[-1])
            if total > _KILL_AFTER_BYTES:
                sink["flooded"] = True
                try:
                    proc.kill()
                except OSError:
                    pass
                break
    except (OSError, ValueError):
        pass
    sink["data"] = b"".join(chunks)
    sink["total"] = total


def _run_capped(argv, cwd, env, timeout):
    proc = subprocess.Popen(
        argv, cwd=cwd, env=env or None, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True)
    out_sink: dict = {}
    err_sink: dict = {}
    threads = [
        threading.Thread(target=_capped_reader,
                         args=(proc.stdout, out_sink, proc), daemon=True),
        threading.Thread(target=_capped_reader,
                         args=(proc.stderr, err_sink, proc), daemon=True),
    ]
    for t in threads:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            if hasattr(os, "killpg") and hasattr(os, "getpgid") \
                    and hasattr(signal, "SIGKILL"):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError,
                AttributeError):
            try:
                proc.kill()
            except OSError:
                pass
        proc.wait()
    for t in threads:
        t.join(timeout=5)
    return proc, out_sink, err_sink, timed_out


def _decode_tail(sink: dict) -> tuple[str, bool]:
    text = sink.get("data", b"").decode("utf-8", errors="replace")
    truncated = sink.get("total", 0) > len(sink.get("data", b"")) \
        or len(text) > _OUTPUT_CAP
    return text[-_OUTPUT_CAP:], truncated


_PIP_SPEC_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]*(\[[A-Za-z0-9_,.-]+\])?"
    r"((===?|>=?|<=?|~=|!=)[A-Za-z0-9_.+!*-]+)?$")
_PIP_HOSTS = ("pypi.org", "files.pythonhosted.org")


def parse_pip_install(argv):
    """Package specs for a strict pip-install argv, else None.

    Only ``pip install <spec>...`` / ``python -m pip install <spec>...``
    with plain PyPI specs: no URLs, VCS, local paths, requirement
    files, index overrides or other flags (egress stays PyPI-only).
    """
    if not isinstance(argv, (list, tuple)) or not argv:
        return None
    argv = [str(a) for a in argv]
    if argv[0] in ("pip", "pip3") and len(argv) > 2 and argv[1] == "install":
        specs = argv[2:]
    elif argv[0] in ("python", "python3") and len(argv) > 4 and \
            argv[1:4] == ["-m", "pip", "install"]:
        specs = argv[4:]
    else:
        return None
    specs = [x for x in specs if x != "--no-cache-dir"]
    if not specs or len(specs) > 20:
        return None
    if not all(_PIP_SPEC_RE.match(x) for x in specs):
        return None
    return specs


def classify_chat_command(argv, cwd=None):
    """(category, summary, hosts) for chat exec approval display.

    category: read|build|test|network|install|sensitive|None.
    The network/install summary names the exact cwd the command
    will run in (project workspace root when cwd is omitted), so
    the approver reviews the same parameters that execute.
    """
    if not isinstance(argv, (list, tuple)) or not argv:
        return None, "invalid argv", ()
    argv = [str(a) for a in argv]
    cwd_label = str(cwd) if cwd else ". (project workspace root)"
    specs = parse_pip_install(argv)
    if specs is not None:
        return ("install",
                "INSTALL: pip install " + " ".join(specs) +
                " into project-local .nova_packages (not system-wide), "
                f"cwd {cwd_label}; "
                "wheels only (--only-binary=:all:): no sdist build "
                "code runs during install, and the install fails if "
                "no wheel exists; transitive dependencies of these "
                "specs (not listed here) will also be downloaded "
                "and installed; network egress to "
                "pypi.org/files.pythonhosted.org; downloaded package "
                "code (including transitive deps) will run on import",
                _PIP_HOSTS)
    cls = classify_declared(argv)
    if cls.category == "network" and cls.violation is None:
        url = next((a for a in argv[1:] if a.startswith(("http://", "https://"))), "")
        host = (urlparse(url).hostname or "").lower()
        return ("network",
                f"NETWORK: {cls.program} GET {url} (egress to {host}), "
                f"cwd {cwd_label}; "
                "response body returned to the model",
                (host,) if host else ())
    return cls.category, "", ()


def _dynamic_risk(args: dict):
    category, summary, _hosts = classify_chat_command(
        args.get("argv") or [], cwd=args.get("cwd"))
    if category in ("network", "install"):
        return "sensitive", category, summary
    if category in ("read", "build", "test"):
        return "medium", category, ""
    return None


class ExecutionTools:
    """Bound to one FileManager; projects are the workspace jail."""

    def __init__(self, manager, egress_allowlist=()) -> None:
        self.manager = manager
        self.egress_allowlist = tuple(
            str(h).lower() for h in (egress_allowlist or ()))

    # -- internals ------------------------------------------------------
    def _workspace_cwd(self, project_id: str, cwd: str | None):
        ws = self.manager._workspace(project_id)  # raises FileError
        root = Path(ws.root).resolve()
        if cwd:
            try:
                target = Path(ws.resolve(cwd, must_exist=True)).resolve()
            except Exception as exc:
                raise ExecToolError(
                    f"cwd {cwd!r} escapes the project workspace: {exc}"
                ) from exc
            if target != root and root not in target.parents:
                raise ExecToolError(
                    f"cwd {cwd!r} escapes the project workspace")
            if not target.is_dir():
                raise ExecToolError(f"cwd {cwd!r} is not a directory")
            return ws, root, target
        return ws, root, root

    @staticmethod
    def _timeout(value) -> float:
        if value is None:
            return DEFAULT_TIMEOUT_SECONDS
        try:
            timeout = float(value)
        except (TypeError, ValueError):
            raise ExecToolError("timeout_seconds must be a number")
        if timeout <= 0:
            raise ExecToolError("timeout_seconds must be positive")
        return min(timeout, MAX_TIMEOUT_SECONDS)

    def _execute(self, project_id, argv, cwd, timeout) -> dict:
        if not isinstance(argv, (list, tuple)) or not argv \
                or not all(isinstance(a, str) and a for a in argv):
            raise ExecToolError("argv must be a non-empty list of strings")
        argv = [str(a) for a in argv]
        category, summary, hosts = classify_chat_command(argv, cwd=cwd)
        specs = parse_pip_install(argv)
        cls = classify_declared(argv)
        approved = False
        if category in ("network", "install"):
            # Per-action approval bound to the exact queued args.
            from nova.approval_binding import approved_operation_args
            approved_args = approved_operation_args("run_command")
            if not approved_args or \
                    [str(a) for a in approved_args.get("argv") or []] != argv or \
                    approved_args.get("project_id") != project_id or \
                    (approved_args.get("cwd") or None) != (cwd or None):
                raise ExecToolError(
                    f"{category} command requires Kai's explicit "
                    "per-action approval of the exact argv; it has "
                    "been queued for approval and will not run "
                    "without it. " + summary)
            approved = True
            if self.egress_allowlist:
                from nova.compute.egress_proxy import host_allowed
                denied = [h for h in hosts
                          if not host_allowed(h, self.egress_allowlist)]
                if denied:
                    raise ExecToolError(
                        f"egress to {denied} is not in the configured "
                        f"allowlist {list(self.egress_allowlist)}; "
                        "approval does not override the allowlist")
        elif cls.violation is not None:
            raise ExecToolError(
                "declared-command gate refused "
                f"{argv[0]!r}: {cls.violation}")
        elif cls.category in ("sensitive", None):
            raise ExecToolError(
                f"program {cls.program!r} category {cls.category!r} is "
                "not runnable from chat execution (sensitive commands "
                "keep their existing approval paths)")
        ws, root, run_cwd = self._workspace_cwd(project_id, cwd)
        program = cls.program
        if specs is not None:
            target = root / ".nova_packages"
            # Wheels only: an sdist would run arbitrary build-backend
            # code during install (with egress open), which the
            # approval summary does not cover. Transitive deps still
            # install; that is disclosed in the summary.
            resolved = [sys.executable, "-m", "pip", "install",
                        "--no-cache-dir", "--disable-pip-version-check",
                        "--only-binary=:all:",
                        "--target", str(target)] + specs
            program = "pip"
        elif program in ("python", "python3"):
            resolved = [sys.executable] + argv[1:]
        elif program == "pytest":
            resolved = [sys.executable, "-m", "pytest"] + argv[1:]
        else:
            found = shutil.which(program)
            if not found:
                raise ExecToolError(f"program {program!r} is not installed")
            resolved = [found] + argv[1:]
        if program == "git":
            resolved = neutralise_git_argv(
                resolved, root,
                hooks_dir=Path(ws.state_dir) / "hooks", worktree=root)
        env = scrubbed_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["PYTHONPATH"] = os.pathsep.join(
            ["/workspace/.nova_packages", ".nova_packages",
             env.get("PYTHONPATH", "")]).strip(os.pathsep)
        proxy = None
        proxy_url = None
        if approved and self.egress_allowlist:
            from nova.compute.egress_proxy import EgressProxy
            proxy = EgressProxy(self.egress_allowlist)
            proxy_url = proxy.start()
        try:
            wrapped = apply_policy(policy_from_env(), resolved, root,
                                   run_cwd, env, network=approved,
                                   proxy_url=proxy_url)
        except RuntimeError as exc:
            if proxy is not None:
                proxy.stop()
            raise ExecToolError(str(exc)) from exc
        start = time.monotonic()
        try:
            proc, out_sink, err_sink, timed_out = _run_capped(
                wrapped.argv, wrapped.cwd, wrapped.env, timeout)
        finally:
            if proxy is not None:
                proxy.stop()
        duration = round(time.monotonic() - start, 3)
        stdout, out_trunc = _decode_tail(out_sink)
        stderr, err_trunc = _decode_tail(err_sink)
        result = {
            "argv": argv,
            "category": category or cls.category,
            "approved_per_action": approved,
            "exit_code": None if timed_out else proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": out_trunc,
            "stderr_truncated": err_trunc,
            "output_flood_killed": bool(out_sink.get("flooded")
                                        or err_sink.get("flooded")),
            "timed_out": timed_out,
            "duration_seconds": duration,
            "cwd": "." if run_cwd == root
                   else run_cwd.relative_to(root).as_posix(),
            "sandbox_tier": wrapped.tier,
            "egress_mode": wrapped.egress_mode,
            "sandbox_disclosure": wrapped.disclosure,
            "gate_not_sandbox": wrapped.tier != "sandbox",
        }
        if approved and wrapped.tier == "sandbox" and not proxy_url:
            result["egress_mode"] = "approved-egress"
            result["sandbox_disclosure"] += (
                "; egress approved per-action for exact argv "
                f"({category}, hosts={list(hosts)}); no allowlist "
                "configured, raw egress not proxy-filtered")
        self.manager._audit("run_command", {
            "project": project_id, "argv": argv,
            "exit_code": result["exit_code"], "timed_out": timed_out,
            "sandbox_tier": wrapped.tier,
            "egress_mode": wrapped.egress_mode})
        return result

    # -- tools ------------------------------------------------------------
    def run_command(self, project_id: str, argv: list,
                    cwd: str | None = None,
                    timeout_seconds: float | None = None) -> dict:
        return self._execute(project_id, argv, cwd,
                             self._timeout(timeout_seconds))

    def run_tests(self, project_id: str, path: str | None = None,
                  timeout_seconds: float | None = None) -> dict:
        argv = ["pytest", "-q", "-p", "no:cacheprovider"]
        if path:
            if path.startswith("-") or ".." in Path(path).parts \
                    or os.path.isabs(path):
                raise ExecToolError(
                    f"test path {path!r} escapes the project workspace")
            argv.append(path)
        result = self._execute(project_id, argv, None,
                               self._timeout(timeout_seconds))
        result["kind"] = "test"
        return result


def register_execution_tools(registry, manager) -> list[str]:
    """Register run_command/run_tests on the ToolRegistry boundary."""
    from nova.core.tools import ToolSpec

    tools = ExecutionTools(manager, egress_allowlist=getattr(registry.config, "egress_allowlist", ()))
    s = {"type": "string"}
    specs = [
        ToolSpec(
            "run_command",
            "Run a declared command inside a project workspace and get "
            "the REAL exit code/stdout/stderr back. argv is a list, no "
            "shell: e.g. [\"python3\", \"app.py\", \"list\"], "
            "[\"pytest\", \"-q\"], [\"git\", \"status\"]. Allowlisted "
            "programs only (python3 script, pytest, ruff/flake8/mypy, "
            "git read/build, echo/pwd); shells, python -c and "
            "sensitive commands are refused. Network (curl/wget GET) "
            "and pip install are allowed ONLY after user per-action "
            "approval of the exact argv (approval_required result; "
            "tell the user to approve, do not claim it ran). Runs in the "
            "A1 sandbox when available (network blocked), otherwise "
            "labelled gate-only. Use this to run and demo code and to "
            "show the user real output; never fabricate output.",
            tools.run_command, risk_class="medium",
            dynamic_risk=_dynamic_risk,
            timeout_seconds=MAX_TIMEOUT_SECONDS + 30,
            input_schema={
                "type": "object",
                "properties": {
                    "project_id": s,
                    "argv": {"type": "array", "items": s,
                             "minItems": 1, "maxItems": 64},
                    "cwd": s,
                    "timeout_seconds": {"type": "number",
                                        "minimum": 1,
                                        "maximum": MAX_TIMEOUT_SECONDS},
                },
                "required": ["project_id", "argv"],
                "additionalProperties": False}),
        ToolSpec(
            "run_tests",
            "Run the project's pytest suite (optionally one path) and "
            "get the REAL exit code and output back. Use after writing "
            "code/tests; quote the real result to the user, fix "
            "failures and re-run. Never claim tests pass without this "
            "tool's output.",
            tools.run_tests, risk_class="medium",
            timeout_seconds=MAX_TIMEOUT_SECONDS + 30,
            input_schema={
                "type": "object",
                "properties": {
                    "project_id": s,
                    "path": s,
                    "timeout_seconds": {"type": "number",
                                        "minimum": 1,
                                        "maximum": MAX_TIMEOUT_SECONDS},
                },
                "required": ["project_id"],
                "additionalProperties": False}),
    ]
    names = []
    for spec in specs:
        registry.register(spec)
        row = registry.db.query_one(
            "SELECT allowed FROM tool_permissions WHERE tool_name = ?",
            (spec.name,))
        if row is None:
            registry.set_permission(spec.name, True)
        names.append(spec.name)
    return names


__all__ = ["ExecutionTools", "ExecToolError", "register_execution_tools",
           "MAX_TIMEOUT_SECONDS", "classify_chat_command",
           "parse_pip_install"]
