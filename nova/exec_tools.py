"""Chat-accessible execution tools: run_command / run_tests.

Kai's directive (2026-12-31): NOVA in chat could write files but had
no way to run them, so she could not show real test output.  These
tools close that gap through the existing boundaries, inventing no
new policy:

* argv-only, classified by ``nova.command_classifier`` (the single
  shared declared-command gate).  Shells, inline code (``python -c``),
  installers, network programs and sensitive commands (e.g.
  ``git push``) are refused here -- network/sensitive keep their
  existing approval/egress paths, they are not loosened for chat.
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
from nova.files import FileError

MAX_TIMEOUT_SECONDS = 180.0
DEFAULT_TIMEOUT_SECONDS = 120.0
_OUTPUT_CAP = 8000          # chars returned per stream (tail)
_CAPTURE_CAP = 262144       # bytes retained per stream while running
_KILL_AFTER_BYTES = 8 * 1024 * 1024  # flood guard per stream


class ExecToolError(RuntimeError):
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


class ExecutionTools:
    """Bound to one FileManager; projects are the workspace jail."""

    def __init__(self, manager) -> None:
        self.manager = manager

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
        cls = classify_declared(argv)
        if cls.violation is not None:
            raise ExecToolError(
                "declared-command gate refused "
                f"{argv[0]!r}: {cls.violation}")
        if cls.category in ("network", "sensitive", None):
            raise ExecToolError(
                f"program {cls.program!r} category {cls.category!r} is "
                "not runnable from chat execution (network egress and "
                "sensitive commands keep their existing approval/"
                "allowlist paths; they are not loosened here)")
        ws, root, run_cwd = self._workspace_cwd(project_id, cwd)
        program = cls.program
        if program in ("python", "python3"):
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
        try:
            wrapped = apply_policy(policy_from_env(), resolved, root,
                                   run_cwd, env)
        except RuntimeError as exc:
            raise ExecToolError(str(exc)) from exc
        start = time.monotonic()
        proc, out_sink, err_sink, timed_out = _run_capped(
            wrapped.argv, wrapped.cwd, wrapped.env, timeout)
        duration = round(time.monotonic() - start, 3)
        stdout, out_trunc = _decode_tail(out_sink)
        stderr, err_trunc = _decode_tail(err_sink)
        result = {
            "argv": argv,
            "category": cls.category,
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

    tools = ExecutionTools(manager)
    s = {"type": "string"}
    specs = [
        ToolSpec(
            "run_command",
            "Run a declared command inside a project workspace and get "
            "the REAL exit code/stdout/stderr back. argv is a list, no "
            "shell: e.g. [\"python3\", \"app.py\", \"list\"], "
            "[\"pytest\", \"-q\"], [\"git\", \"status\"]. Allowlisted "
            "programs only (python3 script, pytest, ruff/flake8/mypy, "
            "git read/build, echo/pwd); shells, python -c, installers, "
            "network and sensitive commands are refused. Runs in the "
            "A1 sandbox when available (network blocked), otherwise "
            "labelled gate-only. Use this to run and demo code and to "
            "show the user real output; never fabricate output.",
            tools.run_command, risk_class="medium",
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
           "MAX_TIMEOUT_SECONDS"]
