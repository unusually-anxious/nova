"""Test/lint/typecheck/declared-command runners (NOVA v1.2 Phase 2).

All subprocess work goes through the patchable :meth:`Runners._run`
(argv list, no shell, jailed cwd, secret-scrubbed environment,
process-group kill on timeout) so tests can fake installs without
network access.  Runs record evidence; a non-zero exit also appends a
hypothesis-class :class:`FailureRecord` (diagnosis is a placeholder
until evidence proves a root cause -- blueprint 9.1).

``run_declared`` classification is a GATE; A1 adds an OS sandbox
under it: on Linux with bubblewrap, runner subprocesses execute in
namespaces (workspace-only writable, system read-only, network
namespace isolated). Policy via NOVA_SANDBOX=on|auto|off (default
auto): "on" fails closed without bubblewrap; "auto"/"off" without
it are gate-only and labelled as such in every result -- no silent
downgrade. Termux/Windows have no bubblewrap: gate-only there, VM
tier remains the strong boundary.
"""
from __future__ import annotations

import datetime as _dt
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from nova.coding.workspace import (CodingError, allowlisted_env,
                                   neutralise_git_argv, scrubbed_env)
from nova.command_classifier import ALLOWED_PROGRAMS, classify_declared
from nova.compute.evidence import FailureRecord
from nova.compute.sandbox import apply_policy, policy_from_env
_EXCERPT_CAP = 8000
_MAX_COMPILE_FILES = 2000
_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "__pycache__", "node_modules",
    ".nova-coding", ".tox", ".mypy_cache", ".pytest_cache",
})


def _scrubbed_env() -> Dict[str, str]:
    """Allowlisted child env (F-C3): sentinel/model keys in the parent
    environment never reach a runner subprocess."""
    env = scrubbed_env()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


class Runners:
    """Tool runners bound to one :class:`CodingWorkspace`."""

    def __init__(self, ws: Any, ledger: Any = None,
                 failures: Any = None) -> None:
        self.ws = ws
        self.ledger = ledger
        self.failures = failures

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------
    def _record_evidence(self, kind: str, claim: str, excerpt: str,
                         extra: Dict[str, Any]) -> Optional[str]:
        if self.ledger is None:
            return None
        try:
            return self.ledger.record(
                claim, kind=kind, extra=extra,
                outputs_excerpt=(excerpt or "")[-_EXCERPT_CAP:])
        except Exception:
            return None

    def _record_failure(self, attempt: str, context: str, evidence: str,
                        tag: str) -> None:
        if self.failures is None:
            return
        try:
            self.failures.append(FailureRecord(
                attempt=attempt, context=context,
                failure_evidence=(evidence or "")[-_EXCERPT_CAP:],
                root_cause=("hypothesis: %s failure indicates a defect in "
                            "code, tests, or environment (unverified)" % tag),
                status="hypothesis",
                tags=["coding", tag], provenance="nova.coding.runners"))
        except Exception:
            pass

    def _fail(self, operation: str, detail: str, tag: str = "run",
              context: str = "") -> CodingError:
        self._record_failure("run %s" % operation, context or operation,
                             detail, tag)
        return CodingError(detail)

    def _jailed_rel(self, path: Any, operation: str,
                    must_exist: bool = False) -> str:
        try:
            resolved = Path(self.ws.resolve(str(path), must_exist=must_exist))
            return str(self.ws.rel(resolved))
        except CodingError as exc:
            self._record_failure("run %s %s" % (operation, path),
                                 "path resolution", str(exc), "run")
            raise

    def _run(self, argv: Sequence[str], timeout: float = 300,
             cwd: Optional[Path] = None) -> Dict[str, Any]:
        """Run argv (no shell) in the workspace; patchable in tests.

        Returns {argv, exit_code, stdout, stderr, duration, timed_out}.
        On timeout the whole process group is killed.
        """
        argv = [str(a) for a in argv]
        if argv and os.path.basename(argv[0]).lower() in ("git", "git.exe"):
            # Hostile-repo neutralisation everywhere git runs (A4),
            # even if a caller bypassed run_declared classification.
            argv = neutralise_git_argv(
                argv, self.ws.root,
                hooks_dir=Path(self.ws.state_dir) / "hooks",
                worktree=self.ws.root)
        start = time.monotonic()
        try:
            wrapped = apply_policy(policy_from_env(), argv, self.ws.root,
                                   cwd or self.ws.root, _scrubbed_env())
        except RuntimeError as exc:
            raise CodingError(str(exc))
        proc = subprocess.Popen(
            wrapped.argv, cwd=wrapped.cwd, env=wrapped.env or None,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True)
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                # Windows has no killpg/getpgid/SIGKILL: fall back.
                if hasattr(os, "killpg") and hasattr(os, "getpgid") \
                        and hasattr(signal, "SIGKILL"):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except (ProcessLookupError, PermissionError, OSError,
                    AttributeError):
                proc.kill()
            stdout, stderr = proc.communicate()
        return {"argv": argv,
                "sandbox_tier": wrapped.tier,
                "egress_mode": wrapped.egress_mode,
                "sandbox_disclosure": wrapped.disclosure,
                "exit_code": proc.returncode if not timed_out else None,
                "stdout": stdout or "", "stderr": stderr or "",
                "duration": round(time.monotonic() - start, 3),
                "timed_out": timed_out}

    def _finish(self, kind: str, tag: str, label: str,
                run: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
        output = (run.get("stdout") or "") + (run.get("stderr") or "")
        result.setdefault("output_excerpt", output[-_EXCERPT_CAP:])
        result.setdefault("duration", run.get("duration"))
        result.setdefault("timed_out", bool(run.get("timed_out")))
        result["evidence_id"] = self._record_evidence(
            kind, "%s: exit %s" % (label, run.get("exit_code")),
            output, {"operation": label, "argv": run.get("argv"),
                     "exit_code": run.get("exit_code"),
                     "timed_out": bool(run.get("timed_out"))})
        if run.get("timed_out") or run.get("exit_code") not in (0, None):
            self._record_failure(
                label, "argv=%r" % (run.get("argv"),),
                output or "timed out", tag)
        return result

    # ------------------------------------------------------------------
    # detection
    # ------------------------------------------------------------------
    def detect(self) -> Dict[str, Any]:
        tools: Dict[str, Any] = {}
        result: Dict[str, Any] = {}
        for name in ("pytest", "ruff", "flake8", "mypy", "node", "npm",
                     "npx", "git", "make"):
            path = shutil.which(name)
            if name == "pytest" and not path \
                    and importlib.util.find_spec("pytest") is not None:
                path = sys.executable + " -m pytest"
            tools[name] = {"available": bool(path), "path": path}
            result[name] = bool(path)
        tools["python"] = {"available": True, "path": sys.executable}
        result["python"] = True
        root = Path(self.ws.root)
        project_files = {}
        for name in ("pyproject.toml", "setup.cfg", "pytest.ini",
                     "requirements.txt", "requirements.lock",
                     "poetry.lock", "package.json", "package-lock.json",
                     "Makefile", "tox.ini", ".venv"):
            project_files[name] = (root / name).exists()
        result["tools"] = tools
        result["project_files"] = project_files
        return result

    # ------------------------------------------------------------------
    # tests / lint / typecheck / compile
    # ------------------------------------------------------------------
    def run_tests(self, timeout: float = 300,
                  path: Optional[str] = None) -> Dict[str, Any]:
        if importlib.util.find_spec("pytest") is None \
                and not shutil.which("pytest"):
            raise self._fail("run_tests",
                             "pytest is not available in this environment",
                             tag="test")
        argv = [sys.executable, "-m", "pytest", "-q",
                "-p", "no:cacheprovider"]
        rel = None
        if path is not None:
            rel = self._jailed_rel(path, "run_tests")
            argv.append(rel)
        run = self._run(argv, timeout=timeout)
        output = (run.get("stdout") or "") + "\n" + (run.get("stderr") or "")
        counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
        for key, pattern in (
                ("passed", r"(\d+) passed"), ("failed", r"(\d+) failed"),
                ("errors", r"(\d+) errors?\b"), ("skipped", r"(\d+) skipped")):
            matches = re.findall(pattern, output)
            if matches:
                counts[key] = int(matches[-1])
        failing = []
        for line in output.splitlines():
            match = re.match(r"^(?:FAILED|ERROR)\s+(\S+)", line.strip())
            if match and match.group(1) not in failing:
                failing.append(match.group(1))
        result = {"kind": "test", "exit_code": run.get("exit_code"),
                  "path": rel, "failing": failing}
        result.update(counts)
        return self._finish("test", "test", "run_tests (pytest)", run, result)

    def _tool_run(self, kind: str, label: str, candidates: List[List[str]],
                  timeout: float, path: Optional[str]) -> Dict[str, Any]:
        for argv in candidates:
            if shutil.which(argv[0]):
                full = list(argv)
                full.append(self._jailed_rel(path, label)
                            if path is not None else ".")
                run = self._run(full, timeout=timeout)
                result = {"kind": kind, "available": True, "tool": argv[0],
                          "exit_code": run.get("exit_code")}
                return self._finish(kind, kind, "%s (%s)" % (label, argv[0]),
                                    run, result)
        return {"kind": kind, "available": False, "tool": None,
                "exit_code": None, "output_excerpt": "",
                "duration": 0.0, "timed_out": False, "evidence_id": None}

    def lint(self, timeout: float = 120,
             path: Optional[str] = None) -> Dict[str, Any]:
        return self._tool_run(
            "lint", "lint",
            [["ruff", "check"], ["flake8"]], timeout, path)

    def typecheck(self, timeout: float = 300,
                  path: Optional[str] = None) -> Dict[str, Any]:
        return self._tool_run(
            "typecheck", "typecheck", [["mypy"]], timeout, path)

    def compile_check(self, path: Optional[str] = None,
                      timeout: float = 120) -> Dict[str, Any]:
        root = Path(self.ws.root)
        if path is not None:
            rel = self._jailed_rel(path, "compile_check", must_exist=True)
            base = root / rel
        else:
            base = root
        files: List[Path] = []
        if base.is_file():
            files = [base] if base.suffix == ".py" else []
        else:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for name in sorted(filenames):
                    if name.endswith(".py"):
                        files.append(Path(dirpath) / name)
                        if len(files) >= _MAX_COMPILE_FILES:
                            break
                if len(files) >= _MAX_COMPILE_FILES:
                    break
        errors = []
        deadline = time.monotonic() + max(0.0, float(timeout))
        timed_out = False
        for file_path in files:
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                source = file_path.read_bytes()
                compile(source, str(file_path), "exec")
            except SyntaxError as exc:
                errors.append({
                    "path": str(file_path.relative_to(root))
                    if file_path.is_relative_to(root) else str(file_path),
                    "error": str(exc), "lineno": exc.lineno})
            except (OSError, ValueError) as exc:
                errors.append({"path": str(file_path), "error": str(exc),
                               "lineno": None})
        exit_code = 0 if not errors and not timed_out else 1
        excerpt = "\n".join("%s: %s" % (e["path"], e["error"]) for e in errors)
        result = {"kind": "compile", "exit_code": exit_code,
                  "checked": len(files), "errors": errors,
                  "passed": not errors and not timed_out,
                  "output_excerpt": excerpt[:_EXCERPT_CAP],
                  "duration": 0.0, "timed_out": timed_out}
        result["evidence_id"] = self._record_evidence(
            "compile",
            "compile_check: %d files, %d errors" % (len(files), len(errors)),
            excerpt, {"operation": "compile_check", "checked": len(files),
                      "errors": len(errors)})
        if errors:
            self._record_failure("compile_check", "path=%r" % (path,),
                                 excerpt, "compile")
        return result

    # ------------------------------------------------------------------
    # declared commands (shared classifier; gate, not sandbox)
    # ------------------------------------------------------------------
    def run_declared(self, argv: Sequence[str], timeout: float = 120,
                     cwd: Optional[str] = None) -> Dict[str, Any]:
        operation = "run_declared"
        if not isinstance(argv, (list, tuple)) or not argv \
                or not all(isinstance(a, str) and a for a in argv):
            raise self._fail(operation,
                             "argv must be a non-empty list of strings",
                             context=repr(argv)[:500])
        argv = list(argv)
        result_cls = classify_declared(argv)
        if result_cls.violation is not None:
            raise self._fail(
                operation,
                "declared-command gate (not a sandbox) refused %r: %s"
                % (argv[0], result_cls.violation))
        if result_cls.category in ("network", "sensitive", None):
            # Identical classifier, stricter local policy: runners
            # have no egress allowlist, so network programs that the
            # agent may run under its allowlist are denied here.
            raise self._fail(
                operation,
                "program %r category %r is not runnable via run_declared "
                "(no egress allowlist in runners)"
                % (result_cls.program, result_cls.category))
        program = result_cls.program
        run_cwd = Path(self.ws.root)
        if cwd is not None:
            rel = self._jailed_rel(cwd, operation, must_exist=True)
            run_cwd = Path(self.ws.root) / rel
            if not run_cwd.is_dir():
                raise self._fail(operation, "cwd is not a directory: %s" % rel)
        if program in ("python", "python3"):
            resolved_argv = [sys.executable] + argv[1:]
        elif program == "pytest":
            resolved_argv = [sys.executable, "-m", "pytest"] + argv[1:]
        else:
            found = shutil.which(program)
            if not found:
                raise self._fail(operation,
                                 "program %r is not installed" % (program,))
            resolved_argv = [found] + argv[1:]
        run = self._run(resolved_argv, timeout=timeout, cwd=run_cwd)
        result = {"kind": "command", "argv": argv,
                  "category": result_cls.category,
                  "gate_not_sandbox": run.get("sandbox_tier") != "sandbox",
                  "sandbox_tier": run.get("sandbox_tier"),
                  "egress_mode": run.get("egress_mode"),
                  "sandbox_disclosure": run.get("sandbox_disclosure"),
                  "exit_code": run.get("exit_code"),
                  "stdout_excerpt": (run.get("stdout") or "")[-_EXCERPT_CAP:],
                  "stderr_excerpt": (run.get("stderr") or "")[-_EXCERPT_CAP:]}
        return self._finish("command", "command",
                            "run_declared %s" % program, run, result)

    # ------------------------------------------------------------------
    # venv / dependencies
    # ------------------------------------------------------------------
    def venv_create(self, timeout: float = 300) -> Dict[str, Any]:
        venv_dir = Path(self.ws.root) / ".venv"
        if (venv_dir / "pyvenv.cfg").exists():
            return {"created": False, "exists": True, "path": ".venv",
                    "evidence_id": None}
        run = self._run([sys.executable, "-m", "venv", str(venv_dir)],
                        timeout=timeout)
        if run.get("timed_out") or run.get("exit_code") != 0:
            output = (run.get("stdout") or "") + (run.get("stderr") or "")
            self._record_failure("venv_create", "argv=%r" % (run.get("argv"),),
                                 output, "deps")
            raise CodingError("venv creation failed (exit %s): %s"
                              % (run.get("exit_code"), output.strip()[-1000:]))
        evidence_id = self._record_evidence(
            "deps", "venv_create: .venv", "",
            {"operation": "venv_create", "path": ".venv"})
        return {"created": True, "exists": True, "path": ".venv",
                "evidence_id": evidence_id}

    def _venv_pip(self) -> Path:
        venv_dir = Path(self.ws.root) / ".venv"
        for candidate in (venv_dir / "bin" / "pip",
                          venv_dir / "Scripts" / "pip.exe"):
            if candidate.exists():
                return candidate
        return venv_dir / "bin" / "pip"

    def deps_install(self, lockfile_only: bool = True,
                     timeout: float = 600) -> Dict[str, Any]:
        """Install dependencies from lockfiles (default) into .venv.

        Python: ``requirements.lock`` preferred, else
        ``requirements.txt`` (manifest -- refused when
        ``lockfile_only``), else ``pyproject.toml`` editable install
        (also manifest-only).  ``--require-hashes`` is added when the
        requirements file carries hashes.  Node: ``npm ci`` and only
        with ``package-lock.json`` (``npm install`` from
        ``package.json`` only when ``lockfile_only=False``).
        A ``pip freeze`` snapshot is taken before any pip install.
        """
        operation = "deps_install"
        root = Path(self.ws.root)
        py_lock = root / "requirements.lock"
        poetry_lock = root / "poetry.lock"
        py_manifest = root / "requirements.txt"
        pyproject = root / "pyproject.toml"
        npm_lock = root / "package-lock.json"
        npm_manifest = root / "package.json"
        has_lock = any(p.exists() for p in (py_lock, poetry_lock, npm_lock))
        has_manifest = any(p.exists()
                           for p in (py_manifest, pyproject, npm_manifest))
        if not has_lock and not has_manifest:
            raise self._fail(
                operation,
                "no dependency manifest or lockfile found "
                "(requirements.txt/pyproject.toml/package.json)",
                tag="deps")
        if lockfile_only and not has_lock:
            raise self._fail(
                operation,
                "lockfile_only=True but no lockfile found "
                "(requirements.lock/poetry.lock/package-lock.json); "
                "refusing to install from a bare manifest",
                tag="deps")
        actions: List[Dict[str, Any]] = []
        snapshot = None
        egress_note = ("network egress: package index / registry access "
                       "may occur during install")
        # --- Python side ------------------------------------------------
        if py_lock.exists() or py_manifest.exists() or pyproject.exists() \
                or poetry_lock.exists():
            if poetry_lock.exists() and not py_lock.exists() \
                    and not py_manifest.exists() and not pyproject.exists():
                raise self._fail(
                    operation,
                    "poetry.lock present but no pip-installable manifest; "
                    "poetry install is not supported by this runner",
                    tag="deps")
            if lockfile_only and not py_lock.exists() and npm_lock.exists() \
                    and not (py_manifest.exists() or pyproject.exists()):
                pass  # node-only project; handled below
            elif lockfile_only and not py_lock.exists() \
                    and (py_manifest.exists() or pyproject.exists()) \
                    and not npm_lock.exists():
                # has_lock was true via poetry.lock only
                raise self._fail(
                    operation,
                    "lockfile_only=True but no requirements.lock; "
                    "poetry.lock alone is not pip-installable here",
                    tag="deps")
            elif py_lock.exists() or py_manifest.exists() \
                    or pyproject.exists():
                if lockfile_only and not py_lock.exists() \
                        and npm_lock.exists():
                    pass  # python manifest unlocked; node lock drives install
                else:
                    self.venv_create(timeout=min(timeout, 300))
                    pip = str(self._venv_pip())
                    freeze = self._run([pip, "freeze"], timeout=120)
                    stamp = _dt.datetime.now(
                        _dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                    snapshot_path = (Path(self.ws.state_dir)
                                     / ("pip-freeze-before-%s.txt" % stamp))
                    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                    snapshot_path.write_text(freeze.get("stdout") or "",
                                             encoding="utf-8")
                    snapshot = str(snapshot_path)
                    if py_lock.exists() or py_manifest.exists():
                        req = py_lock if py_lock.exists() else py_manifest
                        argv = [pip, "install", "-r", req.name]
                        try:
                            req_text = req.read_text(encoding="utf-8",
                                                     errors="replace")
                        except OSError:
                            req_text = ""
                        if "--hash=" in req_text or "--hash " in req_text:
                            argv.append("--require-hashes")
                    else:
                        argv = [pip, "install", "-e", "."]
                    run = self._run(argv, timeout=timeout)
                    actions.append({"tool": "pip", "argv": argv,
                                    "exit_code": run.get("exit_code")})
                    if run.get("timed_out") or run.get("exit_code") != 0:
                        output = (run.get("stdout") or "") \
                            + (run.get("stderr") or "")
                        self._record_failure(
                            operation, "argv=%r" % (argv,), output, "deps")
                        raise CodingError(
                            "pip install failed (exit %s): %s"
                            % (run.get("exit_code"), output.strip()[-1000:]))
        # --- Node side --------------------------------------------------
        if npm_lock.exists() or (npm_manifest.exists() and not lockfile_only):
            npm = shutil.which("npm")
            if not npm:
                raise self._fail(operation,
                                 "npm is not installed", tag="deps")
            argv = [npm, "ci"] if npm_lock.exists() else [npm, "install"]
            run = self._run(argv, timeout=timeout)
            actions.append({"tool": "npm", "argv": argv,
                            "exit_code": run.get("exit_code")})
            if run.get("timed_out") or run.get("exit_code") != 0:
                output = (run.get("stdout") or "") + (run.get("stderr") or "")
                self._record_failure(operation, "argv=%r" % (argv,),
                                     output, "deps")
                raise CodingError("npm install failed (exit %s): %s"
                                  % (run.get("exit_code"),
                                     output.strip()[-1000:]))
        if not actions:
            raise self._fail(
                operation,
                "no installable lockfile/manifest combination found",
                tag="deps")
        evidence_id = self._record_evidence(
            "deps", "deps_install: %s"
            % ", ".join(a["tool"] for a in actions),
            egress_note,
            {"operation": operation, "actions": actions,
             "lockfile_only": bool(lockfile_only), "snapshot": snapshot,
             "egress_note": egress_note})
        return {"kind": "deps", "installed": True, "actions": actions,
                "lockfile_only": bool(lockfile_only),
                "snapshot": snapshot, "egress_note": egress_note,
                "evidence_id": evidence_id}


__all__ = ["Runners", "ALLOWED_PROGRAMS"]
