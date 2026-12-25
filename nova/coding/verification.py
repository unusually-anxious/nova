"""Independent verification for the NOVA v1.2 coding engine (Phase 4).

The verifier is deliberately *not* the author: it has no edit API, it
never writes to the candidate workspace, and every check runs against a
clean copy of the workspace in a temporary directory (argv-only
subprocesses, allowlisted/scrubbed environment, ``PYTHONDONTWRITEBYTECODE=1``,
per-check timeouts, capped and secret-redacted output excerpts).

A verdict is bound to the candidate it judged:

- ``diff_hash`` is the SHA-256 of the candidate diff (supplied, derived
  from ``git diff`` plus untracked files, or -- with no repository --
  the workspace file fingerprint).  :func:`verdict_valid_for` rejects a
  verdict whose diff has since changed.
- ``verdict_hash`` is a SHA-256 over the canonical JSON of the verdict
  minus the hash itself (HMAC-free tamper evidence, like the evidence
  ledger chain).  :func:`validate_verdict` detects any later edit.
- The source workspace is fingerprinted before and after the run; any
  change during verification fails the verdict outright.

Evidence claims are checked, not trusted: when an evidence ledger is
supplied its hash chain is verified via
:class:`nova.compute.evidence.EvidenceLedger`, and artifact hashes
recorded in entries are recomputed against the real files.

Defects (from a challenge reviewer or any other source) only *count*
when reproduced: :func:`validate_defect` requires ``reproduced=True``
plus a failing-test artifact ``{path, command, exit_code != 0,
output_excerpt}``.  An unreproduced defect is a hypothesis, never a
blocking fact.

Honesty note: running a candidate's own tests executes candidate code.
The clean copy + scrubbed environment is isolation from the source
tree and from ambient secrets, not an OS sandbox; the source
fingerprint check detects (but cannot prevent) a test that writes to
the source tree through an absolute path.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from nova.coding.workspace import neutralise_git_argv
from nova.compute.evidence import EvidenceLedger, redact_secrets

__all__ = [
    "VERDICT_SCHEMA",
    "SEVERITIES",
    "VerificationPolicy",
    "IndependentVerifier",
    "compute_diff_hash",
    "compute_verdict_hash",
    "finalize_verdict",
    "validate_verdict",
    "validate_verdict_detailed",
    "verdict_valid_for",
    "verdict_accepts",
    "validate_defect",
    "defect_counts",
    "reproduced_defects",
    "review_diff",
    "fingerprint_workspace",
]

VERDICT_SCHEMA = "nova.verification.verdict/1"

#: Finding severities, most to least severe.
SEVERITIES = ("critical", "high", "medium", "low", "info")

PathLike = Union[str, "os.PathLike[str]"]

# Directories never copied into the clean copy and never fingerprinted:
# VCS internals, caches, virtualenvs, and NOVA's own coding state.
_EXCLUDE_DIRS = frozenset({
    ".git", "__pycache__", ".nova-coding-state", ".nova-coding",
    ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".hypothesis", ".tox",
})

_MAX_FINDINGS = 200
_MAX_UNTRACKED_INLINE_BYTES = 200_000
_OUTPUT_FILE_CAP = 16 * 1024 * 1024  # kill a check spewing more than this

# Environment allowlist for check subprocesses: everything else (API
# keys, tokens, git redirection, loader hooks) is dropped.
_ENV_ALLOW = (
    "PATH", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TERM", "TZ",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _diff_text(candidate_diff: Any) -> str:
    if candidate_diff is None:
        return ""
    if isinstance(candidate_diff, bytes):
        return candidate_diff.decode("utf-8", "replace")
    return str(candidate_diff)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class VerificationPolicy:
    """What an independent verification run must check, and what blocks.

    ``timeout`` is the per-check subprocess timeout in seconds.
    ``blocking_severities`` are finding severities that force a
    ``needs_changes`` verdict (hard failures -- failing tests, compile
    errors, a tampered evidence chain, a mutated source tree -- always
    force ``fail`` regardless of this list).
    """
    require_verification: bool = True
    run_tests: bool = True
    run_lint: bool = True
    run_typecheck: bool = True
    run_compile: bool = True
    run_security: bool = True
    max_diff_chars: int = 200_000
    max_diff_lines: int = 5_000
    max_diff_files: int = 200
    blocking_severities: Tuple[str, ...] = ("critical", "high")
    timeout: float = 120.0
    max_output_chars: int = 8_000

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        for name in ("max_diff_chars", "max_diff_lines", "max_diff_files",
                     "max_output_chars"):
            if getattr(self, name) <= 0:
                raise ValueError("%s must be positive" % name)
        blocking = tuple(str(s).strip().lower()
                         for s in self.blocking_severities)
        unknown = [s for s in blocking if s not in SEVERITIES]
        if unknown:
            raise ValueError("unknown severities: %r" % (unknown,))
        object.__setattr__(self, "blocking_severities", blocking)

    def is_blocking(self, severity: str) -> bool:
        return str(severity).lower() in self.blocking_severities


# --------------------------------------------------------------------------
# Fingerprinting / diff hashing / verdict binding
# --------------------------------------------------------------------------

def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _walk(root: Path, exclude_paths: Sequence[Path] = ()):
    """Yield (relative_posix_path, absolute_path, kind) for root's tree.

    kind is "dir", "file", or "symlink".  Excluded directory names and
    ``exclude_paths`` subtrees are pruned; symlinks are reported, never
    followed.  Order is deterministic (sorted)."""
    excluded = []
    for item in exclude_paths:
        try:
            excluded.append(Path(item).resolve())
        except OSError:
            continue

    def pruned(path: Path) -> bool:
        if path.name in _EXCLUDE_DIRS:
            return True
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return any(resolved == ex or ex in resolved.parents
                   for ex in excluded)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        kept = []
        for name in sorted(dirnames):
            child = base / name
            if pruned(child):
                continue
            rel = child.relative_to(root).as_posix()
            if child.is_symlink():
                yield rel, child, "symlink"
            else:
                yield rel, child, "dir"
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            child = base / name
            if name.endswith((".pyc", ".pyo")):
                continue
            if pruned(child):
                continue
            rel = child.relative_to(root).as_posix()
            kind = "symlink" if child.is_symlink() else "file"
            yield rel, child, kind


def fingerprint_workspace(root: PathLike,
                          exclude_paths: Sequence[PathLike] = ()) -> str:
    """SHA-256 over every file's relative path, mode, and content hash
    (symlinks contribute their target string; directories their path
    and mode).  Excluded dirs (``.git``, caches, venvs, NOVA state)
    do not contribute."""
    root_path = Path(root)
    digest = hashlib.sha256()
    if not root_path.is_dir():
        return _sha256_text("missing:%s" % root_path)
    excludes = [Path(p) for p in exclude_paths]
    for rel, path, kind in _walk(root_path, excludes):
        try:
            mode = stat.S_IMODE(os.lstat(path).st_mode)
        except OSError:
            mode = 0
        digest.update(("%s\0%s\0%o\0" % (kind, rel, mode)).encode())
        if kind == "symlink":
            try:
                digest.update(os.readlink(path).encode())
            except OSError:
                digest.update(b"<unreadable>")
        elif kind == "file":
            try:
                file_hash = hashlib.sha256()
                with open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(65536), b""):
                        file_hash.update(chunk)
                digest.update(file_hash.hexdigest().encode())
            except OSError:
                digest.update(b"<unreadable>")
        digest.update(b"\n")
    return digest.hexdigest()


def compute_diff_hash(candidate_diff: Any) -> str:
    """SHA-256 of the candidate diff text (bytes decoded as UTF-8)."""
    return _sha256_text(_diff_text(candidate_diff))


def compute_verdict_hash(verdict: Mapping[str, Any]) -> str:
    """Hash binding over the canonical verdict minus ``verdict_hash``."""
    body = {k: v for k, v in verdict.items() if k != "verdict_hash"}
    return _sha256_text(_canonical(body))


def finalize_verdict(verdict: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute ``verdict_hash`` in place after legitimate mutation.

    The verifier hashes at the end of ``verify()``, but the coding
    loop then extends findings/defects, may flip the verdict value,
    and attaches the challenge report.  Without re-hashing, every
    such stored verdict fails ``validate_verdict`` as "tampered".
    Callers that mutate a verdict must finalize it before storing;
    any mutation after finalizing still fails validation.
    """
    verdict["verdict_hash"] = compute_verdict_hash(verdict)
    return verdict


def validate_verdict_detailed(verdict: Any) -> List[str]:
    """Return tamper/schema problems with a verdict ([] == intact)."""
    problems: List[str] = []
    if not isinstance(verdict, Mapping):
        return ["verdict is not a mapping"]
    if verdict.get("schema") != VERDICT_SCHEMA:
        problems.append("schema is not %r" % VERDICT_SCHEMA)
    if verdict.get("verdict") not in ("pass", "fail", "needs_changes"):
        problems.append("verdict value %r is invalid" % verdict.get("verdict"))
    for key in ("verifier_id", "created_at", "diff_hash",
                "workspace_fingerprint_before",
                "workspace_fingerprint_after", "source_unchanged",
                "clean_copy", "checks", "findings", "defects",
                "evidence", "summary", "verdict_hash"):
        if key not in verdict:
            problems.append("missing field %r" % key)
    stored = verdict.get("verdict_hash")
    if not isinstance(stored, str) or not stored:
        problems.append("verdict_hash missing")
    elif stored != compute_verdict_hash(verdict):
        problems.append("verdict_hash mismatch (verdict was tampered with)")
    return problems


def validate_verdict(verdict: Any) -> bool:
    """True iff the verdict is intact (schema + hash binding hold)."""
    return not validate_verdict_detailed(verdict)


def verdict_valid_for(verdict: Any, candidate_diff: Any) -> bool:
    """True iff ``verdict`` is intact *and* was issued for exactly this
    candidate diff.  A changed diff invalidates the verdict; the
    verdict's pass/fail value is not judged here (see
    :func:`verdict_accepts`).  ``candidate_diff=None`` never validates:
    a verdict cannot be re-bound to an unspecified candidate."""
    if candidate_diff is None:
        return False
    if not validate_verdict(verdict):
        return False
    return verdict.get("diff_hash") == compute_diff_hash(candidate_diff)


def verdict_accepts(verdict: Any, candidate_diff: Any) -> bool:
    """True iff the verdict is intact, bound to this diff, and passes."""
    return bool(verdict_valid_for(verdict, candidate_diff)
                and verdict.get("verdict") == "pass")


# --------------------------------------------------------------------------
# Defect reproduction gating
# --------------------------------------------------------------------------

_DEFECT_ARTIFACT_KEYS = ("failing_test_artifact", "failing_test",
                         "reproduction", "artifact", "evidence")


def validate_defect(defect: Any,
                    workspace_root: Optional[PathLike] = None) -> List[str]:
    """Return gating errors for a claimed defect ([] == it counts).

    A defect counts only with ``reproduced=True`` and a failing-test
    artifact ``{path, command, exit_code != 0, output_excerpt}`` under
    one of ``failing_test_artifact``/``failing_test``/``reproduction``/
    ``artifact``/``evidence``.  Anything less is a hypothesis.
    """
    errors: List[str] = []
    if not isinstance(defect, Mapping):
        return ["defect is not a mapping"]
    if not any(isinstance(defect.get(k), str) and defect[k].strip()
               for k in ("title", "summary", "description", "message")):
        errors.append("defect needs a title/summary/description")
    severity = defect.get("severity")
    if severity is not None and str(severity).lower() not in SEVERITIES:
        errors.append("invalid severity %r" % (severity,))
    if defect.get("reproduced") is not True:
        errors.append("defect is not reproduced (reproduced must be True)")
    artifact = None
    for key in _DEFECT_ARTIFACT_KEYS:
        if isinstance(defect.get(key), Mapping):
            artifact = defect[key]
            break
    if artifact is None:
        errors.append("defect has no failing-test artifact")
        return errors
    path = artifact.get("path")
    if not isinstance(path, str) or not path.strip():
        errors.append("failing-test artifact needs a path")
    elif workspace_root is not None:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = Path(workspace_root) / candidate
        if not candidate.exists():
            errors.append("failing-test artifact path does not exist: %s"
                          % path)
    command = artifact.get("command")
    if isinstance(command, (list, tuple)):
        if not command or not all(str(part).strip() for part in command):
            errors.append("failing-test artifact command is empty")
    elif not (isinstance(command, str) and command.strip()):
        errors.append("failing-test artifact needs a command")
    exit_code = artifact.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        errors.append("failing-test artifact needs an integer exit_code")
    elif exit_code == 0:
        errors.append("failing-test artifact exit_code is 0 (test passed)")
    excerpt = artifact.get("output_excerpt")
    if not isinstance(excerpt, str) or not excerpt.strip():
        errors.append("failing-test artifact needs an output_excerpt")
    return errors


def defect_counts(defect: Any,
                  workspace_root: Optional[PathLike] = None) -> bool:
    """True iff the defect is reproduced and therefore counts."""
    return not validate_defect(defect, workspace_root)


def reproduced_defects(defects: Sequence[Any],
                       workspace_root: Optional[PathLike] = None) -> List[Any]:
    """Filter a defect list down to the ones that count."""
    return [d for d in defects or [] if defect_counts(d, workspace_root)]


# --------------------------------------------------------------------------
# Diff review
# --------------------------------------------------------------------------

def _finding(severity: str, category: str, file: Optional[str],
             line: Optional[int], message: str) -> Dict[str, Any]:
    return {"severity": severity, "category": category, "file": file,
            "line": line, "message": redact_secrets(message)}


# (pattern, severity, category, message) applied to *added* lines only.
_RISKY_PATTERNS = (
    (re.compile(r"(?<![\w.])(?:eval|exec)\s*\("), "high", "code_execution",
     "added eval()/exec() call"),
    (re.compile(r"(?<![\w.])__import__\s*\("), "medium", "code_execution",
     "added __import__() call"),
    (re.compile(r"\bshell\s*=\s*True\b"), "high", "shell_injection",
     "added subprocess shell=True"),
    (re.compile(r"\bos\.system\s*\(|\bos\.popen\s*\("), "high",
     "shell_injection", "added os.system()/os.popen() call"),
    (re.compile(r"\bpickle\.(?:loads?|Unpickler)\b|\bmarshal\.loads?\b"
                r"|\bdill\.loads?\b|\bshelve\.open\b"),
     "high", "unsafe_deserialization",
     "added unsafe deserialization (pickle/marshal/dill/shelve)"),
    (re.compile(r"\byaml\.load\s*\((?![^)]*SafeLoader)"), "high",
     "unsafe_deserialization", "added yaml.load() without SafeLoader"),
    (re.compile(r"\bverify\s*=\s*False\b"), "medium", "tls_verification",
     "added TLS verification disabled (verify=False)"),
    (re.compile(r"\bchmod\b[^\n]*\b0o?777\b|\bchmod\s+\+x\b"
                r"|\bos\.chmod\s*\([^)]*0o?777"),
     "high", "permission_widening", "added world-writable/executable chmod"),
    (re.compile(r"\bTODO\b|\bFIXME\b|\bXXX\b|\bHACK\b"), "low",
     "incomplete_work", "added TODO/FIXME marker"),
)

_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token"
    r"|secret|password|passwd|private[_-]?key|client[_-]?secret)\b"
    r"\s*[:=]\s*([\"'])([^\"']{8,})\2")
_SECRET_SHAPE_RE = re.compile(
    r"\bsk-[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{16,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{16,}|\bAKIA[0-9A-Z]{16}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}")
_PLACEHOLDER_RE = re.compile(
    r"(?i)example|changeme|placeholder|your[_-]|xxxx|\$\{|<[^>]+>"
    r"|test|dummy|fake|sample|redacted|none|null")
_SKIP_TEST_RE = re.compile(
    r"@(?:pytest\.mark|unittest)\.(?:skip|xfail)\b|\bpytest\.skip\s*\("
    r"|\bself\.skipTest\s*\(")
_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test_\w+)\s*\(")
_ASSERT_RE = re.compile(r"^\s*assert\b|^\s*self\.assert\w*\s*\(")


def _is_test_file(path: Optional[str]) -> bool:
    if not path:
        return False
    parts = Path(path).parts
    name = parts[-1] if parts else ""
    return ("tests" in parts or "test" in parts
            or (name.startswith("test_") and name.endswith(".py"))
            or name.endswith("_test.py") or name == "conftest.py")


def _is_sensitive_path(path: Optional[str]) -> Optional[Tuple[str, str]]:
    """(severity, message) if a changed path is security-sensitive."""
    if not path:
        return None
    name = Path(path).name
    if name == ".env" or name.startswith(".env."):
        return "high", "change touches an environment/secret file"
    if name.endswith((".pem", ".key", ".p12", ".pfx")) or name in (
            "id_rsa", "id_ed25519", "credentials.json"):
        return "high", "change touches a credential/key file"
    if path.startswith(".github/workflows/"):
        return "medium", "change touches CI workflow configuration"
    return None


def review_diff(candidate_diff: Any,
                policy: Optional[VerificationPolicy] = None
                ) -> List[Dict[str, Any]]:
    """Review a unified diff; return findings (never the diff content
    itself -- messages are generic and secret-redacted).

    Scope/size limits always apply; risky-pattern, deleted/weakened
    test, permission-widening, and sensitive-path findings are gated
    by ``policy.run_security``.
    """
    policy = policy or VerificationPolicy()
    diff = _diff_text(candidate_diff)
    findings: List[Dict[str, Any]] = []
    if not diff:
        return findings

    lines = diff.splitlines()
    if len(diff) > policy.max_diff_chars:
        findings.append(_finding(
            "high", "diff_size", None, None,
            "diff is %d chars, over the %d char limit"
            % (len(diff), policy.max_diff_chars)))
    if len(lines) > policy.max_diff_lines:
        findings.append(_finding(
            "high", "diff_size", None, None,
            "diff is %d lines, over the %d line limit"
            % (len(lines), policy.max_diff_lines)))

    files_seen: List[str] = []
    current: Optional[str] = None       # b/ path of the file being read
    old_path: Optional[str] = None
    deleted_file = False
    old_mode: Optional[str] = None
    new_lineno = 0
    removed_asserts: Dict[str, int] = {}
    added_asserts: Dict[str, int] = {}

    def note_file(path: Optional[str]) -> None:
        if path and path != "/dev/null" and path not in files_seen:
            files_seen.append(path)

    for raw in lines:
        if raw.startswith("diff --git "):
            current, old_path, deleted_file, old_mode = None, None, False, None
            match = re.match(r"diff --git a/(.+?) b/(.+)$", raw)
            if match:
                old_path, current = match.group(1), match.group(2)
                note_file(current)
            continue
        if raw.startswith("--- "):
            path = raw[4:].strip()
            old_path = path[2:] if path.startswith("a/") else path
            continue
        if raw.startswith("+++ "):
            path = raw[4:].strip()
            current = path[2:] if path.startswith("b/") else path
            if current == "/dev/null":
                deleted_file = True
                current = old_path
            note_file(current)
            continue
        if raw.startswith("deleted file mode"):
            deleted_file = True
            if policy.run_security and _is_test_file(old_path or current):
                findings.append(_finding(
                    "high", "deleted_tests", old_path or current, None,
                    "test file deleted"))
            continue
        if raw.startswith("old mode "):
            old_mode = raw.split()[-1]
            continue
        if raw.startswith(("new mode ", "new file mode ")):
            new_mode = raw.split()[-1]
            if policy.run_security:
                findings.extend(_mode_findings(
                    current, old_mode, new_mode,
                    is_new=raw.startswith("new file mode")))
            continue
        if raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
            if policy.run_security:
                findings.append(_finding(
                    "medium", "binary_change", current, None,
                    "binary file changed (not reviewable as text)"))
            continue
        hunk = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if hunk:
            new_lineno = int(hunk.group(1))
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            added = raw[1:]
            if policy.run_security:
                findings.extend(_added_line_findings(
                    current, new_lineno, added))
                if _is_test_file(current) and _ASSERT_RE.match(added):
                    added_asserts[current] = added_asserts.get(current, 0) + 1
            new_lineno += 1
            continue
        if raw.startswith("-") and not raw.startswith("---"):
            removed = raw[1:]
            if policy.run_security and _is_test_file(old_path or current):
                target = old_path or current
                test_def = _TEST_DEF_RE.match(removed)
                if test_def and not deleted_file:
                    findings.append(_finding(
                        "high", "deleted_tests", target, None,
                        "test function %s removed" % test_def.group(1)))
                if _ASSERT_RE.match(removed):
                    removed_asserts[target] = \
                        removed_asserts.get(target, 0) + 1
            continue
        if raw.startswith(" "):
            new_lineno += 1

    if policy.run_security:
        for path in files_seen:
            sensitive = _is_sensitive_path(path)
            if sensitive:
                findings.append(_finding(sensitive[0], "sensitive_path",
                                         path, None, sensitive[1]))
        for path, removed_count in sorted(removed_asserts.items()):
            if removed_count > added_asserts.get(path, 0):
                findings.append(_finding(
                    "high", "weakened_tests", path, None,
                    "%d assertion(s) removed, %d added (net weakening)"
                    % (removed_count, added_asserts.get(path, 0))))
    if len(files_seen) > policy.max_diff_files:
        findings.append(_finding(
            "high", "diff_scope", None, None,
            "diff touches %d files, over the %d file limit"
            % (len(files_seen), policy.max_diff_files)))

    # Dedupe (a staged+unstaged concatenation can repeat a file) and cap.
    seen = set()
    unique: List[Dict[str, Any]] = []
    for item in findings:
        key = (item["severity"], item["category"], item["file"],
               item["line"], item["message"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    if len(unique) > _MAX_FINDINGS:
        dropped = len(unique) - _MAX_FINDINGS
        unique = unique[:_MAX_FINDINGS]
        unique.append(_finding(
            "medium", "diff_review", None, None,
            "%d further finding(s) truncated" % dropped))
    return unique


def _mode_findings(path: Optional[str], old_mode: Optional[str],
                   new_mode: str, is_new: bool) -> List[Dict[str, Any]]:
    def bits(mode: Optional[str]) -> int:
        try:
            return int(str(mode)[-3:], 8) if mode else 0
        except ValueError:
            return 0
    new_bits = bits(new_mode)
    old_bits = bits(old_mode)
    findings = []
    if new_bits & 0o002:  # world-writable
        findings.append(_finding(
            "high", "permission_widening", path, None,
            "file mode %s is world-writable" % new_mode))
    elif not is_new and old_bits and (new_bits & ~old_bits) & 0o111:
        findings.append(_finding(
            "medium", "permission_widening", path, None,
            "file mode widened from %s to %s (executable bit added)"
            % (old_mode, new_mode)))
    elif is_new and new_bits & 0o111 and not _is_test_file(path):
        findings.append(_finding(
            "low", "permission_widening", path, None,
            "new file created executable (mode %s)" % new_mode))
    return findings


def _added_line_findings(path: Optional[str], lineno: int,
                         added: str) -> List[Dict[str, Any]]:
    findings = []
    for pattern, severity, category, message in _RISKY_PATTERNS:
        if pattern.search(added):
            findings.append(_finding(severity, category, path, lineno,
                                     message))
    secret = _SECRET_ASSIGN_RE.search(added)
    if secret and not _PLACEHOLDER_RE.search(secret.group(3)):
        findings.append(_finding(
            "critical", "hardcoded_secret", path, lineno,
            "hardcoded secret-looking value assigned to %s"
            % secret.group(1)))
    elif _SECRET_SHAPE_RE.search(added):
        findings.append(_finding(
            "critical", "hardcoded_secret", path, lineno,
            "added line contains a credential-shaped token"))
    if _is_test_file(path) and _SKIP_TEST_RE.search(added):
        findings.append(_finding(
            "high", "weakened_tests", path, lineno,
            "test skip/xfail marker added"))
    return findings


def _diff_stats(diff: str) -> Dict[str, int]:
    files = set()
    added = removed = 0
    for raw in diff.splitlines():
        if raw.startswith("diff --git "):
            match = re.match(r"diff --git a/(.+?) b/(.+)$", raw)
            if match:
                files.add(match.group(2))
        elif raw.startswith("+") and not raw.startswith("+++"):
            added += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            removed += 1
    return {"files": len(files), "added_lines": added,
            "removed_lines": removed, "chars": len(diff),
            "lines": len(diff.splitlines()) if diff else 0}


# --------------------------------------------------------------------------
# Subprocess plumbing
# --------------------------------------------------------------------------

def _scrubbed_env(home: Path, tmpdir: Path, pythonpath: Path) -> Dict[str, str]:
    env = {key: os.environ[key] for key in _ENV_ALLOW if key in os.environ}
    env.update({
        "HOME": str(home),
        "TMPDIR": str(tmpdir),
        "PYTHONPATH": str(pythonpath),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_PAGER": "cat",
        "PAGER": "cat",
        "GIT_EDITOR": ":",
        "GIT_SEQUENCE_EDITOR": ":",
        "GIT_SSH_COMMAND": "ssh",
        "GIT_ASKPASS": "true",
        "GIT_ATTR_NOSYSTEM": "1",
        "CI": "1",
    })
    return env


def _find_tool(name: str) -> Optional[List[str]]:
    """Argv prefix for an optional tool, or None if unavailable.

    Checks PATH, then the running interpreter's bin directory (a venv
    python invoked by absolute path may not have its bin on PATH),
    then ``python -m <module>`` for importable tools."""
    found = shutil.which(name)
    if found:
        return [found]
    sibling = Path(sys.executable).parent / name
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return [str(sibling)]
    if name in ("flake8", "mypy", "ruff") and \
            importlib.util.find_spec(name) is not None:
        return [sys.executable, "-m", name]
    return None


_COMPILE_SCRIPT = (
    "import os,sys\n"
    "skip={'.git','__pycache__','.venv','venv','node_modules',"
    "'.nova-coding-state','.nova-coding','.tox'}\n"
    "bad=[];count=0\n"
    "for base,dirs,files in os.walk('.'):\n"
    "    dirs[:]=sorted(d for d in dirs if d not in skip)\n"
    "    for name in sorted(files):\n"
    "        if not name.endswith('.py'):\n"
    "            continue\n"
    "        path=os.path.join(base,name);count+=1\n"
    "        try:\n"
    "            compile(open(path,'rb').read(),path,'exec')\n"
    "        except Exception as exc:\n"
    "            bad.append('%s: %s'%(path,exc))\n"
    "for line in bad:\n"
    "    print(line)\n"
    "print('compiled %d file(s), %d error(s)'%(count,len(bad)))\n"
    "sys.exit(1 if bad else 0)\n"
)


class IndependentVerifier:
    """Verify a candidate workspace without ever modifying it.

    ``ledger`` is an optional default evidence source (an
    :class:`EvidenceLedger` or a path to one); it is only ever read.
    ``state_root``, when given, hosts the temporary clean copy (use a
    directory outside the workspace, or inside it under a state dir --
    either way it is excluded from fingerprinting and copying).
    """

    def __init__(self, workspace_root: PathLike,
                 state_root: Optional[PathLike] = None,
                 policy: Optional[VerificationPolicy] = None,
                 ledger: Any = None,
                 verifier_id: Optional[str] = None) -> None:
        self.workspace_root = Path(workspace_root)
        self.state_root = Path(state_root) if state_root is not None else None
        self.policy = policy or VerificationPolicy()
        self.ledger = ledger
        self.verifier_id = verifier_id or (
            "nova-independent-verifier-%s" % uuid.uuid4().hex[:12])

    # -- internals ---------------------------------------------------------
    def _exclude_paths(self) -> List[Path]:
        # Only a state_root *inside* the workspace needs excluding from
        # fingerprint/copy; excluding an ancestor would prune everything.
        if self.state_root is not None and \
                _is_within(self.state_root, self.workspace_root):
            try:
                if self.state_root.resolve() != \
                        self.workspace_root.resolve():
                    return [self.state_root]
            except OSError:
                return [self.state_root]
        return []

    def _run(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str],
             timeout: float, limit: Optional[int] = None,
             keep: str = "tail") -> Dict[str, Any]:
        """Run argv (no shell) with output to a capped temp file.

        Returns at most ``limit`` bytes of output (the tail by default,
        so test summaries survive; ``keep="head"`` for diffs), plus
        ``truncated`` and, when truncated, the SHA-256 of the full
        output so callers can still bind to it exactly."""
        if limit is None:
            limit = self.policy.max_output_chars * 4
        start = time.monotonic()
        timed_out = False
        overflow = False
        with tempfile.TemporaryFile() as sink:
            try:
                proc = subprocess.Popen(
                    [str(a) for a in argv], cwd=str(cwd), env=dict(env),
                    stdout=sink, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as exc:
                return {"exit_code": None, "output": str(exc),
                        "timed_out": False, "truncated": False,
                        "output_sha256": None,
                        "duration": round(time.monotonic() - start, 3)}
            deadline = start + timeout
            while True:
                try:
                    proc.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                try:
                    if os.fstat(sink.fileno()).st_size > _OUTPUT_FILE_CAP:
                        overflow = True
                except OSError:
                    pass
                if overflow or time.monotonic() >= deadline:
                    timed_out = not overflow
                    self._kill(proc)
                    break
            size = os.fstat(sink.fileno()).st_size
            truncated = size > limit
            output_sha256 = None
            if truncated:
                digest = hashlib.sha256()
                sink.seek(0)
                for chunk in iter(lambda: sink.read(65536), b""):
                    digest.update(chunk)
                output_sha256 = digest.hexdigest()
            if keep == "head":
                sink.seek(0)
            else:
                sink.seek(max(0, size - limit))
            raw = sink.read(limit)
        output = raw.decode("utf-8", "replace")
        if overflow:
            output += "\n[output cap exceeded; process killed]"
        return {"exit_code": None if (timed_out or overflow)
                else proc.returncode,
                "output": output, "timed_out": timed_out,
                "truncated": truncated, "output_sha256": output_sha256,
                "duration": round(time.monotonic() - start, 3)}

    @staticmethod
    def _kill(proc: "subprocess.Popen[Any]") -> None:
        try:
            if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                os.killpg(os.getpgid(proc.pid), 9)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError,
                AttributeError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    def _check(self, name: str, status: str, summary: str,
               command: Optional[Sequence[str]] = None,
               exit_code: Optional[int] = None, output: str = "",
               duration: float = 0.0) -> Dict[str, Any]:
        if output:
            redacted = redact_secrets(output)
            cap = self.policy.max_output_chars
            if len(redacted) > cap:
                excerpt = ("...[truncated %d chars]\n"
                           % (len(redacted) - cap)) + redacted[-cap:]
            else:
                excerpt = redacted
        else:
            excerpt = ""
        return {"name": name, "status": status, "exit_code": exit_code,
                "summary": redact_secrets(summary),
                "output_excerpt": excerpt,
                "command": [redact_secrets(str(part))
                            for part in (command or [])],
                "duration_seconds": duration}

    def _run_check(self, name: str, argv: List[str], cwd: Path,
                   env: Mapping[str, str], ok_summary: str,
                   fail_summary: str) -> Dict[str, Any]:
        run = self._run(argv, cwd, env, self.policy.timeout)
        if run["timed_out"]:
            return self._check(
                name, "error",
                "%s timed out after %gs" % (name, self.policy.timeout),
                argv, None, run["output"], run["duration"])
        if run["exit_code"] is None:
            return self._check(name, "error", "%s could not run" % name,
                               argv, None, run["output"], run["duration"])
        status = "pass" if run["exit_code"] == 0 else "fail"
        summary = ok_summary if status == "pass" else (
            "%s (exit %d)" % (fail_summary, run["exit_code"]))
        return self._check(name, status, summary, argv, run["exit_code"],
                           run["output"], run["duration"])

    def _git_diff(self, env: Mapping[str, str]) -> Optional[str]:
        """``git diff`` (staged+unstaged vs HEAD) plus synthetic diffs
        for untracked files, or None if this is not a git repository.
        External diff/textconv drivers are disabled: repository config
        is untrusted and must not execute code during verification."""
        if not (self.workspace_root / ".git").exists():
            return None
        git = shutil.which("git")
        if not git:
            return None
        # Full hostile-repo neutralisation (A4), not just pager/diff.
        base = neutralise_git_argv([git], self.workspace_root,
                                   worktree=self.workspace_root)
        timeout = min(float(self.policy.timeout), 60.0)

        def git_out(args: List[str]) -> Optional[str]:
            run = self._run(base + args, self.workspace_root, env, timeout,
                            limit=self.policy.max_diff_chars + 65536,
                            keep="head")
            if run["exit_code"] != 0:
                return None
            if run["truncated"]:
                return run["output"] + (
                    "\n[diff truncated by verifier; full output "
                    "sha256=%s]\n" % run["output_sha256"])
            return run["output"]

        diff = git_out(["diff", "--no-ext-diff", "--no-textconv",
                        "HEAD", "--"])
        if diff is None:  # no HEAD yet (fresh repo): staged + unstaged
            staged = git_out(["diff", "--no-ext-diff", "--no-textconv",
                              "--cached", "--"]) or ""
            unstaged = git_out(["diff", "--no-ext-diff", "--no-textconv",
                                "--"]) or ""
            diff = staged + unstaged
        status = git_out(["status", "--porcelain=v1", "-z",
                          "--untracked-files=all"])
        if status:
            for entry in status.split("\0"):
                if len(entry) > 3 and entry[:2] == "??":
                    diff += self._untracked_diff(entry[3:])
        return diff

    def _untracked_diff(self, rel: str) -> str:
        path = self.workspace_root / rel
        if any(part in _EXCLUDE_DIRS for part in Path(rel).parts):
            return ""
        if not path.is_file() or path.is_symlink():
            return ""
        try:
            data = path.read_bytes()
        except OSError:
            return ""
        mode = "100755" if os.access(path, os.X_OK) else "100644"
        header = ("diff --git a/%s b/%s\nnew file mode %s\n"
                  "--- /dev/null\n+++ b/%s\n" % (rel, rel, mode, rel))
        if b"\0" in data[:8192] or len(data) > _MAX_UNTRACKED_INLINE_BYTES:
            return header + (
                "Binary files /dev/null and b/%s differ "
                "(sha256=%s bytes=%d)\n"
                % (rel, hashlib.sha256(data).hexdigest(), len(data)))
        text = data.decode("utf-8", "replace")
        body = "".join("+" + line + "\n" for line in text.splitlines())
        return header + "@@ -0,0 +1,%d @@\n" % len(text.splitlines()) + body

    def _make_clean_copy(self, dest: Path) -> Tuple[bool, List[Dict[str, Any]]]:
        """Copy the workspace to ``dest`` (exclusions applied; symlinks
        recreated only when they resolve inside the workspace)."""
        findings: List[Dict[str, Any]] = []
        root = self.workspace_root
        try:
            for rel, path, kind in _walk(root, self._exclude_paths()):
                target = dest / rel
                if kind == "dir":
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copymode(path, target)
                elif kind == "symlink":
                    resolved = Path(os.path.realpath(path))
                    if _is_within(resolved, root):
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.symlink(os.readlink(path), target)
                    else:
                        findings.append(_finding(
                            "medium", "external_symlink", rel, None,
                            "symlink points outside the workspace; "
                            "not copied"))
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
        except OSError as exc:
            findings.append(_finding(
                "critical", "clean_copy", None, None,
                "clean copy failed: %s" % exc))
            return False, findings
        return True, findings

    def _evidence(self, evidence_ledger_path: Any, diff_hash: str
                  ) -> Tuple[Dict[str, Any], bool]:
        """Return (evidence dict, chain_tampered)."""
        source = evidence_ledger_path
        if source is None:
            source = self.ledger
        evidence: Dict[str, Any] = {"ledger_chain_ok": None,
                                    "claims_checked": 0, "problems": []}
        if source is None:
            return evidence, False
        if isinstance(source, (str, os.PathLike)):
            ledger = EvidenceLedger(Path(source))
            if not Path(source).exists():
                evidence["ledger_chain_ok"] = False
                evidence["problems"].append(
                    "evidence ledger does not exist: %s" % source)
                return evidence, False
        else:
            ledger = source
        try:
            chain = ledger.verify_chain()
            entries = ledger.entries()
        except Exception as exc:  # unreadable ledger is a problem, not a crash
            evidence["ledger_chain_ok"] = False
            evidence["problems"].append(
                "evidence ledger unreadable: %s" % redact_secrets(str(exc)))
            return evidence, True
        evidence["ledger_chain_ok"] = bool(chain.ok)
        evidence["claims_checked"] = len(entries)
        for error in chain.errors:
            evidence["problems"].append("ledger chain: %s" % error)
        for entry in entries:
            extra = entry.get("extra") or {}
            bound = extra.get("diff_hash") if isinstance(extra, Mapping) \
                else None
            if bound and bound != diff_hash:
                evidence["problems"].append(
                    "entry %s is bound to a different diff_hash"
                    % entry.get("id"))
            for artifact in entry.get("artifacts") or []:
                if not isinstance(artifact, Mapping):
                    continue
                path_value = artifact.get("path")
                expected = artifact.get("sha256")
                if not path_value or not expected:
                    continue
                artifact_path = Path(str(path_value))
                if not artifact_path.is_absolute():
                    artifact_path = self.workspace_root / artifact_path
                if not artifact_path.is_file():
                    evidence["problems"].append(
                        "artifact missing for entry %s: %s"
                        % (entry.get("id"), path_value))
                    continue
                digest = hashlib.sha256()
                try:
                    with open(artifact_path, "rb") as handle:
                        for chunk in iter(lambda: handle.read(65536), b""):
                            digest.update(chunk)
                except OSError as exc:
                    evidence["problems"].append(
                        "artifact unreadable for entry %s: %s"
                        % (entry.get("id"), exc))
                    continue
                if digest.hexdigest() != expected:
                    evidence["problems"].append(
                        "artifact hash mismatch for entry %s: %s"
                        % (entry.get("id"), path_value))
        evidence["problems"] = [redact_secrets(p)
                                for p in evidence["problems"]]
        return evidence, not chain.ok

    # -- main entry point ----------------------------------------------------
    def verify(self, spec: str = "", candidate_diff: Any = None,
               evidence_ledger_path: Any = None,
               test_target: Optional[str] = None,
               defects: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
        """Verify the candidate; return the verdict dict (schema
        ``nova.verification.verdict/1``).  Never modifies the source
        workspace; all checks run in a clean copy."""
        policy = self.policy
        root = self.workspace_root
        checks: List[Dict[str, Any]] = []
        findings: List[Dict[str, Any]] = []
        hard_fail = False
        needs_changes = False

        fingerprint_before = fingerprint_workspace(
            root, self._exclude_paths())

        # Temporary area: clean copy + isolated HOME/TMPDIR for checks.
        tmp_parent: Optional[str] = None
        if self.state_root is not None:
            try:
                same = self.state_root.resolve() == root.resolve()
            except OSError:
                same = False
            if not same:
                self.state_root.mkdir(parents=True, exist_ok=True)
                tmp_parent = str(self.state_root)
        with tempfile.TemporaryDirectory(
                prefix="nova-verify-", dir=tmp_parent) as tmp:
            tmp_path = Path(tmp)
            copy_root = tmp_path / "workspace"
            home = tmp_path / "home"
            copy_root.mkdir()
            home.mkdir()
            env = _scrubbed_env(home, tmp_path, copy_root)

            # Diff under review + its binding hash.
            if candidate_diff is not None:
                diff = _diff_text(candidate_diff)
                diff_hash = compute_diff_hash(diff)
            else:
                git_diff = self._git_diff(env) if root.is_dir() else None
                if git_diff is not None:
                    diff = git_diff
                    diff_hash = compute_diff_hash(diff)
                else:
                    diff = ""
                    diff_hash = fingerprint_before

            if not root.is_dir():
                hard_fail = True
                clean_copy = False
                checks.append(self._check(
                    "clean_copy", "error",
                    "workspace does not exist: %s" % root))
                findings.append(_finding(
                    "critical", "workspace", None, None,
                    "workspace root does not exist"))
            else:
                clean_copy, copy_findings = self._make_clean_copy(copy_root)
                findings.extend(copy_findings)
                if clean_copy:
                    checks.append(self._check(
                        "clean_copy", "pass",
                        "workspace copied to an isolated clean copy"))
                else:
                    hard_fail = True
                    checks.append(self._check(
                        "clean_copy", "error", "clean copy failed"))

            if clean_copy:
                checks.extend(self._run_checks(copy_root, env, test_target))
            else:
                for name in ("tests", "compile", "lint", "typecheck"):
                    checks.append(self._check(
                        name, "skipped", "no clean copy to check"))

            # Diff review (security) -------------------------------------
            diff_findings = review_diff(diff, policy)
            findings.extend(diff_findings)
            blocking = [f for f in findings
                        if policy.is_blocking(f["severity"])]
            if not policy.run_security:
                checks.append(self._check(
                    "security", "skipped", "disabled by policy"))
            elif not diff:
                checks.append(self._check(
                    "security", "skipped",
                    "no candidate diff to review"))
            elif any(policy.is_blocking(f["severity"])
                     for f in diff_findings):
                checks.append(self._check(
                    "security", "fail",
                    "diff review found %d blocking finding(s)"
                    % sum(1 for f in diff_findings
                          if policy.is_blocking(f["severity"]))))
            else:
                checks.append(self._check(
                    "security", "pass",
                    "diff review: %d non-blocking finding(s)"
                    % len(diff_findings)))
            if blocking:
                needs_changes = True

            # Evidence -----------------------------------------------------
            evidence, chain_tampered = self._evidence(
                evidence_ledger_path, diff_hash)
            if evidence["ledger_chain_ok"] is None:
                checks.append(self._check(
                    "evidence", "skipped", "no evidence ledger supplied"))
            elif evidence["problems"]:
                checks.append(self._check(
                    "evidence", "fail",
                    "%d evidence problem(s) over %d claim(s)"
                    % (len(evidence["problems"]),
                       evidence["claims_checked"])))
                findings.append(_finding(
                    "high", "evidence", None, None,
                    "evidence verification problems: %s"
                    % "; ".join(evidence["problems"][:3])))
                if chain_tampered:
                    hard_fail = True
                else:
                    needs_changes = True
            else:
                checks.append(self._check(
                    "evidence", "pass",
                    "ledger chain intact; %d claim(s) checked"
                    % evidence["claims_checked"]))

            # Defects: only reproduced ones count -------------------------
            verdict_defects: List[Dict[str, Any]] = []
            for defect in defects or []:
                errors = validate_defect(defect)
                entry = dict(defect) if isinstance(defect, Mapping) \
                    else {"defect": redact_secrets(str(defect))}
                entry["valid"] = not errors
                entry["validation_errors"] = errors
                verdict_defects.append(entry)

        # Independence: the source must be byte-identical afterwards.
        fingerprint_after = fingerprint_workspace(
            root, self._exclude_paths())
        source_unchanged = fingerprint_before == fingerprint_after
        if source_unchanged:
            checks.append(self._check(
                "source_unchanged", "pass",
                "source workspace fingerprint unchanged"))
        else:
            hard_fail = True
            checks.append(self._check(
                "source_unchanged", "fail",
                "source workspace changed during verification"))
            findings.append(_finding(
                "critical", "source_mutation", None, None,
                "source workspace fingerprint changed during verification"))

        # Verdict from check outcomes --------------------------------------
        by_name = {c["name"]: c for c in checks}
        for name in ("tests", "compile"):
            if by_name.get(name, {}).get("status") in ("fail", "error"):
                hard_fail = True
        for name in ("lint", "typecheck"):
            if by_name.get(name, {}).get("status") in ("fail", "error"):
                needs_changes = True
        ran = [c for c in checks
               if c["name"] in ("tests", "compile", "lint", "typecheck",
                                "security")
               and c["status"] in ("pass", "fail", "error")]
        if policy.require_verification and not ran:
            needs_changes = True
            findings.append(_finding(
                "high", "verification_coverage", None, None,
                "no verification check actually ran"))

        if hard_fail:
            verdict_value = "fail"
        elif needs_changes:
            verdict_value = "needs_changes"
        else:
            verdict_value = "pass"

        passed = sum(1 for c in checks if c["status"] == "pass")
        failed = sum(1 for c in checks if c["status"] in ("fail", "error"))
        skipped = sum(1 for c in checks if c["status"] == "skipped")
        summary = (
            "%s: %d check(s) passed, %d failed, %d skipped; "
            "%d finding(s) (%d blocking); source %s"
            % (verdict_value, passed, failed, skipped, len(findings),
               sum(1 for f in findings
                   if policy.is_blocking(f["severity"])),
               "unchanged" if source_unchanged else "CHANGED"))

        verdict: Dict[str, Any] = {
            "schema": VERDICT_SCHEMA,
            "verdict": verdict_value,
            "verifier_id": self.verifier_id,
            "created_at": _now(),
            "spec_hash": _sha256_text(spec or ""),
            "diff_hash": diff_hash,
            "diff_stats": _diff_stats(diff),
            "workspace_fingerprint_before": fingerprint_before,
            "workspace_fingerprint_after": fingerprint_after,
            "source_unchanged": source_unchanged,
            "clean_copy": clean_copy,
            "checks": checks,
            "findings": findings,
            "defects": verdict_defects,
            "evidence": evidence,
            "summary": summary,
        }
        verdict["verdict_hash"] = compute_verdict_hash(verdict)
        return verdict

    def _run_checks(self, copy_root: Path, env: Mapping[str, str],
                    test_target: Optional[str]) -> List[Dict[str, Any]]:
        policy = self.policy
        checks: List[Dict[str, Any]] = []
        py_files = [rel for rel, _path, kind in _walk(copy_root)
                    if kind == "file" and rel.endswith(".py")]

        # Tests ------------------------------------------------------------
        if not policy.run_tests:
            checks.append(self._check("tests", "skipped",
                                      "disabled by policy"))
        else:
            checks.append(self._tests_check(copy_root, env, test_target))

        # Compile ------------------------------------------------------------
        if not policy.run_compile:
            checks.append(self._check("compile", "skipped",
                                      "disabled by policy"))
        elif not py_files:
            checks.append(self._check("compile", "skipped",
                                      "no Python files to compile"))
        else:
            checks.append(self._run_check(
                "compile", [sys.executable, "-c", _COMPILE_SCRIPT],
                copy_root, env, "all Python files compile",
                "Python compile errors"))

        # Lint ---------------------------------------------------------------
        if not policy.run_lint:
            checks.append(self._check("lint", "skipped",
                                      "disabled by policy"))
        elif not py_files:
            checks.append(self._check("lint", "skipped",
                                      "no Python files to lint"))
        else:
            ruff = _find_tool("ruff")
            flake8 = None if ruff else _find_tool("flake8")
            if ruff:
                checks.append(self._run_check(
                    "lint", ruff + ["check", "."], copy_root, env,
                    "ruff clean", "ruff reported problems"))
            elif flake8:
                checks.append(self._run_check(
                    "lint", flake8 + ["."], copy_root, env,
                    "flake8 clean", "flake8 reported problems"))
            else:
                checks.append(self._check(
                    "lint", "skipped",
                    "neither ruff nor flake8 is available"))

        # Typecheck ------------------------------------------------------------
        if not policy.run_typecheck:
            checks.append(self._check("typecheck", "skipped",
                                      "disabled by policy"))
        elif not py_files:
            checks.append(self._check("typecheck", "skipped",
                                      "no Python files to typecheck"))
        else:
            mypy = _find_tool("mypy")
            if mypy:
                checks.append(self._run_check(
                    "typecheck",
                    mypy + ["--no-incremental", "--ignore-missing-imports",
                            "."],
                    copy_root, env, "mypy clean",
                    "mypy reported problems"))
            else:
                checks.append(self._check(
                    "typecheck", "skipped", "mypy is not available"))
        return checks

    def _tests_check(self, copy_root: Path, env: Mapping[str, str],
                     test_target: Optional[str]) -> Dict[str, Any]:
        if importlib.util.find_spec("pytest") is None and \
                not _find_tool("pytest"):
            return self._check("tests", "skipped",
                               "pytest is not available")
        if test_target is not None:
            target = Path(test_target)
            if target.is_absolute() or ".." in target.parts:
                return self._check(
                    "tests", "error",
                    "test_target escapes the workspace: %s" % test_target)
            if not (copy_root / target).exists():
                return self._check(
                    "tests", "error",
                    "test_target does not exist: %s" % test_target)
            targets = [test_target]
        elif (copy_root / "tests").is_dir():
            targets = ["tests"]
        else:
            targets = sorted(
                rel for rel, _path, kind in _walk(copy_root)
                if kind == "file" and _is_test_file(rel)
                and rel.endswith(".py"))[:50]
            if not targets:
                return self._check("tests", "skipped",
                                   "no tests detected")
        argv = [sys.executable, "-m", "pytest", "-q",
                "-p", "no:cacheprovider"] + targets
        return self._run_check("tests", argv, copy_root, env,
                               "tests pass", "tests fail")
