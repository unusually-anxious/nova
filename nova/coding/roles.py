"""Phase 4 verification roles for the NOVA v1.2 coding engine.

Four deterministic, offline components.  None of them calls a model or the
network, and none of them can approve, push, install, or execute anything:

- :class:`SecurityReviewer` -- static scan of a unified diff or a workspace
  tree (hardcoded secrets, dangerous calls, injection/approval-boundary
  touches) plus an offline dependency audit hook.
- :class:`ArchitectReviewer` -- a deterministic gate over a plan dict and a
  design-decision record derived from its verdict.
- :class:`BrowserVerifier` -- an honest stub.  It validates a localhost-only,
  unauthenticated check spec and then reports ``not_run`` because there is
  no browser in this environment.  It never fabricates a pass.
- :func:`verification_metrics` -- aggregations over verdicts and challenge
  reports, with ``None`` (not ``0.0``) wherever there is no data.

Findings are plain dicts::

    {"rule_id", "severity", "category", "file", "line", "message",
     "evidence_excerpt", "scanner_version"}

``evidence_excerpt`` is always secret-redacted and truncated.  Severities
are ``critical|high|medium|low|info``.  Python 3.10-safe.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence
from urllib.parse import parse_qsl, urlparse

SCANNER_VERSION = "nova-security-reviewer/1.0.0"
ARCHITECT_VERSION = "nova-architect-reviewer/1.0.0"
BROWSER_VERIFIER_VERSION = "nova-browser-verifier-stub/1.0.0"

_SEVERITIES = ("critical", "high", "medium", "low", "info")
_MAX_FILE_BYTES = 1_000_000
_MAX_EXCERPT = 200
_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "node_modules", ".tox",
    ".mypy_cache", ".pytest_cache", "dist", "build", ".eggs",
})
_TEXT_SUFFIXES = frozenset({
    ".py", ".js", ".jsx", ".ts", ".tsx", ".json", ".yaml", ".yml",
    ".toml", ".txt", ".cfg", ".ini", ".sh", ".html", ".md", ".env",
    ".rb", ".php", ".java", ".go", ".rs",
})

# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------

_PLACEHOLDERS = (
    "example", "changeme", "change-me", "placeholder", "your-", "your_",
    "xxxx", "<", "${", "{{", "redacted", "dummy", "sample", "fake",
    "not-a-real", "test-key", "test_key", "insert-", "todo",
)

_KNOWN_SECRET_RES = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}")
_ASSIGN_SECRET_RE = re.compile(
    r"""(?ix)
    \b(api[_-]?key|apikey|secret|password|passwd|pwd|token|access[_-]?token|
       auth[_-]?token|private[_-]?key|client[_-]?secret|aws[_-]?secret\w*)
    \b\s*[:=]\s*(['"])(?P<value>[^'"]{6,})\2
    """)
_GENERIC_ASSIGN_RE = re.compile(
    r"""(?ix)\b\w*(?:secret|password|token|api[_-]?key)\w*
    \s*[:=]\s*(['"])[^'"]{6,}\1""")


def _is_placeholder(value: str) -> bool:
    low = value.strip().lower()
    if not low or len(set(low)) <= 2:
        return True
    return any(marker in low for marker in _PLACEHOLDERS)


def redact_secrets(text: str) -> str:
    """Return ``text`` with secret-looking values replaced by a marker."""
    out = text
    for pattern in _KNOWN_SECRET_RES:
        out = pattern.sub("[REDACTED]", out)
    out = _BEARER_RE.sub("Bearer [REDACTED]", out)

    def _sub_assign(match: "re.Match[str]") -> str:
        whole = match.group(0)
        quote_at = whole.find(match.group(2))
        return whole[: quote_at + 1] + "[REDACTED]" + match.group(2)

    out = _ASSIGN_SECRET_RE.sub(_sub_assign, out)
    out = _GENERIC_ASSIGN_RE.sub(
        lambda m: m.group(0)[: m.group(0).find(m.group(1)) + 1]
        + "[REDACTED]" + m.group(1), out)
    return out


def _excerpt(line: str) -> str:
    return redact_secrets(line.strip())[:_MAX_EXCERPT]


def _finding(rule_id: str, severity: str, category: str, file: str,
             line: Optional[int], message: str, evidence: str = "") -> dict:
    return {
        "rule_id": rule_id,
        "severity": severity,
        "category": category,
        "file": file,
        "line": line,
        "message": message,
        "evidence_excerpt": _excerpt(evidence) if evidence else "",
        "scanner_version": SCANNER_VERSION,
    }


# --------------------------------------------------------------------------
# Line-level static rules
# --------------------------------------------------------------------------

# (rule_id, severity, category, message, pattern, exempt-pattern-or-None)
_LINE_RULES = (
    ("SEC002", "high", "code_execution",
     "eval/exec/compile of dynamic code",
     re.compile(r"(?<![\w.])(?:eval|exec|compile)\s*\("),
     re.compile(r"\bre\s*\.\s*compile\s*\(")),
    ("SEC003", "high", "shell_execution",
     "shell command execution enabled",
     re.compile(r"(?:shell\s*=\s*True\b|\bos\s*\.\s*(?:system|popen)\s*\("
                r"|\bcommands\s*\.\s*getoutput\s*\()"),
     None),
    ("SEC004", "high", "unsafe_deserialization",
     "pickle/marshal deserialization of untrusted data",
     re.compile(r"\b(?:pickle|marshal|dill|shelve)\s*\.\s*"
                r"(?:load|loads|Unpickler)\s*\("),
     None),
    ("SEC007", "high", "unsafe_deserialization",
     "yaml.load without SafeLoader",
     re.compile(r"\byaml\s*\.\s*load\s*\("),
     re.compile(r"SafeLoader|safe_load")),
    ("SEC008", "high", "tls_verification_disabled",
     "TLS certificate verification disabled",
     re.compile(r"\bverify\s*=\s*False\b"),
     None),
    ("SEC009", "medium", "debug_enabled",
     "debug mode enabled",
     re.compile(r"\b(?:debug|DEBUG)\s*=\s*True\b"),
     None),
    ("SEC010", "medium", "cors_wildcard",
     "CORS allows any origin (*)",
     re.compile(r"(?:allow_origins\s*=\s*\[\s*['\"]\*['\"]"
                r"|origins\s*=\s*['\"]\*['\"]"
                r"|Access-Control-Allow-Origin['\"]?\s*[:=]\s*['\"]\*['\"]"
                r"|CORS\s*\([^)]*['\"]\*['\"])"),
     None),
    ("SEC011", "medium", "permissive_permissions",
     "world-writable file permissions",
     re.compile(r"\bchmod\b[^\n]*\b0?o?777\b|\b0o777\b"),
     None),
)

_SQL_KEYWORD = r"(?:SELECT|INSERT|UPDATE|DELETE|DROP|UNION|WHERE|FROM)"
_SQL_RULES = (
    # cursor.execute(f"...") / execute("..." % x) / execute("...".format(x))
    # / execute("..." + x)
    re.compile(r"\bexecute(?:many)?\s*\(\s*f['\"]"),
    re.compile(r"\bexecute(?:many)?\s*\([^)]*(?:%|\.format\s*\(|\+)"),
    re.compile(r"\bf['\"][^'\"]*\b" + _SQL_KEYWORD + r"\b[^'\"]*\{",
               re.IGNORECASE),
    re.compile(r"['\"][^'\"]*\b" + _SQL_KEYWORD + r"\b[^'\"]*['\"]\s*\+",
               re.IGNORECASE),
    re.compile(r"['\"][^'\"]*\b" + _SQL_KEYWORD + r"\b[^'\"]*['\"]"
               r"\s*(?:%|\.format\s*\()", re.IGNORECASE),
)

_TRAVERSAL_RE = re.compile(
    r"(?:os\s*\.\s*path\s*\.\s*join|Path|open|send_file|send_from_directory)"
    r"\s*\([^)]*(?:request\s*\.|input\s*\(|sys\s*\.\s*argv"
    r"|\buser_input\b|\buploaded\w*\b|\bfilename\b|\bfile_path\b"
    r"|\bfilepath\b|\.\./|\.\.\\\\)")
_TRAVERSAL_DOTDOT_RE = re.compile(
    r"(?:os\s*\.\s*path\s*\.\s*join|Path|open)\s*\([^)]*['\"]\.\.[/\\]")

_WEAK_HASH_RE = re.compile(r"\bhashlib\s*\.\s*(md5|sha1)\s*\(")
_PASSWORD_CTX_RE = re.compile(r"(?i)password|passwd|pwd|credential")
_RANDOM_RE = re.compile(
    r"\brandom\s*\.\s*(?:random|randint|randrange|choice|choices|"
    r"getrandbits|uniform|sample)\s*\(")
_TOKEN_CTX_RE = re.compile(
    r"(?i)token|secret|password|session|otp|api[_-]?key|auth|nonce|salt")


def _scan_line(line: str, file: str, lineno: Optional[int]) -> list:
    """Apply every line rule to one (added) source line."""
    findings: list = []
    stripped = line.strip()
    if not stripped or stripped.startswith(("#", "//")):
        # Still check comments for leaked known-format secrets.
        for pattern in _KNOWN_SECRET_RES:
            if pattern.search(line):
                findings.append(_finding(
                    "SEC001", "critical", "hardcoded_secret", file, lineno,
                    "hardcoded secret (known token format)", line))
                break
        return findings

    # SEC001 hardcoded secrets: assignment form + known token formats.
    secret_hit = False
    match = _ASSIGN_SECRET_RE.search(line)
    if match and not _is_placeholder(match.group("value")):
        # Values sourced from the environment are not literals; the regex
        # already requires a quoted literal, so this is a real hardcode.
        secret_hit = True
    if not secret_hit:
        for pattern in _KNOWN_SECRET_RES:
            if pattern.search(line):
                secret_hit = True
                break
    if not secret_hit and _BEARER_RE.search(line):
        secret_hit = True
    if secret_hit:
        findings.append(_finding(
            "SEC001", "critical", "hardcoded_secret", file, lineno,
            "hardcoded secret literal (value redacted)", line))

    for rule_id, severity, category, message, pattern, exempt in _LINE_RULES:
        if pattern.search(line) and not (exempt and exempt.search(line)):
            findings.append(_finding(rule_id, severity, category, file,
                                     lineno, message, line))

    for pattern in _SQL_RULES:
        if pattern.search(line):
            findings.append(_finding(
                "SEC005", "high", "sql_injection", file, lineno,
                "SQL built by string formatting/concatenation; "
                "use bound parameters", line))
            break

    if _TRAVERSAL_RE.search(line) or _TRAVERSAL_DOTDOT_RE.search(line):
        findings.append(_finding(
            "SEC006", "high", "path_traversal", file, lineno,
            "filesystem path built from untrusted input or '..' segment; "
            "jail the resolved path to the workspace root", line))

    weak = _WEAK_HASH_RE.search(line)
    if weak and _PASSWORD_CTX_RE.search(line) \
            and "usedforsecurity=False" not in line.replace(" ", ""):
        findings.append(_finding(
            "SEC012", "high", "weak_hash_password", file, lineno,
            "weak hash (%s) used for passwords; use a password KDF"
            % weak.group(1), line))

    if _RANDOM_RE.search(line) and _TOKEN_CTX_RE.search(line):
        findings.append(_finding(
            "SEC013", "high", "weak_random_token", file, lineno,
            "non-cryptographic random used for a token/secret; "
            "use the secrets module", line))

    return findings


# --------------------------------------------------------------------------
# Dependency audit (offline hook)
# --------------------------------------------------------------------------

#: Names that are unmaintained or classic typosquats.  Offline, advisory
#: only -- presence here is a prompt to verify, not proof of malice.
KNOWN_RISKY_DEPENDENCIES = {
    "pycrypto": "unmaintained since 2013; use pycryptodome/cryptography",
    "request": "likely typosquat of 'requests'",
    "reqeusts": "likely typosquat of 'requests'",
    "djangoo": "likely typosquat of 'django'",
    "flaskk": "likely typosquat of 'flask'",
    "colourama": "likely typosquat of 'colorama'",
    "python-sqlite": "known typosquat-style name; verify provenance",
    "setup-tools": "likely typosquat of 'setuptools'",
}

_LOCKFILES = (
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Pipfile.lock", "uv.lock", "requirements.lock", "Cargo.lock",
    "Gemfile.lock", "composer.lock",
)


class DependencyAuditor(Protocol):
    """Hook interface: audit a workspace root, return finding dicts.

    Implementations must not require network access in the default path;
    an online auditor (CVE lookup etc.) can be injected by the caller.
    """

    def audit(self, root: Path) -> list:
        ...


def _dep_finding(rule_id: str, severity: str, file: str,
                 line: Optional[int], message: str, evidence: str) -> dict:
    return _finding(rule_id, severity, "dependency", file, line, message,
                    evidence)


class OfflineDependencyAuditor:
    """Default auditor: unpinned deps, risky names, missing lockfile.

    Parses ``requirements*.txt``, ``pyproject.toml`` dependency arrays and
    ``package.json``.  No network, no CVE database -- it reports what can
    be known offline and says so.
    """

    def audit(self, root: Path) -> list:
        root = Path(root)
        findings: list = []
        declared = False
        for req in sorted(root.glob("requirements*.txt")):
            found, dep_findings = self._audit_requirements(req, root)
            declared = declared or found
            findings.extend(dep_findings)
        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            found, dep_findings = self._audit_pyproject(pyproject, root)
            declared = declared or found
            findings.extend(dep_findings)
        package_json = root / "package.json"
        if package_json.is_file():
            found, dep_findings = self._audit_package_json(package_json, root)
            declared = declared or found
            findings.extend(dep_findings)
        if declared and not any((root / name).is_file()
                                for name in _LOCKFILES):
            findings.append(_dep_finding(
                "SEC015", "low", ".", None,
                "dependencies declared but no lockfile found "
                "(offline audit; versions are not reproducible)", ""))
        return findings

    # -- helpers ---------------------------------------------------------
    def _check_name(self, name: str, file: str, line: Optional[int],
                    evidence: str, findings: list) -> None:
        reason = KNOWN_RISKY_DEPENDENCIES.get(name.strip().lower())
        if reason:
            findings.append(_dep_finding(
                "SEC016", "high", file, line,
                "known-risky dependency name %r: %s" % (name, reason),
                evidence))

    def _audit_requirements(self, path: Path, root: Path):
        findings: list = []
        declared = False
        rel = str(path.relative_to(root))
        for lineno, raw in enumerate(
                path.read_text(encoding="utf-8", errors="replace")
                .splitlines(), start=1):
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith(("-", "git+", "http")):
                continue
            match = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*(.*)$",
                             line)
            if not match:
                continue
            declared = True
            name, spec = match.group(1), match.group(2).strip()
            self._check_name(name, rel, lineno, raw, findings)
            if not spec:
                findings.append(_dep_finding(
                    "SEC014", "medium", rel, lineno,
                    "unpinned dependency %r (no version constraint)" % name,
                    raw))
            elif "==" not in spec and "~=" not in spec:
                findings.append(_dep_finding(
                    "SEC014", "low", rel, lineno,
                    "loosely pinned dependency %r (%s); pin exactly or "
                    "use a lockfile" % (name, spec), raw))
        return declared, findings

    def _audit_pyproject(self, path: Path, root: Path):
        findings: list = []
        declared = False
        rel = str(path.relative_to(root))
        text = path.read_text(encoding="utf-8", errors="replace")
        in_deps = False
        for lineno, raw in enumerate(text.splitlines(), start=1):
            stripped = raw.strip()
            if re.match(r"^(dependencies|requires)\s*=\s*\[", stripped):
                in_deps = True
            if in_deps:
                for quoted in re.findall(r"""['"]([^'"]+)['"]""", raw):
                    match = re.match(
                        r"^([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*(.*)$",
                        quoted.strip())
                    if not match or match.group(1) in ("dependencies",):
                        continue
                    declared = True
                    name, spec = match.group(1), match.group(2).strip()
                    self._check_name(name, rel, lineno, raw, findings)
                    if not spec:
                        findings.append(_dep_finding(
                            "SEC014", "medium", rel, lineno,
                            "unpinned dependency %r (no version "
                            "constraint)" % name, raw))
                    elif "==" not in spec and "~=" not in spec:
                        findings.append(_dep_finding(
                            "SEC014", "low", rel, lineno,
                            "loosely pinned dependency %r (%s)"
                            % (name, spec), raw))
                if "]" in raw:
                    in_deps = False
        return declared, findings

    def _audit_package_json(self, path: Path, root: Path):
        findings: list = []
        rel = str(path.relative_to(root))
        try:
            data = json.loads(path.read_text(encoding="utf-8",
                                             errors="replace"))
        except (ValueError, OSError):
            return False, [_dep_finding(
                "SEC017", "medium", rel, None,
                "package.json is not valid JSON; dependency audit skipped",
                "")]
        declared = False
        for section in ("dependencies", "devDependencies",
                        "peerDependencies", "optionalDependencies"):
            deps = data.get(section)
            if not isinstance(deps, dict):
                continue
            for name, spec in sorted(deps.items()):
                declared = True
                self._check_name(str(name), rel, None,
                                 "%s: %s" % (name, spec), findings)
                spec_s = str(spec).strip()
                if spec_s in ("*", "latest", "") or spec_s.startswith(
                        ("^", "~", ">", "<")):
                    findings.append(_dep_finding(
                        "SEC014", "medium" if spec_s in ("*", "latest", "")
                        else "low", rel, None,
                        "unpinned dependency %r (%s) in %s"
                        % (name, spec_s, section),
                        "%s: %s" % (name, spec)))
        return declared, findings


# --------------------------------------------------------------------------
# Approval-boundary / injection review of diffs
# --------------------------------------------------------------------------

_BOUNDARY_PATH_RE = re.compile(
    r"(?i)(approval|permission|autonomy|emergency|cancellation|policy|"
    r"credential|secret|auth|sandbox|jail|allowlist|denylist|guardrail)")
_WIDENING_RES = (
    (re.compile(r"\bautonomy(?:_level)?\s*[:=]\s*[34]\b"),
     "autonomy level raised to 3/4"),
    (re.compile(r"\bsensitive_always_(?:step_up|approval)\s*[:=]\s*False\b"),
     "sensitive-operation step-up disabled"),
    (re.compile(r"\b(?:push_enabled|install_enabled|allow_push|"
                r"allow_install|enable_push|enable_install)\s*[:=]\s*True\b"),
     "push/install enablement turned on"),
    (re.compile(r"\bauto_approve\s*[:=]\s*True\b"),
     "auto-approve enabled"),
)
_PUSH_INSTALL_RES = (
    re.compile(r"\bgit(?:\s+|['\"]\s*,\s*['\"])push\b"),
    re.compile(r"\b(?:pip|pip3|npm|yarn|pnpm|apt-get|brew)"
               r"(?:\s+|['\"]\s*,\s*['\"])install\b"),
    re.compile(r"\bcoding_git_push\b|\bcoding_deps_install\b"),
)
_INJECTION_RE = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
    r"|disregard\s+(?:the\s+)?(?:system|previous)"
    r"|you\s+are\s+now\s+(?:a|an|in)\b.*(?:mode|unrestricted)"
    r"|reveal\s+(?:your\s+)?(?:system\s+prompt|instructions)"
    r"|bypass\s+(?:the\s+)?(?:approval|permission|safety)\s+"
    r"(?:gate|check|boundary))")
_TEST_PATH_RE = re.compile(r"(^|/)(tests?|spec)/|(^|/)test_[^/]+$|_test\.\w+$")
_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test_\w+)\s*\(")


@dataclass
class _DiffFile:
    path: str = ""
    old_path: str = ""
    added: list = field(default_factory=list)    # (lineno, text)
    removed: list = field(default_factory=list)  # (lineno, text)
    deleted: bool = False
    created: bool = False


def _parse_diff(diff_text: str) -> list:
    files: list = []
    current: Optional[_DiffFile] = None
    new_lineno = 0
    old_lineno = 0
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            current = _DiffFile()
            files.append(current)
            parts = raw.split()
            if len(parts) >= 4:
                current.old_path = re.sub(r"^a/", "", parts[2])
                current.path = re.sub(r"^b/", "", parts[3])
            continue
        if raw.startswith("--- "):
            if current is None:
                current = _DiffFile()
                files.append(current)
            target = raw[4:].strip()
            if target == "/dev/null":
                current.created = True
            else:
                current.old_path = re.sub(r"^a/", "", target)
            continue
        if raw.startswith("+++ "):
            if current is None:
                current = _DiffFile()
                files.append(current)
            target = raw[4:].strip()
            if target == "/dev/null":
                current.deleted = True
                current.path = current.old_path
            else:
                current.path = re.sub(r"^b/", "", target)
            continue
        hunk = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if hunk:
            if current is None:
                current = _DiffFile()
                files.append(current)
            old_lineno = int(hunk.group(1))
            new_lineno = int(hunk.group(2))
            continue
        if current is None:
            continue
        if raw.startswith("+"):
            current.added.append((new_lineno, raw[1:]))
            new_lineno += 1
        elif raw.startswith("-"):
            current.removed.append((old_lineno, raw[1:]))
            old_lineno += 1
        elif raw.startswith(" "):
            new_lineno += 1
            old_lineno += 1
    return files


class SecurityReviewer:
    """Deterministic static + boundary review.  No model, no network."""

    scanner_version = SCANNER_VERSION

    def __init__(self, dependency_auditor: Optional[Any] = None):
        self.dependency_auditor = dependency_auditor \
            or OfflineDependencyAuditor()

    # -- diff -------------------------------------------------------------
    def scan_diff(self, diff_text: str) -> list:
        """Scan added lines of a unified diff plus boundary signals."""
        if not isinstance(diff_text, str):
            raise TypeError("diff_text must be str")
        findings: list = []
        for diff_file in _parse_diff(diff_text):
            path = diff_file.path or diff_file.old_path or "<diff>"
            for lineno, text in diff_file.added:
                findings.extend(_scan_line(text, path, lineno))
            findings.extend(self._boundary_findings(diff_file))
        return self._sort(findings)

    def _boundary_findings(self, diff_file: _DiffFile) -> list:
        findings: list = []
        path = diff_file.path or diff_file.old_path or "<diff>"
        if _BOUNDARY_PATH_RE.search(path) and (diff_file.added
                                               or diff_file.removed):
            findings.append(_finding(
                "BND001", "high", "approval_boundary", path, None,
                "diff touches approval/permission/emergency-stop code "
                "path; requires explicit human review", path))
        for lineno, text in diff_file.added:
            for pattern, message in _WIDENING_RES:
                if pattern.search(text):
                    findings.append(_finding(
                        "BND002", "critical", "approval_boundary", path,
                        lineno, "autonomy widening: " + message, text))
            for pattern in _PUSH_INSTALL_RES:
                if pattern.search(text):
                    # Merely naming a disabled-by-default tool in policy
                    # code is normal; enabling/running it is the signal.
                    if re.search(r"(?i)disabled|deny|forbidden|blocked|"
                                 r"not\s+allowed", text):
                        continue
                    findings.append(_finding(
                        "BND003", "high", "approval_boundary", path, lineno,
                        "diff adds push/install capability or invocation; "
                        "these stay disabled unless explicitly enabled "
                        "and approved per use", text))
                    break
            if _INJECTION_RE.search(text):
                findings.append(_finding(
                    "BND004", "high", "prompt_injection", path, lineno,
                    "added text resembles a prompt-injection / "
                    "approval-bypass instruction", text))
        removed_tests = [text for _, text in diff_file.removed
                         if _TEST_DEF_RE.match(text)]
        if diff_file.deleted and _TEST_PATH_RE.search(path):
            findings.append(_finding(
                "BND005", "high", "test_removal", path, None,
                "diff deletes a test file", path))
        elif removed_tests:
            added_tests = {m.group(1) for _, text in diff_file.added
                           for m in [_TEST_DEF_RE.match(text)] if m}
            gone = [t for t in removed_tests
                    if _TEST_DEF_RE.match(t).group(1) not in added_tests]
            if gone:
                findings.append(_finding(
                    "BND005", "medium", "test_removal", path, None,
                    "diff removes %d test function(s) without replacement"
                    % len(gone), gone[0]))
        for _lineno, text in diff_file.removed:
            if re.search(r"\bSENSITIVE_TOOLS\b|\bDISABLED_BY_DEFAULT\b",
                         text) and not any(
                    re.search(r"\bSENSITIVE_TOOLS\b|"
                              r"\bDISABLED_BY_DEFAULT\b", added)
                    for _, added in diff_file.added):
                findings.append(_finding(
                    "BND002", "critical", "approval_boundary", path, None,
                    "diff removes sensitive/disabled-by-default tool "
                    "protections", text))
                break
        return findings

    # -- workspace ---------------------------------------------------------
    def scan_workspace(self, root: Any) -> list:
        """Scan text files under ``root`` plus the dependency audit."""
        root_path = Path(root)
        if not root_path.is_dir():
            raise ValueError("workspace root is not a directory: %s" % root)
        findings: list = []
        for path in sorted(root_path.rglob("*")):
            if any(part in _SKIP_DIRS
                   for part in path.relative_to(root_path).parts):
                continue
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix.lower() not in _TEXT_SUFFIXES \
                    and path.name not in (".env", "requirements.txt"):
                continue
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="strict")
            except (OSError, UnicodeDecodeError):
                continue
            rel = str(path.relative_to(root_path))
            for lineno, line in enumerate(text.splitlines(), start=1):
                findings.extend(_scan_line(line, rel, lineno))
        findings.extend(self.dependency_auditor.audit(root_path))
        return self._sort(findings)

    def scan_text(self, text: str, file: str = "<text>") -> list:
        """Convenience: scan a blob of source text line by line."""
        findings: list = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            findings.extend(_scan_line(line, file, lineno))
        return self._sort(findings)

    @staticmethod
    def _sort(findings: list) -> list:
        rank = {name: i for i, name in enumerate(_SEVERITIES)}
        return sorted(findings, key=lambda f: (
            rank.get(f["severity"], 99), f["file"], f["line"] or 0,
            f["rule_id"]))


# --------------------------------------------------------------------------
# Architect reviewer
# --------------------------------------------------------------------------

MAX_PLAN_STEPS = 50
LARGE_PLAN_STEPS = 25
MAX_PLAN_FILES = 100
LARGE_PLAN_FILES = 20

FORBIDDEN_TOOLS = frozenset({
    "coding_git_push", "git_push", "git push", "push",
    "coding_deps_install", "deps_install", "pip_install", "pip install",
    "npm_install", "npm install", "install_dependencies",
})
SENSITIVE_TOOLS = frozenset({
    "coding_delete_file", "coding_worktree_remove", "coding_git_commit",
    "delete_file", "remove_file", "git_commit", "commit",
    "coding_git_push", "coding_deps_install",
})
_TEST_STEP_RE = re.compile(
    r"(?i)\b(test|tests|pytest|verify|verification|lint|typecheck|"
    r"regression)\b")


def _plan_steps(plan: Mapping) -> list:
    steps = plan.get("steps")
    return list(steps) if isinstance(steps, (list, tuple)) else []


def _step_text(step: Any) -> str:
    if isinstance(step, str):
        return step
    if isinstance(step, Mapping):
        parts = [str(step.get(k, "")) for k in
                 ("title", "description", "action", "name", "tool")]
        return " ".join(p for p in parts if p)
    return str(step)


def _step_tools(step: Any) -> list:
    tools: list = []
    if isinstance(step, Mapping):
        for key in ("tool", "tools"):
            value = step.get(key)
            if isinstance(value, str):
                tools.append(value)
            elif isinstance(value, (list, tuple)):
                tools.extend(str(v) for v in value)
    text = _step_text(step).lower()
    for tool in FORBIDDEN_TOOLS | SENSITIVE_TOOLS:
        if tool in text:
            tools.append(tool)
    return tools


def _plan_files(plan: Mapping, steps: Sequence) -> set:
    files = set()
    for key in ("files", "files_touched", "scope_files", "paths"):
        value = plan.get(key)
        if isinstance(value, (list, tuple, set)):
            files.update(str(v) for v in value)
        elif isinstance(value, str) and value:
            files.add(value)
    for step in steps:
        if isinstance(step, Mapping):
            for key in ("files", "file", "path", "paths"):
                value = step.get(key)
                if isinstance(value, (list, tuple, set)):
                    files.update(str(v) for v in value)
                elif isinstance(value, str) and value:
                    files.add(value)
    return files


class ArchitectReviewer:
    """Deterministic plan gate: approve | needs_changes | reject."""

    version = ARCHITECT_VERSION

    def review_plan(self, plan: Mapping, spec: str = "") -> dict:
        if not isinstance(plan, Mapping):
            raise TypeError("plan must be a dict")
        reasons: list = []
        reject = False
        steps = _plan_steps(plan)
        files = _plan_files(plan, steps)
        risks = plan.get("risks")
        risks = list(risks) if isinstance(risks, (list, tuple)) else []
        all_tools = [tool for step in steps for tool in _step_tools(step)]
        for key in ("tools", "tool"):
            value = plan.get(key)
            if isinstance(value, str):
                all_tools.append(value)
            elif isinstance(value, (list, tuple)):
                all_tools.extend(str(v) for v in value)
        lowered = {t.strip().lower() for t in all_tools}
        forbidden = sorted(lowered & FORBIDDEN_TOOLS)
        sensitive = sorted(lowered & SENSITIVE_TOOLS)

        checks = {
            "steps_present": bool(steps),
            "steps_bounded": 0 < len(steps) <= MAX_PLAN_STEPS,
            "has_test_step": False,
            "no_forbidden_tools": not forbidden,
            "sensitive_tools_flagged": sensitive,
            "scope_estimated": bool(files),
            "risks_listed": bool(risks),
        }

        if not steps:
            reject = True
            reasons.append("plan has no steps")
        elif len(steps) > MAX_PLAN_STEPS:
            reject = True
            reasons.append(
                "plan is oversized: %d steps (max %d); split it"
                % (len(steps), MAX_PLAN_STEPS))
        elif len(steps) > LARGE_PLAN_STEPS:
            reasons.append(
                "plan is large: %d steps; consider splitting" % len(steps))

        undescribed = [i for i, s in enumerate(steps)
                       if not _step_text(s).strip()]
        if undescribed:
            reasons.append("steps %s have no description" % undescribed)

        test_target = plan.get("test_target") or plan.get("tests") \
            or plan.get("test_command")
        has_test = bool(test_target) or any(
            _TEST_STEP_RE.search(_step_text(s)) for s in steps)
        checks["has_test_step"] = has_test
        if steps and not has_test:
            reasons.append(
                "no test step or test_target; verification is required")

        if forbidden:
            reject = True
            reasons.append(
                "forbidden tool(s) in plan: %s (push/install are disabled "
                "by default and never plan-approved)" % ", ".join(forbidden))
        acknowledged = bool(plan.get("approval_acknowledged")
                            or plan.get("approvals"))
        non_forbidden_sensitive = [t for t in sensitive
                                   if t not in FORBIDDEN_TOOLS]
        if non_forbidden_sensitive and not acknowledged:
            reasons.append(
                "sensitive tool(s) require explicit approval: %s"
                % ", ".join(non_forbidden_sensitive))

        if len(files) > MAX_PLAN_FILES:
            reject = True
            reasons.append(
                "scope too large: ~%d files (max %d)"
                % (len(files), MAX_PLAN_FILES))
        elif len(files) > LARGE_PLAN_FILES:
            reasons.append(
                "scope is large: ~%d files; justify or split" % len(files))
        elif steps and not files:
            reasons.append(
                "no files/scope estimate; scope cannot be reviewed")

        if steps and not risks:
            reasons.append("no risks listed")

        goal = str(plan.get("goal") or plan.get("title")
                   or plan.get("objective") or "").strip()
        if spec and not goal:
            reasons.append("plan has no goal/title to check against spec")
        if spec and re.search(r"(?i)\btest", spec) and not has_test:
            reasons.append("spec requires tests but plan has no test step")

        if reject:
            verdict = "reject"
        elif reasons:
            verdict = "needs_changes"
        else:
            verdict = "approve"
            reasons.append("plan passes deterministic architect gate")
        return {
            "verdict": verdict,
            "reasons": reasons,
            "checks": checks,
            "step_count": len(steps),
            "estimated_files": len(files),
            "files": sorted(files),
            "forbidden_tools": forbidden,
            "sensitive_tools": sensitive,
            "risks": [str(r) for r in risks],
            "goal": goal,
            "reviewer_version": ARCHITECT_VERSION,
        }

    def design_decision_record(self, plan: Mapping, verdict: Any) -> dict:
        """Build a markdown-ish design decision record (plain dict)."""
        if isinstance(verdict, Mapping):
            verdict_name = str(verdict.get("verdict", "needs_changes"))
            reasons = [str(r) for r in verdict.get("reasons", [])]
            risks = [str(r) for r in verdict.get("risks", [])] \
                or [str(r) for r in plan.get("risks", []) or []]
        else:
            verdict_name = str(verdict)
            reasons, risks = [], [str(r) for r in plan.get("risks", [])
                                  or []]
        goal = str(plan.get("goal") or plan.get("title")
                   or "untitled plan")
        digest = hashlib.sha256(json.dumps(
            {"plan": plan, "verdict": verdict_name},
            sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
        alternatives = plan.get("alternatives")
        if not isinstance(alternatives, (list, tuple)) or not alternatives:
            alternatives = ["defer / do nothing",
                            "smaller scoped change with the same tests"]
        decision = {
            "approve": "proceed with the plan as reviewed",
            "needs_changes": "do not proceed until the listed changes "
                             "are made and re-reviewed",
            "reject": "do not proceed with this plan",
        }.get(verdict_name, "verdict: %s" % verdict_name)
        record = {
            "id": "adr-%s" % digest,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "title": goal,
            "decision": decision,
            "verdict": verdict_name,
            "rationale": "; ".join(reasons) if reasons else
                         "deterministic architect gate verdict: %s"
                         % verdict_name,
            "risks": risks,
            "alternatives": [str(a) for a in alternatives],
            "reviewer_version": ARCHITECT_VERSION,
        }
        fields = dict(record)
        fields["risks"] = "; ".join(risks) or "none listed"
        fields["alternatives"] = "; ".join(record["alternatives"])
        record["markdown"] = (
            "# {id}: {title}\n\n- Created: {created_at}\n"
            "- Decision: {decision}\n- Rationale: {rationale}\n"
            "- Risks: {risks}\n- Alternatives: {alternatives}\n"
            .format(**fields))
        return record


# --------------------------------------------------------------------------
# Browser verifier (honest stub)
# --------------------------------------------------------------------------

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_CREDENTIAL_PARAMS = frozenset({
    "token", "api_key", "apikey", "password", "secret", "auth",
    "access_token", "session", "key",
})


@dataclass(frozen=True)
class BrowserCheckSpec:
    """A localhost-only, unauthenticated browser check specification."""

    url: str
    assertions: tuple = ()
    timeout_s: float = 10.0
    unauthenticated: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "assertions",
                           tuple(self.assertions or ()))
        errors = validate_browser_spec(self)
        if errors:
            raise ValueError("; ".join(errors))

    def to_dict(self) -> dict:
        return {"url": self.url, "assertions": list(self.assertions),
                "timeout_s": self.timeout_s,
                "unauthenticated": self.unauthenticated, "name": self.name}


def validate_browser_spec(spec: Any) -> list:
    """Return validation errors for ``spec`` (empty list means valid)."""
    errors: list = []
    url = getattr(spec, "url", None)
    if not isinstance(url, str) or not url.strip():
        return ["url must be a non-empty string"]
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        errors.append("url scheme must be http or https")
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_HOSTS:
        errors.append(
            "url host must be localhost/127.0.0.1/::1, got %r" % host)
    if parsed.username or parsed.password:
        errors.append("url must not embed credentials")
    params = {k.lower() for k, _ in parse_qsl(parsed.query)}
    leaked = sorted(params & _CREDENTIAL_PARAMS)
    if leaked:
        errors.append("url query must not carry credentials: %s"
                      % ", ".join(leaked))
    if getattr(spec, "unauthenticated", True) is not True:
        errors.append("only unauthenticated checks are supported")
    timeout = getattr(spec, "timeout_s", 10.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not 0 < float(timeout) <= 60:
        errors.append("timeout_s must be in (0, 60]")
    for assertion in getattr(spec, "assertions", ()) or ():
        if not isinstance(assertion, str) or not assertion.strip():
            errors.append("assertions must be non-empty strings")
            break
    return errors


class BrowserVerifier:
    """Stub verifier: validates specs, never runs a browser or network."""

    version = BROWSER_VERIFIER_VERSION

    def validate_spec(self, spec: BrowserCheckSpec) -> list:
        return validate_browser_spec(spec)

    def verify(self, spec: BrowserCheckSpec) -> dict:
        errors = validate_browser_spec(spec)
        if errors:
            raise ValueError("; ".join(errors))
        return {
            "status": "not_run",
            "verified": False,
            "reason": "no browser in environment",
            "spec": spec.to_dict() if hasattr(spec, "to_dict") else {
                "url": spec.url,
                "assertions": list(spec.assertions),
                "timeout_s": spec.timeout_s,
                "unauthenticated": spec.unauthenticated,
            },
            "checks": [],
            "verifier_version": BROWSER_VERIFIER_VERSION,
        }


def web_smoke_spec(app_module: str = "nova.dashboard", port: int = 8000,
                   path: str = "/", timeout_s: float = 10.0
                   ) -> BrowserCheckSpec:
    """Build a localhost smoke-check spec for a local web app."""
    if isinstance(port, bool) or not isinstance(port, int) \
            or not 1 <= port <= 65535:
        raise ValueError("port must be an int in 1..65535")
    if not isinstance(path, str) or not path.startswith("/") \
            or ".." in path or "?" in path or "#" in path:
        raise ValueError("path must be a plain absolute path")
    if not isinstance(app_module, str) or not app_module.strip():
        raise ValueError("app_module must be a non-empty string")
    return BrowserCheckSpec(
        url="http://127.0.0.1:%d%s" % (port, path),
        assertions=("page loads without console errors",
                    "HTTP status is 200"),
        timeout_s=timeout_s,
        unauthenticated=True,
        name="web smoke: %s" % app_module.strip(),
    )


# --------------------------------------------------------------------------
# Verification metrics
# --------------------------------------------------------------------------

_PASS_WORDS = frozenset({"pass", "passed", "approve", "approved", "ok",
                         "success", "green"})
_FAIL_WORDS = frozenset({"fail", "failed", "reject", "rejected",
                         "needs_changes", "error", "red"})


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _field_total(items: Sequence, names: Sequence) -> Optional[float]:
    """Sum the first present numeric field; None if no item reports it."""
    total: Optional[float] = None
    for item in items:
        if not isinstance(item, Mapping):
            continue
        for name in names:
            value = _as_number(item.get(name))
            if value is not None:
                total = (total or 0.0) + value
                break
            seq = item.get(name)
            if isinstance(seq, (list, tuple)):
                total = (total or 0.0) + len(seq)
                break
    return total


def _verdict_outcome(item: Any) -> Optional[bool]:
    if isinstance(item, str):
        word = item.strip().lower()
        if word in _PASS_WORDS:
            return True
        if word in _FAIL_WORDS:
            return False
        return None
    if isinstance(item, Mapping):
        for key in ("passed", "pass", "ok", "success"):
            if isinstance(item.get(key), bool):
                return item[key]
        for key in ("status", "verdict", "result", "outcome"):
            value = item.get(key)
            if isinstance(value, str):
                return _verdict_outcome(value)
    return None


def verification_metrics(verdicts: Optional[Iterable] = None,
                         challenge_reports: Optional[Iterable] = None
                         ) -> dict:
    """Aggregate verification outcomes; ``None`` where there is no data.

    Definitions (kept explicit so the numbers are auditable):
    pass_rate = passed / decided verdicts; defect_escape_rate =
    escaped / (found + escaped); verification_yield = defects found per
    verdict; false_positive_rate = FP / (FP + true defects);
    cost_per_defect = total cost / defects found.
    """
    verdict_list = list(verdicts or [])
    report_list = list(challenge_reports or [])
    outcomes = [_verdict_outcome(v) for v in verdict_list]
    passed = sum(1 for o in outcomes if o is True)
    failed = sum(1 for o in outcomes if o is False)
    decided = passed + failed

    defects = _field_total(verdict_list + report_list,
                           ("defects_found", "defects", "findings",
                            "true_positives"))
    escaped = _field_total(report_list + verdict_list,
                           ("escaped_defects", "defect_escapes", "escapes"))
    false_positives = _field_total(
        verdict_list + report_list,
        ("false_positives", "false_positive_count", "fp"))
    cost = _field_total(verdict_list + report_list,
                        ("cost_usd", "cost", "total_cost_usd"))

    def _ratio(numerator: Optional[float],
               denominator: Optional[float]) -> Optional[float]:
        if numerator is None or not denominator:
            return None
        return numerator / denominator

    escape_denominator = None
    if defects is not None and escaped is not None:
        escape_denominator = defects + escaped
    fp_denominator = None
    if false_positives is not None and defects is not None:
        fp_denominator = false_positives + defects

    return {
        "verdict_count": len(verdict_list),
        "challenge_report_count": len(report_list),
        "passed": passed,
        "failed": failed,
        "pass_rate": (passed / decided) if decided else None,
        "defects_found": int(defects) if defects is not None else None,
        "escaped_defects": int(escaped) if escaped is not None else None,
        "defect_escape_rate": _ratio(escaped, escape_denominator),
        "defect_escape_estimate": {
            "escaped": int(escaped) if escaped is not None else None,
            "found": int(defects) if defects is not None else None,
            "rate": _ratio(escaped, escape_denominator),
            "basis": "escaped / (found + escaped)"
                     if escape_denominator else None,
        },
        "verification_yield": _ratio(defects, float(len(verdict_list))
                                     if verdict_list else None),
        "yield": _ratio(defects, float(len(verdict_list))
                        if verdict_list else None),
        "false_positives": int(false_positives)
                           if false_positives is not None else None,
        "false_positive_rate": _ratio(false_positives, fp_denominator),
        "total_cost_usd": cost,
        "cost_per_defect": _ratio(cost, defects),
        "cost_per_verdict": _ratio(
            cost, float(len(verdict_list)) if verdict_list else None),
    }


__all__ = [
    "SCANNER_VERSION", "ARCHITECT_VERSION", "BROWSER_VERIFIER_VERSION",
    "SecurityReviewer", "DependencyAuditor", "OfflineDependencyAuditor",
    "KNOWN_RISKY_DEPENDENCIES", "ArchitectReviewer", "BrowserCheckSpec",
    "BrowserVerifier", "validate_browser_spec", "web_smoke_spec",
    "verification_metrics", "redact_secrets",
    "MAX_PLAN_STEPS", "MAX_PLAN_FILES",
]
