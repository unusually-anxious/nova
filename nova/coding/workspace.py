"""Jailed coding workspace: filesystem jail + argv-only git (v1.2 Phase 2).

A :class:`CodingWorkspace` is rooted at one directory.  Every path that
crosses the API boundary is resolved against that root and rejected if it
escapes -- via ``..``, an absolute path, or a symlink pointing outside.
Git is only ever invoked as an argv list (never a shell string), with an
allowlisted environment and hostile-repo configuration neutralised
(hooks, fsmonitor, pager/editor, filter/diff/merge drivers, ssh/askpass/
credential helpers, submodule recursion, ext transport -- see
:func:`git_neutralisation_args`), so a hostile repository executes
nothing on status/add/commit/diff/checkout.  Classification of declared
commands is a gate, not a sandbox (nova.command_classifier).

State that belongs to NOVA rather than the project (worktrees, the code
index, an empty hooks directory, backups, evidence) lives OUTSIDE the
workspace (v1.3 A4): ``$NOVA_CODING_STATE_ROOT/<root-hash>`` or the
platform state dir (``$XDG_STATE_HOME/nova-coding/<root-hash>`` /
``%LOCALAPPDATA%\\nova-coding\\<root-hash>``).  A state dir inside the
workspace would be writable by the very code/repo being contained and
could plant hooks or a forged index.  The legacy in-workspace name
``.nova-coding`` is still refused/excluded wherever it appears.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Union
from urllib.parse import unquote, urlparse

PathLike = Union[str, "os.PathLike[str]"]

STATE_DIR_NAME = ".nova-coding"  # legacy in-workspace name; refused

# Env names that must never reach a subprocess.  Deliberately broad:
# a marker anywhere in the name (MY_SECRET_VALUE, AUTH_HEADER,
# SESSION_COOKIE, DATABASE_URL) is enough -- false positives cost a
# missing env var, false negatives leak a credential.
_SECRET_ENV_MARKERS = (
    "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL",
    "AUTH", "COOKIE", "SESSION", "PRIVATE", "BEARER", "SIGNING",
    "CERTIFICATE", "DATABASE_URL", "DSN", "CONNECTION_STRING",
)
# Values that carry credentials even under an innocuous name:
# scheme://user:pass@host URLs and proxy variables.
_CREDENTIAL_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://[^/@\s]*:[^/@\s]+@")
_SECRET_VALUE_RE = re.compile(
    r"(?i)(api[_-]?key|access[_-]?token|secret|password|passwd)\s*[:=]")


def is_secret_env(name: str, value: str = "") -> bool:
    """True when env var *name*/*value* looks credential-bearing."""
    upper = str(name).upper()
    if upper.endswith("_PROXY") or upper.startswith(("AWS_", "GCP_",
                                                     "AZURE_")):
        return True
    if any(marker in upper for marker in _SECRET_ENV_MARKERS):
        return True
    # *_URL / *_URI commonly embed credentials (DATABASE_URL above is
    # explicit; REDIS_URL, AMQP_URL, ... carry passwords too).
    if upper.endswith(("_URL", "_URI")) and value and \
            _CREDENTIAL_URL_RE.match(str(value)):
        return True
    if value and _CREDENTIAL_URL_RE.match(str(value)):
        return True
    if value and _SECRET_VALUE_RE.search(str(value)):
        return True
    return False
# Git environment variables that could redirect git outside the jail.
_GIT_REDIRECT_ENV = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR",
    "GIT_NAMESPACE", "GIT_PREFIX", "GIT_CEILING_DIRECTORIES",
)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*)://")
_SCP_LIKE_RE = re.compile(r"^[^/@\s]+@[^/:\s]+:")


class CodingError(RuntimeError):
    """Any coding-workspace failure (git failure, bad input, ...)."""


class JailError(CodingError):
    """A path tried to escape the workspace root."""


# Environment allowlist (v1.3 F-C3): subprocesses inherit ONLY these
# names.  Denylist scrubbing (is_secret_env) remains as a second layer
# for explicitly supplied extras, but a novel secret name in the parent
# environment must not reach a child by default -- sentinel model keys
# included.  Secrets are never passed via env at all (agent bootstrap
# is a stdin pipe; see nova.compute.client).
ENV_ALLOWLIST = (
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE",
    "LC_MESSAGES", "TZ", "TMPDIR", "TEMP", "TMP", "TERM", "NO_COLOR",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    # Windows essentials (harmless names on POSIX if present).
    "SystemRoot", "SYSTEMROOT", "windir", "COMSPEC", "PATHEXT",
    "USERPROFILE", "APPDATA", "LOCALAPPDATA", "ProgramFiles",
    "ProgramFiles(x86)", "CommonProgramFiles", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
)
# Names that inject code/config into a child interpreter or git; an
# explicit extra carrying one is refused, never passed through.
_ENV_INJECTION_NAMES = frozenset({
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH", "PYTHONSTARTUP", "PYTHONHOME", "PYTHONPATH",
    "NODE_OPTIONS", "RUBYOPT", "PERL5OPT", "GIT_DIR", "GIT_WORK_TREE",
    "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR",
    "GIT_NAMESPACE", "GIT_PREFIX", "GIT_EXEC_PATH", "GIT_TEMPLATE_DIR",
    "GIT_SSH", "GIT_SSH_COMMAND", "GIT_EXTERNAL_DIFF", "GIT_ASKPASS",
    "SSH_ASKPASS", "GIT_CONFIG", "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS", "GIT_ATTR_SOURCE",
})


def allowlisted_env(base: Optional[dict] = None,
                    extra: Optional[dict] = None) -> dict:
    """Child env from the allowlist only (F-C3).

    ``extra`` entries are validated: secret-shaped or code-injection
    names raise CodingError (fail closed) instead of leaking.
    """
    source = os.environ if base is None else base
    env = {k: source[k] for k in ENV_ALLOWLIST
           if k in source and not is_secret_env(k, source[k])}
    for key, value in (extra or {}).items():
        if not isinstance(key, str) or not key or "=" in key \
                or "\x00" in key:
            raise CodingError(f"invalid env name {key!r}")
        if key in _ENV_INJECTION_NAMES or key.startswith(
                ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_", "DYLD_")):
            raise CodingError(
                f"env {key} injects code/config into subprocesses; refused")
        if key not in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL",
                       "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL",
                       "GIT_CEILING_DIRECTORIES") \
                and is_secret_env(key, str(value)):
            raise CodingError(
                f"env {key} looks secret-bearing; secrets are not "
                "passed via environment")
        env[key] = str(value)
    return env


def scrubbed_env(extra: Optional[dict] = None) -> dict:
    """Allowlisted environment for subprocesses (git-safe defaults).

    Historical name kept for callers; semantics are now allowlist
    (F-C3), not denylist scrubbing of the full parent environment.
    """
    env = allowlisted_env()
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_DISCOVERY_ACROSS_FILESYSTEM": "0",
        "GIT_PAGER": "cat",
        "PAGER": "cat",
        "GIT_EDITOR": ":",
        "GIT_SEQUENCE_EDITOR": ":",
        "GIT_SSH_COMMAND": "ssh",
        "GIT_ASKPASS": "true",
        "SSH_ASKPASS": "true",
        "GIT_EXTERNAL_DIFF": "",
        "GIT_ATTR_NOSYSTEM": "1",
    })
    if extra:
        # Extras go through the same validation, then may override
        # the safe defaults above only for non-injection names.
        env.update(allowlisted_env(base={}, extra=extra))
    return env


# ----------------------------------------------------------------------
# Git hostile-repo neutralisation (v1.3 A4)
# ----------------------------------------------------------------------
# Repo-local config (.git/config, config.worktree, included files) and
# attributes (.gitattributes, info/attributes) are attacker-controlled
# in a hostile repo.  Command-line -c overrides have the highest
# precedence, so every exec-capable key is pinned there.  Driver keys
# (filter.<name>.*, diff.<name>.*, merge.<name>.*,
# submodule.<name>.update) have no wildcard override, so driver names
# are enumerated from config + attributes (following include.path
# recursively, over-approximating includeIf) and each is pinned to a
# no-op.  Filter clean/smudge become identity (cat): LFS-style files
# are stored/checked out as-is rather than executing a driver --
# labelled behaviour change, not silent correctness.

_GIT_SAFE_CONFIG = (
    "core.fsmonitor=false",
    "core.pager=cat",
    "core.editor=:",
    "sequence.editor=:",
    "core.askPass=true",
    "credential.helper=",
    "core.sshCommand=ssh",
    "core.gitProxy=",
    "core.alternateRefsCommand=",
    "diff.external=",
    "merge.tool=",
    "diff.tool=",
    "commit.gpgsign=false",
    "tag.gpgsign=false",
    "log.showSignature=false",
    "gpg.program=false",
    "gpg.ssh.program=false",
    "protocol.ext.allow=never",
    "protocol.fd.allow=never",
    "submodule.recurse=false",
    "fetch.recurseSubmodules=false",
    "push.recurseSubmodules=no",
    "status.submoduleSummary=false",
    "gc.auto=0",
    "maintenance.auto=false",
    "core.untrackedCache=false",
    "core.checkStat=default",
    "transfer.fsckObjects=true",
    "fetch.fsckObjects=true",
    "receive.fsckObjects=true",
)


def _git_dir_for(root: Path) -> Optional[Path]:
    marker = root / ".git"
    if marker.is_dir():
        return marker
    if marker.is_file():
        try:
            text = marker.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        for line in text.splitlines():
            if line.startswith("gitdir:"):
                gitdir = Path(line.split(":", 1)[1].strip()).expanduser()
                if not gitdir.is_absolute():
                    gitdir = (root / gitdir).resolve()
                return gitdir
    return None


def _git_common_dir_for(root: Path) -> Optional[Path]:
    gitdir = _git_dir_for(root)
    if gitdir is None:
        return None
    common = gitdir / "commondir"
    if common.is_file():
        try:
            target = Path(common.read_text(encoding="utf-8").strip())
        except OSError:
            return gitdir
        if not target.is_absolute():
            target = (gitdir / target).resolve()
        return target
    return gitdir


_SECTION_RE = re.compile(
    r'^\s*\[\s*([A-Za-z0-9.-]+)(?:\s+"((?:[^"\\]|\\.)*)")?\s*\]')
_ATTR_DRIVER_RE = re.compile(r'\b(filter|diff|merge)=([A-Za-z0-9._-]+)')


def _enumerate_git_drivers(root: Path) -> dict:
    """Driver names from config/attributes/includes under *root*.

    Returns {kind: {name, ...}} for filter/diff/merge/submodule.
    Best-effort but over-approximate: unreadable files, includeIf
    conditions and nested .gitattributes are all treated as present.
    Bounded (files/bytes/depth) so a hostile repo cannot make
    enumeration itself a DoS.
    """
    drivers = {"filter": set(), "diff": set(), "merge": set(),
               "submodule": set()}
    gitdir = _git_dir_for(root)
    common = _git_common_dir_for(root)
    config_files: list = []
    seen: set = set()

    def add_config(path: Path, depth: int) -> None:
        if depth > 8 or len(config_files) > 64:
            return
        try:
            resolved = path.resolve()
        except OSError:
            return
        if resolved in seen or not resolved.is_file():
            return
        seen.add(resolved)
        config_files.append(resolved)
        try:
            text = resolved.read_text(encoding="utf-8",
                                      errors="replace")[:1_000_000]
        except OSError:
            return
        section = subsection = None
        for line in text.splitlines():
            match = _SECTION_RE.match(line)
            if match:
                section = match.group(1).lower()
                subsection = match.group(2)
                if section in drivers and subsection:
                    drivers[section].add(subsection)
                elif "." in section:
                    head, _, tail = section.partition(".")
                    if head in drivers and tail:
                        drivers[head].add(tail)
                continue
            stripped = line.strip()
            if section in ("include",) or (
                    section and section.startswith("includeif")):
                if stripped.lower().startswith("path"):
                    _, _, value = stripped.partition("=")
                    value = value.strip().strip('"')
                    if value:
                        inc = Path(value).expanduser()
                        if not inc.is_absolute():
                            inc = resolved.parent / inc
                        add_config(inc, depth + 1)

    if common is not None:
        add_config(common / "config", 0)
    if gitdir is not None and gitdir != common:
        add_config(gitdir / "config", 0)
        add_config(gitdir / "config.worktree", 0)
    if common is not None:
        add_config(common / "config.worktree", 0)
    # .gitmodules names submodules even without config entries.
    modules = root / ".gitmodules"
    if modules.is_file():
        add_config(modules, 0)
    # Attributes: repo root + info/attributes + nested (bounded walk,
    # never descending into .git or symlinked dirs).
    attr_files = []
    if common is not None:
        attr_files.append(common / "info" / "attributes")
    attr_files.append(root / ".gitattributes")
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in (".git", STATE_DIR_NAME)
                           and not (Path(dirpath) / d).is_symlink()]
            if ".gitattributes" in filenames:
                attr_files.append(Path(dirpath) / ".gitattributes")
            if len(attr_files) > 256:
                break
    except OSError:
        pass
    for attr in attr_files[:256]:
        try:
            if attr.is_symlink() or not attr.is_file():
                continue
            text = attr.read_text(encoding="utf-8",
                                  errors="replace")[:262_144]
        except OSError:
            continue
        for kind, name in _ATTR_DRIVER_RE.findall(text):
            if name not in ("unset", "set"):
                drivers[kind].add(name)
    return drivers


def git_neutralisation_args(root: PathLike,
                            hooks_dir: Optional[PathLike] = None,
                            worktree: Optional[PathLike] = None) -> list:
    """``-c`` argv prefix pinning every exec-capable git config key.

    Insert directly after the git program name, before the subcommand.
    ``hooks_dir`` defaults to os.devnull (no hook can be found under
    it); callers with a state dir pass their empty hooks directory.
    ``worktree`` pins core.worktree so repo config cannot redirect
    operations outside the workspace.
    """
    root_path = Path(root).expanduser()
    hooks = str(hooks_dir) if hooks_dir is not None else os.devnull
    args: list = []
    for item in (f"core.hooksPath={hooks}",
                 f"core.attributesFile={os.devnull}",
                 f"core.excludesFile={os.devnull}",
                 "init.templateDir=") + _GIT_SAFE_CONFIG:
        args += ["-c", item]
    if worktree is not None:
        args += ["-c", f"core.worktree={worktree}"]
    drivers = _enumerate_git_drivers(root_path)
    for name in sorted(drivers["filter"]):
        args += ["-c", f"filter.{name}.clean=cat",
                 "-c", f"filter.{name}.smudge=cat",
                 "-c", f"filter.{name}.process=",
                 "-c", f"filter.{name}.required=false"]
    for name in sorted(drivers["diff"]):
        args += ["-c", f"diff.{name}.command=",
                 "-c", f"diff.{name}.textconv=cat",
                 "-c", f"diff.{name}.binary=false"]
    for name in sorted(drivers["merge"]):
        # A merge driver that fails leaves a conflict (safe) instead
        # of executing repo-configured code or silently "merging".
        args += ["-c", f"merge.{name}.driver=false",
                 "-c", f"merge.{name}.name=neutralised"]
    for name in sorted(drivers["submodule"]):
        args += ["-c", f"submodule.{name}.update=none",
                 "-c", f"submodule.{name}.fetchRecurseSubmodules=false"]
    return args


def neutralise_git_argv(argv: Sequence[str], root: PathLike,
                        hooks_dir: Optional[PathLike] = None,
                        worktree: Optional[PathLike] = None) -> list:
    """Insert neutralisation into a git argv (program at argv[0]).

    Also appends --no-ext-diff/--no-textconv to diff/log/show/blame
    (belt and braces over the -c pins).  Non-git argv is returned
    unchanged.
    """
    argv = [str(a) for a in argv]
    if not argv or os.path.basename(argv[0]).lower() not in (
            "git", "git.exe"):
        return argv
    out = [argv[0]] + git_neutralisation_args(root, hooks_dir, worktree) \
        + argv[1:]
    sub = next((a for a in argv[1:] if not a.startswith("-")), None)
    if sub in ("diff", "log", "show", "blame"):
        idx = out.index(sub, 1)
        out[idx + 1:idx + 1] = ["--no-ext-diff", "--no-textconv"]
    return out


def sanitize_task_id(task_id: Any) -> str:
    """Turn an arbitrary task id into a safe branch/path component."""
    text = str(task_id).strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = text.strip(".-_")
    text = text[:64].strip(".-_")
    if not text:
        raise CodingError(f"task_id {task_id!r} has no usable characters")
    return text


def _validate_ref(ref: str, what: str = "ref") -> str:
    ref = str(ref)
    if not ref or ref.startswith("-") or any(c.isspace() for c in ref) \
            or "\x00" in ref or ".." in ref:
        raise CodingError(f"invalid {what}: {ref!r}")
    return ref


def default_state_dir(root: PathLike) -> Path:
    """Per-workspace state dir OUTSIDE the workspace (A4)."""
    resolved = Path(root).expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    override = os.environ.get("NOVA_CODING_STATE_ROOT")
    if override:
        return Path(override).expanduser().resolve() / digest
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "nova-coding" / digest
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state).expanduser() if state else \
        Path.home() / ".local" / "state"
    return base / "nova-coding" / digest


class CodingWorkspace:
    """One project directory, jailed.  Construct directly for an existing
    directory, or via :meth:`init`, :meth:`open_existing`,
    :meth:`clone_local`."""

    def __init__(self, root: PathLike,
                 state_dir: Optional[PathLike] = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.state_dir = (Path(state_dir).expanduser().resolve()
                          if state_dir is not None
                          else default_state_dir(self.root))
        if self.state_dir == self.root or \
                self.root in self.state_dir.parents:
            raise CodingError(
                "coding state dir must be outside the workspace "
                f"(state={self.state_dir}, root={self.root}); in-workspace "
                "state is writable by the repo/code being contained")

    # -- identity helpers ---------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"CodingWorkspace({str(self.root)!r})"

    def __str__(self) -> str:
        return str(self.root)

    def __fspath__(self) -> str:
        return str(self.root)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, CodingWorkspace) and self.root == other.root

    def __hash__(self) -> int:
        return hash(self.root)

    # -- jail ----------------------------------------------------------------
    def resolve(self, rel: PathLike, must_exist: bool = False) -> Path:
        """Resolve *rel* inside the jail, rejecting escapes.

        Absolute paths are always rejected (even ones pointing back
        inside), as are ``..`` traversals and symlinks whose target
        leaves the root.  ``"."`` (and ``""``) resolve to the root.
        """
        if isinstance(rel, CodingWorkspace):
            rel = rel.root
        text = os.fspath(rel)
        if "\x00" in text:
            raise JailError("path contains NUL")
        if text in ("", "."):
            candidate = self.root
        else:
            path = Path(text)
            # Reject POSIX absolute, Windows drive/UNC spellings alike.
            if path.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", text) \
                    or text.startswith("\\\\"):
                raise JailError(f"absolute path not allowed: {text!r}")
            candidate = self.root / path
        # resolve() follows symlinks for the existing prefix, which is
        # exactly what catches symlink escapes (including a symlinked
        # intermediate directory).
        resolved = candidate.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise JailError(f"path escapes workspace: {text!r}")
        if must_exist and not resolved.exists():
            raise CodingError(f"path does not exist: {text!r}")
        return resolved

    def rel(self, path: PathLike) -> str:
        """POSIX path of *path* relative to the root (``"."`` for root).

        Accepts an absolute path inside the jail or a relative path
        interpreted against the root.  Raises :class:`JailError` for
        anything outside.
        """
        text = os.fspath(path)  # type: ignore[arg-type]
        p = Path(text)
        candidate = p if p.is_absolute() else self.root / p
        resolved = candidate.resolve()
        if resolved == self.root:
            return "."
        if self.root not in resolved.parents:
            raise JailError(f"path outside workspace: {text!r}")
        return resolved.relative_to(self.root).as_posix()

    # -- state dir ------------------------------------------------------------
    def _ensure_state(self) -> Path:
        if self.state_dir.is_symlink():
            raise CodingError("coding state dir is a symlink; refused")
        hooks = self.state_dir / "hooks"
        if hooks.is_symlink():
            raise CodingError("coding hooks dir is a symlink; refused")
        hooks.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            for directory in (self.state_dir, hooks):
                try:
                    os.chmod(directory, 0o700)
                except OSError:
                    pass
        # Hooks dir must stay empty: anything planted there would be
        # found by git despite hooksPath pointing at "our" dir.
        for child in hooks.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
        self._exclude_state_from_git()
        return self.state_dir

    def _git_common_dir(self) -> Optional[Path]:
        git_marker = self.root / ".git"
        if git_marker.is_dir():
            return git_marker
        if git_marker.is_file():
            try:
                text = git_marker.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            for line in text.splitlines():
                if line.startswith("gitdir:"):
                    gitdir = Path(line.split(":", 1)[1].strip())
                    if not gitdir.is_absolute():
                        gitdir = (self.root / gitdir).resolve()
                    common = gitdir / "commondir"
                    if common.is_file():
                        try:
                            target = Path(
                                common.read_text(encoding="utf-8").strip())
                        except OSError:
                            return gitdir
                        if not target.is_absolute():
                            target = (gitdir / target).resolve()
                        return target
                    return gitdir
        return None

    def _exclude_state_from_git(self) -> None:
        common = self._git_common_dir()
        if common is None:
            return
        try:
            info = common / "info"
            info.mkdir(parents=True, exist_ok=True)
            exclude = info / "exclude"
            existing = ""
            if exclude.exists():
                existing = exclude.read_text(encoding="utf-8", errors="replace")
            entry = STATE_DIR_NAME + "/"
            if entry not in existing.splitlines():
                with open(exclude, "a", encoding="utf-8") as handle:
                    if existing and not existing.endswith("\n"):
                        handle.write("\n")
                    handle.write(entry + "\n")
        except OSError:
            # Exclusion is a courtesy; status filtering still applies.
            pass

    # -- git ------------------------------------------------------------------
    def is_git_repo(self) -> bool:
        return (self.root / ".git").exists()

    def _run_git(self, cwd: Path, args: Sequence[str], timeout: float,
                 check: bool,
                 env_extra: Optional[dict] = None) -> dict:
        self._ensure_state()
        hooks = self.state_dir / "hooks"
        flat = [str(a) for a in args]
        # Caller-supplied global options / helper-exec flags are
        # refused: neutralisation -c pins must not be overridable by
        # a later -c in the same argv (last one wins in git).
        sub = None
        for arg in flat:
            if sub is None and not arg.startswith("-"):
                sub = arg
                continue
            if sub is None and arg.startswith("-"):
                raise CodingError(
                    f"git global option {arg!r} refused; neutralisation "
                    "owns global config")
            name = arg.split("=", 1)[0]
            if name in ("--upload-pack", "--receive-pack", "--exec") \
                    or arg.startswith(("ext::", "fd::")):
                raise CodingError(f"git flag {name} executes a helper")
        if sub == "config" and not (
                len(flat) == 3
                and flat[1] in ("user.name", "user.email")):
            # Only identity config may be written through here; every
            # other key is potentially exec-capable (hooksPath,
            # fsmonitor, filter drivers, ...).
            raise CodingError(
                "git config is limited to user.name/user.email through "
                "CodingWorkspace.git")
        if sub in ("clone", "fetch", "pull", "ls-remote",
                   "daemon", "instaweb", "credential"):
            raise CodingError(
                f"git {sub} is not available through CodingWorkspace.git")
        argv = neutralise_git_argv(
            ["git"] + flat, self.root, hooks_dir=hooks,
            worktree=cwd if Path(cwd).resolve() in (
                self.root, self._worktrees_dir().resolve())
            or self._worktrees_dir().resolve()
            in Path(cwd).resolve().parents else self.root)
        extra = {"GIT_CEILING_DIRECTORIES": str(self.root.parent)}
        if env_extra:
            extra.update(env_extra)
        env = scrubbed_env(extra)
        try:
            proc = subprocess.run(
                argv, cwd=str(cwd), env=env, timeout=timeout,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace",
            )
        except FileNotFoundError as exc:
            raise CodingError("git executable not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise CodingError(
                f"git {' '.join(str(a) for a in args)} timed out "
                f"after {timeout}s") from exc
        result = {
            "exit_code": proc.returncode,
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
        }
        if check and proc.returncode != 0:
            detail = (result["stderr"] or result["stdout"]).strip()
            raise CodingError(
                f"git {' '.join(str(a) for a in args)} failed "
                f"(exit {proc.returncode}): {detail[:2000]}")
        return result

    def git(self, *args: Any, timeout: float = 30, check: bool = True,
            env_extra: Optional[dict] = None) -> dict:
        """Run git argv-only inside the root; returns
        ``{exit_code, stdout, stderr}``.  A single list/tuple argument is
        accepted as the argv.  Raises :class:`CodingError` on timeout or
        (with ``check``) non-zero exit."""
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            args = tuple(args[0])
        flat = [str(a) for a in args]
        if not flat:
            raise CodingError("git requires at least one argument")
        if any("\x00" in a for a in flat):
            raise CodingError("git argument contains NUL")
        if not self.root.is_dir():
            raise CodingError(f"workspace root does not exist: {self.root}")
        return self._run_git(self.root, flat, timeout, check,
                             env_extra=env_extra)

    def status_porcelain(self) -> List[str]:
        """``git status --porcelain`` lines, excluding NOVA state."""
        if not self.is_git_repo():
            raise CodingError(f"not a git repository: {self.root}")
        out = self.git("status", "--porcelain=v1")["stdout"]
        lines = []
        for line in out.splitlines():
            if not line.strip():
                continue
            path_part = line[3:] if len(line) > 3 else ""
            # Rename entries look like "old -> new"; check the new path.
            check_path = path_part.split(" -> ")[-1].strip().strip('"')
            if check_path == STATE_DIR_NAME or \
                    check_path.startswith(STATE_DIR_NAME + "/"):
                continue
            lines.append(line)
        return lines

    def is_dirty(self) -> bool:
        return bool(self.status_porcelain())

    # -- constructors -----------------------------------------------------------
    @classmethod
    def init(cls, root: PathLike, name: Optional[str] = None) -> "CodingWorkspace":
        """Create (or adopt) a project at *root* and ``git init`` it.

        If *name* is given, the project is created at ``root/name``;
        *name* must be a single path component.
        """
        base = Path(root).expanduser()
        if name is not None:
            if not _NAME_RE.match(str(name)):
                raise CodingError(f"invalid project name: {name!r}")
            base = base / str(name)
        base.mkdir(parents=True, exist_ok=True)
        ws = cls(base)
        ws._ensure_state()
        if not ws.is_git_repo():
            result = ws.git("init", "-b", "main", check=False)
            if result["exit_code"] != 0:
                # Older git without -b: init, then point HEAD at main.
                ws.git("init")
                ws.git("symbolic-ref", "HEAD", "refs/heads/main",
                       check=False)
            ws._exclude_state_from_git()
        return ws

    # Spec alias: init_project(root[, name]).
    @classmethod
    def init_project(cls, root: PathLike,
                     name: Optional[str] = None) -> "CodingWorkspace":
        return cls.init(root, name=name)

    @classmethod
    def open_existing(cls, root: PathLike) -> "CodingWorkspace":
        path = Path(root).expanduser()
        if not path.exists():
            raise CodingError(f"workspace does not exist: {root!r}")
        if not path.is_dir():
            raise CodingError(f"workspace is not a directory: {root!r}")
        return cls(path)

    @classmethod
    def clone_local(cls, source: PathLike,
                    dest_root: PathLike) -> "CodingWorkspace":
        """Clone a *local* repository into *dest_root* (a new root).

        URLs are rejected outright except ``file://`` (converted to a
        plain path); scp-style ``user@host:path`` is rejected too.  This
        is deliberately not a network operation.
        """
        src_text = os.fspath(source)  # type: ignore[arg-type]
        match = _SCHEME_RE.match(src_text)
        if match:
            if match.group(1).lower() != "file":
                raise CodingError(
                    f"clone_local only accepts local paths, not URLs: "
                    f"{src_text!r}")
            parsed = urlparse(src_text)
            if parsed.netloc not in ("", "localhost"):
                raise CodingError(
                    f"file:// URL with remote host rejected: {src_text!r}")
            src_path = Path(unquote(parsed.path))
        elif _SCP_LIKE_RE.match(src_text):
            raise CodingError(
                f"clone_local only accepts local paths, not URLs: "
                f"{src_text!r}")
        else:
            src_path = Path(src_text).expanduser()
        if not src_path.exists():
            raise CodingError(f"clone source does not exist: {src_text!r}")
        src_resolved = src_path.resolve()

        dest = Path(dest_root).expanduser()
        dest_resolved = dest.resolve()
        if dest_resolved == src_resolved or \
                src_resolved in dest_resolved.parents:
            raise CodingError("clone destination must not be inside source")
        if dest.exists() and any(dest.iterdir()):
            raise CodingError(
                f"clone destination exists and is not empty: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        ws = cls(dest_resolved)
        ws._ensure_state()
        hooks = ws.state_dir / "hooks"
        # Enumerate drivers from the SOURCE repo (its config/attrs are
        # the hostile input); clone checkout must execute none of it.
        argv = ["git"] + git_neutralisation_args(
            src_resolved, hooks_dir=hooks) + [
            "clone", "--no-hardlinks", "--no-recurse-submodules", "--",
            str(src_resolved), str(dest_resolved),
        ]
        try:
            proc = subprocess.run(
                argv, cwd=str(dest.parent), env=scrubbed_env(), timeout=120,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace",
            )
        except FileNotFoundError as exc:
            raise CodingError("git executable not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise CodingError("git clone timed out") from exc
        if proc.returncode != 0:
            raise CodingError(
                f"git clone failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[:2000]}")
        ws._ensure_state()
        return ws

    # -- worktrees --------------------------------------------------------------
    def _worktrees_dir(self) -> Path:
        return self.state_dir / "worktrees"

    def worktree_create(self, task_id: Any, base: str = "HEAD") -> dict:
        """Create branch ``nova/<task>`` in a linked worktree under the
        state dir.  Refuses a dirty main tree and existing branch/path."""
        if not self.is_git_repo():
            raise CodingError(f"not a git repository: {self.root}")
        safe = sanitize_task_id(task_id)
        branch = f"nova/{safe}"
        path = self._worktrees_dir() / safe
        base = _validate_ref(base, "base ref")
        if self.status_porcelain():
            raise CodingError(
                "working tree is dirty; commit or stash before "
                "creating a worktree")
        if path.exists():
            raise CodingError(f"worktree path already exists: {path}")
        existing = self.git(
            "show-ref", "--verify", "--quiet", f"refs/heads/{branch}",
            check=False)
        if existing["exit_code"] == 0:
            raise CodingError(f"branch already exists: {branch}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.git("worktree", "add", "-b", branch, str(path), base)
        return {"path": str(path), "branch": branch}

    def worktree_list(self) -> List[dict]:
        """Managed worktrees (under the state dir), as
        ``{task_id, path, branch, head}`` dicts."""
        if not self.is_git_repo():
            return []
        out = self.git("worktree", "list", "--porcelain",
                       check=False)["stdout"]
        managed_root = self._worktrees_dir().resolve()
        entries: List[dict] = []
        current: dict = {}

        def flush() -> None:
            if not current.get("path"):
                return
            p = Path(current["path"]).resolve()
            if p.parent == managed_root or managed_root in p.parents:
                entries.append({
                    "task_id": p.name,
                    "path": str(p),
                    "branch": current.get("branch"),
                    "head": current.get("head"),
                })

        for line in out.splitlines():
            if not line.strip():
                flush()
                current = {}
            elif line.startswith("worktree "):
                current["path"] = line[len("worktree "):].strip()
            elif line.startswith("HEAD "):
                current["head"] = line[len("HEAD "):].strip()
            elif line.startswith("branch "):
                ref = line[len("branch "):].strip()
                current["branch"] = ref[len("refs/heads/"):] \
                    if ref.startswith("refs/heads/") else ref
        flush()
        entries.sort(key=lambda e: e["path"])
        return entries

    def worktree_remove(self, task_id: Any, force: bool = False) -> dict:
        """Remove a managed worktree.  The branch is kept (it may hold
        unmerged work).  Refuses a dirty worktree unless ``force``."""
        safe = sanitize_task_id(task_id)
        path = self._worktrees_dir() / safe
        listed = {e["task_id"]: e for e in self.worktree_list()}
        if safe not in listed and not path.exists():
            raise CodingError(f"no such worktree: {task_id!r}")
        if not force and path.is_dir():
            result = self._run_git(
                path, ["status", "--porcelain=v1"], timeout=30, check=False)
            dirty = [
                line for line in result["stdout"].splitlines()
                if line.strip()
                and not (line[3:].strip().strip('"') == STATE_DIR_NAME
                         or line[3:].strip().strip('"').startswith(
                             STATE_DIR_NAME + "/"))
            ]
            if dirty:
                raise CodingError(
                    f"worktree {safe!r} is dirty; pass force=True to "
                    f"remove it anyway")
        args = ["worktree", "remove"]
        if force:
            args.append("--force")
        args.append(str(path))
        self.git(*args)
        branch = listed.get(safe, {}).get("branch") or f"nova/{safe}"
        return {"path": str(path), "branch": branch, "removed": True}


class WorkspaceRegistry:
    """Named workspaces persisted as JSON with atomic writes.

    The file is a plain ``{name: root}`` mapping (a wrapped
    ``{"workspaces": {...}}`` mapping is also understood on load).
    """

    def __init__(self, path: PathLike) -> None:
        p = Path(path).expanduser()
        if p.is_dir():
            p = p / "workspaces.json"
        self.path = p
        self._lock = threading.Lock()

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CodingError(
                f"cannot read workspace registry {self.path}: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("workspaces"), dict):
            data = data["workspaces"]
        if not isinstance(data, dict):
            raise CodingError(f"corrupt workspace registry: {self.path}")
        return {str(k): str(v) for k, v in data.items()}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=".registry-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _validate_name(name: Any) -> str:
        text = str(name)
        if not _NAME_RE.match(text):
            raise CodingError(f"invalid workspace name: {name!r}")
        return text

    def register(self, name: str, root: PathLike) -> dict:
        """Register (or update) *name* -> *root*.  Returns the entry."""
        name = self._validate_name(name)
        root_path = Path(os.fspath(root)).expanduser()  # type: ignore[arg-type]
        if isinstance(root, CodingWorkspace):
            root_path = root.root
        resolved = str(root_path.resolve())
        with self._lock:
            data = self._load()
            data[name] = resolved
            self._save(data)
        return {"name": name, "root": resolved}

    def get(self, name: str) -> CodingWorkspace:
        """The registered workspace.  Raises :class:`CodingError` if
        *name* is unknown.  (``str(ws)`` / ``Path(ws)`` give the root.)"""
        name = self._validate_name(name)
        data = self._load()
        if name not in data:
            raise CodingError(f"unknown workspace: {name!r}")
        return CodingWorkspace(data[name])

    def list(self) -> List[dict]:
        data = self._load()
        return [{"name": name, "root": data[name]} for name in sorted(data)]

    def remove(self, name: str) -> bool:
        """Remove *name*; True if it was registered, False otherwise."""
        name = self._validate_name(name)
        with self._lock:
            data = self._load()
            if name not in data:
                return False
            del data[name]
            self._save(data)
            return True

    # Friendly aliases other callers tend to reach for.
    def names(self) -> List[str]:
        return [entry["name"] for entry in self.list()]

    def __contains__(self, name: object) -> bool:
        return str(name) in self._load()


__all__ = [
    "CodingError", "JailError", "CodingWorkspace", "WorkspaceRegistry",
    "STATE_DIR_NAME", "sanitize_task_id", "scrubbed_env", "is_secret_env",
    "allowlisted_env", "ENV_ALLOWLIST", "default_state_dir",
    "git_neutralisation_args", "neutralise_git_argv",
]
