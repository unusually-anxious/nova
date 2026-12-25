"""Jailed coding workspace: filesystem jail + argv-only git (v1.2 Phase 2).

A :class:`CodingWorkspace` is rooted at one directory.  Every path that
crosses the API boundary is resolved against that root and rejected if it
escapes -- via ``..``, an absolute path, or a symlink pointing outside.
Git is only ever invoked as an argv list (never a shell string), with a
scrubbed environment and hooks disabled, so a hostile repository cannot
smuggle code execution or credentials through git configuration.

State that belongs to NOVA rather than the project (worktrees, the code
index, an empty hooks directory) lives under ``<root>/.nova-coding`` and
is excluded from git via ``.git/info/exclude`` -- a local, untracked
mechanism that never modifies the project's own ``.gitignore``.
"""
from __future__ import annotations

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

STATE_DIR_NAME = ".nova-coding"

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


def scrubbed_env(extra: Optional[dict] = None) -> dict:
    """Environment for subprocesses: no secrets, no git redirection."""
    env = {}
    for key, value in os.environ.items():
        if is_secret_env(key, value):
            continue
        if key in _GIT_REDIRECT_ENV:
            continue
        env[key] = value
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_DISCOVERY_ACROSS_FILESYSTEM"] = "0"
    env["GIT_PAGER"] = "cat"
    env["PAGER"] = "cat"
    if extra:
        env.update(extra)
    return env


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


class CodingWorkspace:
    """One project directory, jailed.  Construct directly for an existing
    directory, or via :meth:`init`, :meth:`open_existing`,
    :meth:`clone_local`."""

    def __init__(self, root: PathLike) -> None:
        self.root = Path(root).expanduser().resolve()
        self.state_dir = self.root / STATE_DIR_NAME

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
        hooks = self.state_dir / "hooks"
        hooks.mkdir(parents=True, exist_ok=True)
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
                 check: bool) -> dict:
        self._ensure_state()
        hooks = self.state_dir / "hooks"
        argv = [
            "git",
            "-c", f"core.hooksPath={hooks}",
            "-c", "core.fsmonitor=false",
            "-c", "core.pager=cat",
        ] + [str(a) for a in args]
        env = scrubbed_env({"GIT_CEILING_DIRECTORIES": str(self.root.parent)})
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

    def git(self, *args: Any, timeout: float = 30, check: bool = True) -> dict:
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
        return self._run_git(self.root, flat, timeout, check)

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
        # Hooks dir lives in the destination state dir; create the parent
        # state through a throwaway workspace rooted at dest's parent is
        # wrong (it would create state there), so build argv directly.
        hooks = dest_resolved / STATE_DIR_NAME / "hooks"
        argv = [
            "git", "-c", f"core.hooksPath={hooks}",
            "-c", "core.fsmonitor=false",
            "clone", "--no-hardlinks", "--",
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
]
