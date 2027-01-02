"""Code section dashboard routes (Part A of the Code/API-key/vision bundle).

A Claude Code-shaped surface over the existing coding engine: a persisted
session transcript (user / plan / tool rows / diffs / tests / approvals),
plan-first for non-trivial tasks reusing the autonomy ``plan_review``
state, per-file diff approve/reject with byte-identical revert, inline
approvals showing exact full parameters, slash commands, ``@file``
mentions, a token/cost meter, and Stop.

No new agent loop: execution is a durable coding job run by the same
production worker wiring as the developer dashboard
(``nova.dev_dashboard.build_worker_loop`` -> ``ProductionLoop.run``).
Session state lives in its own additive SQLite file
(``<data_dir>/code_sessions.db``) so the core schema version is
untouched and a refresh restores transcript + pending plan/diffs/
approvals.

Security posture (extends, never weakens, ``nova.dashboard``):

- Every route requires an authenticated session (``get_actor`` injected);
  mutations route through ``AuthorizationService.check`` and anything
  that executes, edits, commits, pushes or spends model budget is
  force-sensitive (step-up bound to exact params; loopback auto-session
  keeps Kai's no-popup localhost policy, proxied/non-loopback sessions
  keep full step-up -- M1 unchanged).
- Workspaces are allowlisted exactly like the dev explorer (operator
  registry + demo workspace), plus workspaces created here under
  ``<data_dir>/code-workspaces/``.  Arbitrary paths are refused, and
  every file path inside a workspace goes through the Phase 2 jail.
- Push/install/delete/network stay explicit per-action approvals with
  exact full parameters shown; push additionally refuses protected
  branches (GitOps) and is never force.  A "done" claim requires real
  test evidence from the job or a ``/test`` run.
- Repo/model/log content is untrusted: payloads are secret-redacted and
  length-capped (approval parameters are the exception -- full redacted
  text, collapsed in the UI, never truncated for length: M5).
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse

from nova.coding.jobs import JobStore, redact_secrets
from nova.coding.workspace import CodingError, CodingWorkspace, JailError

__all__ = [
    "CodeSessionStore", "build_code_worker", "is_nontrivial",
    "parse_mentions", "register_code_routes",
]

_MAX_TEXT = 20000
_MAX_DIFF = 50000
_SNAPSHOT_MAX_FILES = 3000
_SNAPSHOT_MAX_FILE = 2_000_000
_SNAPSHOT_MAX_TOTAL = 32_000_000
_SKIP_DIRS = {".git", ".nova-coding", "__pycache__", ".venv", "venv",
              "node_modules", ".pytest_cache", ".mypy_cache",
              ".ruff_cache", ".tox"}
_SECRET_INLINE = re.compile(
    r"(?i)\b(api[_-]?key|secret|token|password|passwd|authorization)\b"
    r"(\s*[:=]\s*)(\S+)")
_MENTION_RE = re.compile(r"(?<![\w@])@([A-Za-z0-9_./\-]+)")
_REMOTE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_NONTRIVIAL_RE = re.compile(
    r"\b(build|create|implement|refactor|rewrite|redesign|migrate|"
    r"add|feature|expense|tracker|app|application|system|multiple|"
    r"several|across|all files|whole|entire|new project)\b",
    re.IGNORECASE)
SLASH_COMMANDS = ("/plan", "/test", "/diff", "/status", "/commit",
                  "/push", "/stop")
# Slash commands that only read (or stop) state: write-level auth is
# enough.  Everything else executes/edits/spends -> step-up.
_READ_ONLY_SLASH = {"/diff", "/status", "/stop"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cap(value: Any, limit: int = _MAX_TEXT) -> Any:
    """Redact + cap untrusted payloads before they reach the browser."""
    value = redact_secrets(value)
    if isinstance(value, str):
        return _SECRET_INLINE.sub(r"\1\2[redacted]", value)[:limit]
    if isinstance(value, dict):
        return {str(k): _cap(v, limit) for k, v in list(value.items())[:200]}
    if isinstance(value, (list, tuple)):
        return [_cap(v, limit) for v in list(value)[:500]]
    return value


def is_nontrivial(text: str, mentions: Optional[list] = None) -> bool:
    """Plan-first heuristic: long, multi-line, multi-file, or
    build-shaped tasks get a plan; a one-line typo fix runs directly."""
    text = (text or "").strip()
    if len(mentions or []) >= 2:
        return True
    if len(text) > 80 or "\n" in text:
        return True
    return bool(_NONTRIVIAL_RE.search(text))


def parse_mentions(text: str) -> list[str]:
    """``@path`` mentions, de-duplicated, order preserved."""
    seen: list[str] = []
    for match in _MENTION_RE.findall(text or ""):
        path = match.rstrip(".,;:)")
        if path and path not in seen:
            seen.append(path)
    return seen


def build_code_worker(core):
    """Production claiming-worker loop (same factory as the dev
    dashboard).  Module-level so tests can substitute a scripted worker
    -- labelled as such -- without weakening auth/step-up checks."""
    from nova.dev_dashboard import build_worker_loop
    return build_worker_loop(core)


# ---------------------------------------------------------------------------
# Session store (own additive SQLite file; core schema untouched)
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS code_sessions(
  id TEXT PRIMARY KEY,
  workspace_root TEXT NOT NULL,
  workspace_name TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'idle',
  goal_id TEXT,
  job_id TEXT,
  pending_plan_json TEXT,
  usage_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS code_events(
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_code_events_session
  ON code_events(session_id, id);
CREATE TABLE IF NOT EXISTS code_file_changes(
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  path TEXT NOT NULL,
  change_kind TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  diff TEXT NOT NULL DEFAULT '',
  diff_truncated INTEGER NOT NULL DEFAULT 0,
  before_b64 TEXT,
  before_mode INTEGER,
  after_hash TEXT,
  revertible INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_code_changes_session
  ON code_file_changes(session_id, created_at);
CREATE TABLE IF NOT EXISTS code_approvals(
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  params_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  result_json TEXT,
  created_at TEXT NOT NULL,
  decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_code_approvals_session
  ON code_approvals(session_id, created_at);
"""


class CodeSessionStore:
    """Persisted Code sessions/transcript/diffs/approvals."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path),
                                     check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- sessions ------------------------------------------------------
    def create_session(self, workspace_root: str, workspace_name: str,
                       title: str = "") -> dict:
        sid = uuid.uuid4().hex
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO code_sessions(id, workspace_root,"
                " workspace_name, title, status, created_at, updated_at)"
                " VALUES(?,?,?,?, 'idle', ?, ?)",
                (sid, workspace_root, workspace_name, title[:200],
                 now, now))
            self._conn.commit()
        return self.get_session(sid)

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM code_sessions WHERE id = ?",
                (session_id,)).fetchone()
        return self._session_dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM code_sessions ORDER BY updated_at DESC,"
                " rowid DESC LIMIT ?", (max(1, min(limit, 200)),)).fetchall()
        return [self._session_dict(r) for r in rows]

    @staticmethod
    def _session_dict(row: sqlite3.Row) -> dict:
        out = dict(row)
        for key in ("pending_plan_json", "usage_json"):
            raw = out.pop(key, None)
            name = key.removesuffix("_json")
            try:
                out[name] = json.loads(raw) if raw else (
                    None if name == "pending_plan" else {})
            except (TypeError, ValueError):
                out[name] = None if name == "pending_plan" else {}
        return out

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {"status", "goal_id", "job_id", "title"}
        sets, params = [], []
        for key, value in fields.items():
            if key == "pending_plan":
                sets.append("pending_plan_json = ?")
                params.append(json.dumps(value) if value is not None
                              else None)
            elif key == "usage":
                sets.append("usage_json = ?")
                params.append(json.dumps(value or {}))
            elif key in allowed:
                sets.append(f"{key} = ?")
                params.append(value)
        if not sets:
            return
        sets.append("updated_at = ?")
        params.append(_now_iso())
        params.append(session_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE code_sessions SET {', '.join(sets)} WHERE id = ?",
                params)
            self._conn.commit()

    # -- transcript events ----------------------------------------------
    def add_event(self, session_id: str, kind: str,
                  payload: Optional[dict] = None) -> dict:
        now = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO code_events(session_id, kind, payload_json,"
                " created_at) VALUES(?,?,?,?)",
                (session_id, kind, json.dumps(payload or {}, default=str),
                 now))
            self._conn.execute(
                "UPDATE code_sessions SET updated_at = ? WHERE id = ?",
                (now, session_id))
            self._conn.commit()
            event_id = cur.lastrowid
        return {"id": event_id, "kind": kind, "payload": payload or {},
                "created_at": now}

    def events(self, session_id: str, after: int = 0,
               limit: int = 500) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM code_events WHERE session_id = ? AND id > ?"
                " ORDER BY id LIMIT ?",
                (session_id, after, max(1, min(limit, 1000)))).fetchall()
        out = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                payload = {}
            out.append({"id": row["id"], "kind": row["kind"],
                        "payload": payload,
                        "created_at": row["created_at"]})
        return out

    # -- file changes -----------------------------------------------------
    def add_change(self, session_id: str, change: dict) -> dict:
        cid = uuid.uuid4().hex[:16]
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO code_file_changes(id, session_id, path,"
                " change_kind, status, diff, diff_truncated, before_b64,"
                " before_mode, after_hash, revertible, created_at)"
                " VALUES(?,?,?,?,'pending',?,?,?,?,?,?,?)",
                (cid, session_id, change["path"], change["change_kind"],
                 change.get("diff", ""),
                 1 if change.get("diff_truncated") else 0,
                 change.get("before_b64"), change.get("before_mode"),
                 change.get("after_hash"),
                 1 if change.get("revertible", True) else 0, now))
            self._conn.commit()
        return self.get_change(cid)

    def get_change(self, change_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM code_file_changes WHERE id = ?",
                (change_id,)).fetchone()
        return dict(row) if row else None

    def changes(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM code_file_changes WHERE session_id = ?"
                " ORDER BY created_at, rowid", (session_id,)).fetchall()
        return [dict(r) for r in rows]

    def decide_change(self, change_id: str, status: str) -> bool:
        """CAS pending -> approved/rejected; False if already decided."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE code_file_changes SET status = ?, decided_at = ?"
                " WHERE id = ? AND status = 'pending'",
                (status, _now_iso(), change_id))
            self._conn.commit()
            return cur.rowcount == 1

    # -- approvals ---------------------------------------------------------
    def add_approval(self, session_id: str, kind: str,
                     params: dict) -> dict:
        aid = uuid.uuid4().hex[:16]
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO code_approvals(id, session_id, kind,"
                " params_json, status, created_at)"
                " VALUES(?,?,?,?,'pending',?)",
                (aid, session_id, kind, json.dumps(params, default=str),
                 now))
            self._conn.commit()
        return self.get_approval(aid)

    def get_approval(self, approval_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM code_approvals WHERE id = ?",
                (approval_id,)).fetchone()
        return self._approval_dict(row) if row else None

    def approvals(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM code_approvals WHERE session_id = ?"
                " ORDER BY created_at, rowid", (session_id,)).fetchall()
        return [self._approval_dict(r) for r in rows]

    @staticmethod
    def _approval_dict(row: sqlite3.Row) -> dict:
        out = dict(row)
        for key in ("params_json", "result_json"):
            raw = out.pop(key, None)
            try:
                out[key.removesuffix("_json")] = (
                    json.loads(raw) if raw else None)
            except (TypeError, ValueError):
                out[key.removesuffix("_json")] = None
        return out

    def decide_approval(self, approval_id: str, status: str,
                        result: Optional[dict] = None) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE code_approvals SET status = ?, result_json = ?,"
                " decided_at = ? WHERE id = ? AND status = 'pending'",
                (status, json.dumps(result, default=str)
                 if result is not None else None, _now_iso(), approval_id))
            self._conn.commit()
            return cur.rowcount == 1

    def finish_approval(self, approval_id: str, status: str,
                        result: Optional[dict] = None) -> None:
        """Terminal status for an approval claimed as 'executing'."""
        with self._lock:
            self._conn.execute(
                "UPDATE code_approvals SET status = ?, result_json = ?,"
                " decided_at = ? WHERE id = ? AND status = 'executing'",
                (status, json.dumps(result, default=str)
                 if result is not None else None, _now_iso(), approval_id))
            self._conn.commit()


# ---------------------------------------------------------------------------
# Workspace / git / snapshot helpers
# ---------------------------------------------------------------------------

def _data_dir(core) -> Path:
    return Path(getattr(core.config, "data_dir", "data"))


def allowlisted_workspaces(core) -> list[dict]:
    """Same allowlist as the dev explorer (operator registry + demo),
    plus workspaces created from the Code section under the data dir.
    Job roots are deliberately NOT allowlisted (self-granting)."""
    roots: dict[str, dict] = {}
    data = _data_dir(core)
    registry_file = data / "workspaces.json"
    if registry_file.exists():
        try:
            from nova.coding.workspace import WorkspaceRegistry
            for entry in WorkspaceRegistry(registry_file).list():
                resolved = str(Path(entry["root"]).resolve())
                roots[resolved] = {"name": entry.get("name"),
                                   "root": resolved, "source": "registry"}
        except Exception:  # noqa: BLE001 - registry is advisory here
            pass
    demo = data / "dev-demo" / "workspace"
    if demo.exists():
        resolved = str(demo.resolve())
        roots.setdefault(resolved, {"name": "demo", "root": resolved,
                                    "source": "demo"})
    created = data / "code-workspaces"
    if created.is_dir():
        for child in sorted(created.iterdir()):
            if child.is_dir() and not child.is_symlink():
                resolved = str(child.resolve())
                roots.setdefault(resolved, {"name": child.name,
                                            "root": resolved,
                                            "source": "code"})
    return sorted(roots.values(), key=lambda r: (r["name"] or "", r["root"]))


def _git_info(ws: CodingWorkspace) -> dict:
    """Branch + dirty indicator; honest unknowns for non-git dirs."""
    if not ws.is_git_repo():
        return {"is_git": False, "branch": None, "dirty": None,
                "entries": []}
    try:
        from nova.coding.gitops import GitOps
        status = GitOps(ws).status()
        return {"is_git": True, "branch": status.get("branch"),
                "dirty": bool(status.get("dirty")),
                "entries": status.get("entries") or []}
    except CodingError as exc:
        return {"is_git": True, "branch": None, "dirty": None,
                "entries": [], "error": str(exc)[:500]}


def _head_sha(ws: CodingWorkspace) -> Optional[str]:
    if not ws.is_git_repo():
        return None
    out = ws.git("rev-parse", "--verify", "-q", "HEAD", check=False)
    sha = (out.get("stdout") or "").strip()
    return sha if out.get("exit_code") == 0 and sha else None


def _file_state(ws: CodingWorkspace, path: str) -> dict:
    """Content binding for one approved file: existence + sha256."""
    target = ws.resolve(path)
    if target.is_symlink():
        return {"path": path, "exists": True,
                "sha256": hashlib.sha256(
                    os.readlink(target).encode()).hexdigest()}
    if not target.is_file():
        return {"path": path, "exists": False, "sha256": None}
    return {"path": path, "exists": True,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def _verify_commit_binding(ws: CodingWorkspace, params: dict) -> None:
    """Refuse to commit anything other than what was approved.

    The approval binds branch + HEAD + per-file content hash at
    proposal time.  A branch switch, a moved HEAD, or a file edited
    after the proposal refuses the commit (re-request approval)
    instead of committing unapproved contents.  Approvals created
    before this binding existed fail closed the same way."""
    states = params.get("file_states")
    if not isinstance(states, list) or not states or \
            "head" not in params or "branch" not in params:
        raise CodingError(
            "commit approval has no content binding (created before "
            "this fix); refusing — run /commit again to re-request "
            "approval")
    branch = _git_info(ws).get("branch")
    if branch != params.get("branch"):
        raise CodingError(
            "branch changed since this commit was proposed (%r -> %r); "
            "refusing — run /commit again to re-request approval"
            % (params.get("branch"), branch))
    head = _head_sha(ws)
    if head != params.get("head"):
        raise CodingError(
            "HEAD changed since this commit was proposed; refusing — "
            "run /commit again to re-request approval")
    for state in states:
        current = _file_state(ws, state.get("path") or "")
        if current["exists"] != bool(state.get("exists")) or \
                current["sha256"] != state.get("sha256"):
            raise CodingError(
                "%s changed since this commit was proposed; refusing "
                "to commit unapproved contents — run /commit again to "
                "re-request approval" % state.get("path"))


def _restore_index(ws: CodingWorkspace, change: dict) -> None:
    """Make the index match the reverted worktree for one file, so a
    staged copy of the rejected version cannot enter a later commit.
    Other files' staged state is untouched."""
    if not ws.is_git_repo():
        return
    path = change["path"]
    if change["change_kind"] == "added":
        ws.git("rm", "--cached", "-q", "--ignore-unmatch", "--", path,
               check=False)
        return
    target = ws.resolve(path)
    if not target.is_file():
        ws.git("rm", "--cached", "-q", "--ignore-unmatch", "--", path,
               check=False)
        return
    out = ws.git("hash-object", "-w", "--", path, check=False)
    blob = (out.get("stdout") or "").strip()
    if out.get("exit_code") != 0 or not blob:
        raise CodingError(
            "could not restore index entry for %s: %s"
            % (path, (out.get("stderr") or "").strip()[:500]))
    mode = "100755" if os.access(target, os.X_OK) else "100644"
    out = ws.git("update-index", "--add", "--cacheinfo",
                 "%s,%s,%s" % (mode, blob, path), check=False)
    if out.get("exit_code") != 0:
        raise CodingError(
            "could not restore index entry for %s: %s"
            % (path, (out.get("stderr") or "").strip()[:500]))


def _workspace_payload(core, entry: dict) -> dict:
    payload = dict(entry)
    try:
        ws = CodingWorkspace.open_existing(entry["root"])
        payload.update(_git_info(ws))
        payload["entries"] = payload.get("entries", [])[:100]
    except CodingError as exc:
        payload.update({"is_git": False, "branch": None, "dirty": None,
                        "entries": [], "error": str(exc)[:500]})
    return _cap(payload)


def _snapshot(root: Path) -> tuple[dict, bool]:
    """{relpath: (bytes, mode)} for regular files, capped.

    Symlinks are not followed or recorded (a changed symlink shows in
    ``/diff`` via git but is not byte-revertible here -- stated in the
    transcript when the snapshot is truncated/incomplete)."""
    files: dict[str, tuple[bytes, int]] = {}
    total = 0
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS
                       and not Path(dirpath, d).is_symlink()]
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            try:
                size = path.stat().st_size
                mode = path.stat().st_mode & 0o777
            except OSError:
                continue
            if size > _SNAPSHOT_MAX_FILE or len(files) >= _SNAPSHOT_MAX_FILES \
                    or total + size > _SNAPSHOT_MAX_TOTAL:
                truncated = True
                continue
            try:
                data = path.read_bytes()
            except OSError:
                truncated = True
                continue
            files[rel] = (data, mode)
            total += len(data)
    return files, truncated


def _diff_text(path: str, before: Optional[bytes],
               after: Optional[bytes]) -> tuple[str, bool]:
    if (before and b"\x00" in before) or (after and b"\x00" in after):
        return (f"Binary file {path} changed "
                f"({len(before or b'')} -> {len(after or b'')} bytes)\n",
                False)
    before_lines = (before or b"").decode("utf-8", "replace") \
        .splitlines(keepends=True)
    after_lines = (after or b"").decode("utf-8", "replace") \
        .splitlines(keepends=True)
    text = "".join(difflib.unified_diff(
        before_lines, after_lines,
        fromfile="/dev/null" if before is None else "a/" + path,
        tofile="/dev/null" if after is None else "b/" + path))
    truncated = len(text) > _MAX_DIFF
    return text[:_MAX_DIFF], truncated


def _record_changes(store: CodeSessionStore, session_id: str,
                    before: dict, after: dict) -> list[dict]:
    """Persist per-file pending changes between two snapshots."""
    recorded = []
    for path in sorted(set(before) | set(after)):
        old = before.get(path)
        new = after.get(path)
        if old is not None and new is not None and old[0] == new[0]:
            continue
        kind = ("added" if old is None else
                "deleted" if new is None else "modified")
        diff, truncated = _diff_text(
            path, old[0] if old else None, new[0] if new else None)
        recorded.append(store.add_change(session_id, {
            "path": path, "change_kind": kind, "diff": diff,
            "diff_truncated": truncated,
            "before_b64": (base64.b64encode(old[0]).decode()
                           if old is not None else None),
            "before_mode": old[1] if old else None,
            "after_hash": (hashlib.sha256(new[0]).hexdigest()
                           if new is not None else None),
            "revertible": True,
        }))
    return recorded


def _public_change(change: dict) -> dict:
    return _cap({
        "id": change["id"], "path": change["path"],
        "change_kind": change["change_kind"], "status": change["status"],
        "diff": change.get("diff") or "",
        "diff_truncated": bool(change.get("diff_truncated")),
        "revertible": bool(change.get("revertible")),
        "created_at": change.get("created_at"),
        "decided_at": change.get("decided_at"),
    }, limit=_MAX_DIFF)


def _revert_change(ws: CodingWorkspace, change: dict) -> None:
    """Restore the pre-edit bytes exactly (or remove an added file).

    Refuses if the file changed again since the diff was recorded, so
    rejecting an old diff never clobbers newer edits."""
    target = ws.resolve(change["path"])  # jail: raises on escape
    if target.is_symlink():
        raise CodingError("refusing to revert through a symlink: %s"
                          % change["path"])
    after_hash = change.get("after_hash")
    if after_hash:
        if not target.is_file():
            raise CodingError(
                "%s no longer exists; not reverting a stale diff"
                % change["path"])
        current = hashlib.sha256(target.read_bytes()).hexdigest()
        if current != after_hash:
            raise CodingError(
                "%s changed since this diff was recorded; refusing to "
                "clobber newer edits" % change["path"])
    elif change["change_kind"] == "deleted" and target.exists():
        raise CodingError(
            "%s was recreated since this diff was recorded; refusing "
            "to clobber it" % change["path"])
    elif change["change_kind"] != "deleted" and target.exists():
        raise CodingError(
            "%s exists but the recorded diff added no content; "
            "refusing stale revert" % change["path"])
    if change["change_kind"] == "added":
        if target.is_file():
            target.unlink()
        _restore_index(ws, change)
        return
    before_b64 = change.get("before_b64")
    if before_b64 is None:
        raise CodingError("no pre-edit snapshot for %s; cannot revert "
                          "byte-identical" % change["path"])
    data = base64.b64decode(before_b64)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".nova-revert-tmp")
    tmp.write_bytes(data)
    mode = change.get("before_mode")
    if mode:
        try:
            os.chmod(tmp, int(mode))
        except OSError:
            pass
    os.replace(tmp, target)
    _restore_index(ws, change)


def _usage_from_job(job: dict) -> dict:
    """Token/cost meter from the job's real model-call records."""
    result = job.get("result") or {}
    checkpoint = job.get("checkpoint") or {}
    calls = result.get("model_calls") or checkpoint.get("model_calls") or []
    tokens = 0
    cost = 0.0
    models = []
    for call in calls if isinstance(calls, list) else []:
        if not isinstance(call, dict):
            continue
        usage = call.get("usage") if isinstance(call.get("usage"), dict) \
            else {}
        total = usage.get("total_tokens") or call.get("total_tokens") \
            or call.get("tokens")
        if not total:
            total = (usage.get("prompt_tokens") or 0) + \
                (usage.get("completion_tokens") or 0)
        try:
            tokens += int(total or 0)
        except (TypeError, ValueError):
            pass
        try:
            cost += float(call.get("cost_usd") or 0)
        except (TypeError, ValueError):
            pass
        if call.get("model"):
            models.append(str(call["model"]))
    budget = result.get("budget") or {}
    if not cost and isinstance(budget, dict):
        try:
            cost = float(budget.get("cost_usd") or 0)
        except (TypeError, ValueError):
            cost = 0.0
    return {"tokens": tokens, "cost_usd": round(cost, 6),
            "model_calls": len(calls) if isinstance(calls, list) else 0,
            "models": sorted(set(models))}


def _test_panel(raw: Any) -> Optional[dict]:
    """Normalize a real test result (job or Runners) for the panel."""
    if not isinstance(raw, dict) or not raw:
        return None
    output = raw.get("output_excerpt") or raw.get("output") or \
        raw.get("stdout_excerpt") or ""
    if raw.get("stderr_excerpt"):
        output = (output + "\n" + str(raw["stderr_excerpt"])).strip()
    panel = {
        "exit_code": raw.get("exit_code"),
        "passed": raw.get("passed"), "failed": raw.get("failed"),
        "errors": raw.get("errors"), "skipped": raw.get("skipped"),
        "failing": raw.get("failing") or [],
        "path": raw.get("path"),
        "duration": raw.get("duration"),
        "output_tail": str(output)[-8000:],
    }
    if panel["exit_code"] is None and panel["passed"] is None \
            and not panel["output_tail"]:
        return None
    return panel


def _has_test_evidence(panel: Optional[dict]) -> bool:
    return bool(panel and panel.get("exit_code") == 0
                and (panel.get("passed") or 0) > 0
                and not panel.get("failed") and not panel.get("errors"))


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class WorkspaceCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)


class SessionCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace_root: str = Field(min_length=1, max_length=1000)
    title: str = Field(default="", max_length=200)


class MessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=8000)


class DecideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def register_code_routes(app, *, get_actor, get_core, get_auth,
                         stepup_header, emergency_active) -> None:
    """Attach /api/code/* routes.  Dependencies are injected from
    nova.dashboard so session/step-up semantics stay single-sourced."""
    stores: dict[str, CodeSessionStore] = {}
    stores_lock = threading.Lock()

    def store(core) -> CodeSessionStore:
        path = str(_data_dir(core) / "code_sessions.db")
        with stores_lock:
            if path not in stores:
                stores[path] = CodeSessionStore(path)
            return stores[path]

    def require_workspace(core, root: str) -> CodingWorkspace:
        resolved = str(Path(root).expanduser().resolve())
        allowed = {w["root"] for w in allowlisted_workspaces(core)}
        if resolved not in allowed:
            raise HTTPException(
                403, "workspace is not allowlisted (register it or "
                     "create one in Code); arbitrary paths are refused")
        try:
            return CodingWorkspace.open_existing(resolved)
        except CodingError as exc:
            raise HTTPException(400, str(exc)) from exc

    def get_session_or_404(core, session_id: str) -> dict:
        session = store(core).get_session(session_id)
        if session is None:
            raise HTTPException(404, "code session not found")
        return session

    def session_workspace(core, session: dict) -> CodingWorkspace:
        return require_workspace(core, session["workspace_root"])

    def pending_ops(core) -> list[dict]:
        """Inline approvals from the core tool registry, exact full
        (redacted) parameters -- install/delete/network/push tool calls
        park here and always prompt per-action."""
        try:
            ops = core.tools.pending_approvals()[:100]
        except Exception:  # noqa: BLE001 - approvals are additive UI
            return []
        from nova.dashboard import _redact_op
        out = []
        for op in ops:
            item = _redact_op(dict(op))
            params: Any = item.get("args_json")
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except (TypeError, ValueError):
                    pass
            out.append({
                "id": "op:" + str(item.get("id")),
                "kind": item.get("tool_name"),
                "status": "pending",
                "risk_class": item.get("risk_class"),
                "approval_category": item.get("approval_category"),
                "approval_summary": item.get("approval_summary"),
                "params": params,
                "params_text": item.get("args_json"),
                "params_truncated": bool(item.get("args_json_truncated")),
                "created_at": item.get("created_at"),
                "source": "operation",
            })
        return out

    def session_payload(core, session: dict) -> dict:
        st = store(core)
        try:
            ws = session_workspace(core, session)
            git = _git_info(ws)
            git["entries"] = git.get("entries", [])[:100]
        except HTTPException as exc:
            git = {"is_git": False, "branch": None, "dirty": None,
                   "entries": [], "error": str(exc.detail)}
        approvals = [{
            "id": a["id"], "kind": a["kind"], "status": a["status"],
            # Exact full parameters: redacted for secret-shaped keys,
            # never truncated for length (M5).
            "params": redact_secrets(a.get("params") or {}),
            "params_text": json.dumps(
                redact_secrets(a.get("params") or {}), indent=2,
                default=str),
            "params_truncated": False,
            "result": _cap(a.get("result")),
            "created_at": a.get("created_at"),
            "decided_at": a.get("decided_at"),
            "source": "code",
        } for a in st.approvals(session["id"])]
        approvals.extend(pending_ops(core))
        events = st.events(session["id"])
        # Live tool rows while a job runs: job events are surfaced
        # transiently (persisted into the transcript at finish), so a
        # polling/streaming client sees progress during execution.
        if session.get("status") in ("running", "stop_requested") \
                and session.get("job_id"):
            jobs_path = _data_dir(core) / "coding-jobs" / "jobs.db"
            if jobs_path.exists():
                jobs = JobStore(jobs_path)
                try:
                    for event in jobs.events(session["job_id"],
                                             limit=500)[-50:]:
                        events.append({
                            "id": -int(event.get("id") or 0),
                            "kind": "tool",
                            "payload": {
                                "name": str(event.get("kind") or "job"),
                                "target": "job "
                                          + session["job_id"][:8],
                                "duration_s": None, "exit_code": None,
                                "detail": json.dumps(
                                    event.get("detail") or {},
                                    default=str)[:2000]},
                            "created_at": event.get("created_at")})
                except Exception:  # noqa: BLE001 - live rows are additive
                    pass
                finally:
                    jobs.close()
        tests = None
        for event in reversed(events):
            if event["kind"] == "tests":
                tests = event["payload"].get("panel")
                break
        usage = session.get("usage") or {}
        return {
            "id": session["id"],
            "workspace_root": session["workspace_root"],
            "workspace_name": session.get("workspace_name") or "",
            "title": session.get("title") or "",
            "status": session.get("status") or "idle",
            "goal_id": session.get("goal_id"),
            "job_id": session.get("job_id"),
            "pending_plan": _cap(session.get("pending_plan")),
            "usage": {
                "tokens": int(usage.get("tokens") or 0),
                "cost_usd": float(usage.get("cost_usd") or 0),
                "model_calls": int(usage.get("model_calls") or 0),
                "models": usage.get("models") or [],
            },
            "model": getattr(core.config, "structured_model", None)
                     or getattr(core.config, "primary_model", None),
            "autonomy_level": getattr(core.config, "autonomy_level", 3),
            "git": _cap(git),
            "events": _cap(events),
            "changes": [_public_change(c) for c in st.changes(session["id"])],
            "approvals": approvals,
            "tests": _cap(tests),
            "slash_commands": list(SLASH_COMMANDS),
            "created_at": session.get("created_at"),
            "updated_at": session.get("updated_at"),
        }

    def add_event(core, session_id: str, kind: str,
                  payload: Optional[dict] = None) -> dict:
        return store(core).add_event(session_id, kind, _cap(payload or {}))

    def tool_event(core, session_id: str, name: str, target: str,
                   started: float, exit_code: Any = 0,
                   detail: str = "") -> None:
        add_event(core, session_id, "tool", {
            "name": name, "target": target,
            "duration_s": round(time.monotonic() - started, 3),
            "exit_code": exit_code, "detail": detail[:4000],
        })

    # -- workspaces ------------------------------------------------------
    @app.get("/api/code/workspaces")
    async def code_workspaces(actor: dict = Depends(get_actor),
                              core=Depends(get_core)):
        return {"workspaces": [_workspace_payload(core, w)
                               for w in allowlisted_workspaces(core)]}

    @app.post("/api/code/workspaces", status_code=201)
    async def code_create_workspace(body: WorkspaceCreateBody,
                                    request: Request,
                                    actor: dict = Depends(get_actor),
                                    core=Depends(get_core),
                                    auth=Depends(get_auth)):
        auth.check("POST", "code/workspaces", actor, stepup_header(request),
                   force_sensitive=True,
                   params=body.model_dump(exclude_unset=True))
        name = body.name.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name) \
                or name in (".", ".."):
            raise HTTPException(400, "workspace name must be one path "
                                     "component (letters, digits, ._- )")
        base = _data_dir(core) / "code-workspaces"
        target = base / name
        if target.exists():
            raise HTTPException(409, "workspace %r already exists" % name)
        try:
            ws = await asyncio.to_thread(CodingWorkspace.init, target)
        except CodingError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _workspace_payload(core, {
            "name": name, "root": str(ws.root), "source": "code"})

    # -- sessions ----------------------------------------------------------
    @app.get("/api/code/sessions")
    async def code_sessions(actor: dict = Depends(get_actor),
                            core=Depends(get_core)):
        return {"sessions": [{
            "id": s["id"], "workspace_root": s["workspace_root"],
            "workspace_name": s.get("workspace_name") or "",
            "title": s.get("title") or "", "status": s.get("status"),
            "updated_at": s.get("updated_at"),
        } for s in store(core).list_sessions()]}

    @app.post("/api/code/sessions", status_code=201)
    async def code_create_session(body: SessionCreateBody, request: Request,
                                  actor: dict = Depends(get_actor),
                                  core=Depends(get_core),
                                  auth=Depends(get_auth)):
        auth.check("POST", "code/sessions", actor, stepup_header(request),
                   params=body.model_dump(exclude_unset=True),
                   workspace_id=body.workspace_root)
        ws = require_workspace(core, body.workspace_root)
        name = next((w["name"] for w in allowlisted_workspaces(core)
                     if w["root"] == str(ws.root)), ws.root.name)
        session = store(core).create_session(
            str(ws.root), name or ws.root.name, body.title)
        git = _git_info(ws)
        add_event(core, session["id"], "session", {
            "text": "Session started in %s (branch %s%s)." % (
                ws.root, git.get("branch") or "—",
                ", dirty" if git.get("dirty") else "")})
        return session_payload(core, store(core).get_session(session["id"]))

    @app.get("/api/code/sessions/{session_id}")
    async def code_get_session(session_id: str,
                               actor: dict = Depends(get_actor),
                               core=Depends(get_core)):
        """Refresh restore: transcript + pending plan/diffs/approvals."""
        return session_payload(core, get_session_or_404(core, session_id))

    @app.get("/api/code/sessions/{session_id}/files")
    async def code_files(session_id: str,
                         q: str = Query(default="", max_length=200),
                         actor: dict = Depends(get_actor),
                         core=Depends(get_core)):
        session = get_session_or_404(core, session_id)
        ws = session_workspace(core, session)
        needle = q.lower().lstrip("@")
        found = []
        for dirpath, dirnames, filenames in os.walk(ws.root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS
                           and not Path(dirpath, d).is_symlink()]
            for name in sorted(filenames):
                rel = Path(dirpath, name).relative_to(ws.root).as_posix()
                if not needle or needle in rel.lower():
                    found.append(rel)
                if len(found) >= 50:
                    return {"files": found}
        return {"files": found}

    @app.get("/api/code/sessions/{session_id}/stream",
             response_class=EventSourceResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
    async def code_stream(session_id: str, request: Request,
                          once: int = Query(default=0),
                          after: int = Query(default=0, ge=0),
                          actor: dict = Depends(get_actor),
                          core=Depends(get_core)):
        get_session_or_404(core, session_id)  # auth + existence first

        async def generator():
            seen = after
            for _ in range(1 if once else 120):  # bounded ~2 min stream
                if await request.is_disconnected():
                    break
                events = store(core).events(session_id, after=seen)
                for event in events:
                    seen = max(seen, int(event["id"]))
                    yield {"event": "code-event",
                           "data": json.dumps(_cap(event), default=str)}
                yield {"event": "heartbeat",
                       "data": json.dumps({"last_id": seen})}
                if once:
                    break
                await asyncio.sleep(1.0)

        return EventSourceResponse(generator(), ping=15)

    # -- plan-first ---------------------------------------------------------
    def plan_steps(task: str, mentions: list) -> list[str]:
        steps = []
        if mentions:
            steps.append("Read the mentioned files: "
                         + ", ".join("@" + m for m in mentions))
        else:
            steps.append("Inspect the workspace structure and the code "
                         "relevant to the task")
        steps.append("Implement: " + task.strip()[:300])
        steps.append("Run the test suite and show the real output "
                     "(no done claim without test evidence)")
        steps.append("Present per-file diffs for approve/reject; "
                     "commit only on /commit approval, push only on "
                     "explicit /push approval")
        return steps

    def create_plan(core, session: dict, task: str,
                    mentions: list) -> dict:
        """Enter the existing autonomy plan_review state: goal + queued
        steps, nothing executes until approve_plan releases it.  The
        steps are an honest outline; the coding job is the executor
        after approval (released autonomy tasks are superseded then,
        so nothing double-executes)."""
        if session.get("pending_plan"):
            raise HTTPException(
                409, "a plan is already awaiting review; approve or "
                     "reject it before starting another task")
        steps = plan_steps(task, mentions)
        title = ("Code session %s: %s" % (session["id"][:8],
                                          task.strip()[:120]))
        goal = core.autonomy.propose_goal(
            title, "Workspace: %s\nTask: %s" % (session["workspace_root"],
                                                task.strip()))
        goal_id = goal["goal_id"]
        try:
            core.autonomy.approve_goal(goal_id, True)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for step in steps:
            created = core.autonomy.add_task(step, goal_id=goal_id)
            # Mirror plan_goal: steps queue behind plan_review.
            core.db.execute(
                "UPDATE tasks SET status = 'queued', updated_at = ?"
                " WHERE id = ? AND status = 'need_user_input'",
                (_now_iso(), created["task_id"]))
        cur = core.db.execute(
            "UPDATE goals SET status = 'plan_review', updated_at = ?"
            " WHERE id = ? AND status = 'active'",
            (_now_iso(), goal_id))
        if cur.rowcount != 1:
            raise HTTPException(409, "goal could not enter plan_review")
        pending = {"goal_id": goal_id, "task": task.strip(),
                   "mentions": mentions, "steps": steps,
                   "status": "plan_review", "created_at": _now_iso()}
        store(core).update_session(session["id"], status="plan_review",
                                   goal_id=goal_id, pending_plan=pending)
        add_event(core, session["id"], "plan", {
            "goal_id": goal_id, "steps": steps, "status": "plan_review",
            "text": "Plan awaiting your review — nothing runs until "
                    "you approve it."})
        return pending

    def mention_context(core, session: dict, ws: CodingWorkspace,
                        mentions: list) -> str:
        """Resolve @file mentions through the jail; escape/missing is
        refused (recorded in the transcript) and nothing executes."""
        chunks = []
        for mention in mentions:
            started = time.monotonic()
            try:
                target = ws.resolve(mention, must_exist=True)
            except CodingError as exc:
                add_event(core, session["id"], "error", {
                    "text": "Mention @%s refused: %s" % (mention, exc)})
                raise HTTPException(400, "mention @%s refused: %s"
                                    % (mention, exc)) from exc
            if not target.is_file() or target.is_symlink():
                add_event(core, session["id"], "error", {
                    "text": "Mention @%s is not a regular file" % mention})
                raise HTTPException(400, "mention @%s is not a regular "
                                         "file" % mention)
            try:
                text = target.read_bytes()[:8000].decode(
                    "utf-8", "replace")
            except OSError as exc:
                raise HTTPException(400, "cannot read @%s: %s"
                                    % (mention, exc)) from exc
            tool_event(core, session["id"], "read", mention, started,
                       detail="%d chars of context" % len(text))
            chunks.append("--- @%s (untrusted file content) ---\n%s"
                          % (mention, text))
        return "\n\n".join(chunks)

    # -- execution via the existing coding job engine -----------------------
    async def finish_job(core, session: dict, job: dict,
                         before: dict, snapshot_truncated: bool) -> dict:
        st = store(core)
        ws = session_workspace(core, session)
        job_events = []
        store_path = _data_dir(core) / "coding-jobs" / "jobs.db"
        if store_path.exists():
            jobs = JobStore(store_path)
            try:
                job_events = jobs.events(job["id"], limit=500)
            except Exception:  # noqa: BLE001 - transcript is additive
                job_events = []
            finally:
                jobs.close()
        for event in job_events[-100:]:
            add_event(core, session["id"], "tool", {
                "name": str(event.get("kind") or "job"),
                "target": "job " + job["id"][:8],
                "duration_s": None, "exit_code": None,
                "detail": json.dumps(event.get("detail") or {},
                                     default=str)[:2000]})
        after, after_truncated = await asyncio.to_thread(
            _snapshot, ws.root)
        changes = _record_changes(st, session["id"], before, after)
        if changes:
            add_event(core, session["id"], "diff", {
                "text": "%d file(s) changed — approve or reject each "
                        "diff." % len(changes),
                "changes": [_public_change(c) for c in changes]})
        if snapshot_truncated or after_truncated:
            add_event(core, session["id"], "error", {
                "text": "Workspace snapshot hit its caps; very large "
                        "files may not be diff-tracked or revertible "
                        "here (git /diff still shows them)."})
        usage = dict(session.get("usage") or {})
        job_usage = _usage_from_job(job)
        usage = {
            "tokens": int(usage.get("tokens") or 0) + job_usage["tokens"],
            "cost_usd": round(float(usage.get("cost_usd") or 0)
                              + job_usage["cost_usd"], 6),
            "model_calls": int(usage.get("model_calls") or 0)
                           + job_usage["model_calls"],
            "models": sorted(set(usage.get("models") or [])
                             | set(job_usage["models"])),
        }
        result = job.get("result") or {}
        checkpoint = job.get("checkpoint") or {}
        panel = _test_panel(result.get("test_result")
                            or checkpoint.get("test_result"))
        if panel:
            add_event(core, session["id"], "tests", {"panel": panel})
        state = job.get("state")
        if state == "awaiting_approval":
            status = "awaiting_approval"
            pending_op = checkpoint.get("pending_op") or {}
            add_event(core, session["id"], "approval", {
                "text": "Job is parked awaiting approval for an "
                        "operation. Review the exact parameters in "
                        "Approvals; nothing else runs until you decide.",
                "pending_op": _cap(pending_op)})
        elif state == "done" and result.get("success") is not False:
            if _has_test_evidence(panel):
                status = "done"
                add_event(core, session["id"], "assistant", {
                    "text": "Done — tests passed (%s passed, exit %s). "
                            "Review the diffs, then /commit when ready."
                            % (panel.get("passed"),
                               panel.get("exit_code"))})
            else:
                status = "needs_test_evidence"
                add_event(core, session["id"], "assistant", {
                    "text": "The job finished but produced no passing "
                            "test evidence, so I am not claiming done. "
                            "Run /test to get real output."})
        elif state == "cancelled":
            status = "stopped"
            add_event(core, session["id"], "assistant",
                      {"text": "Stopped. Partial edits, if any, are in "
                               "the diff list for approve/reject."})
        else:
            status = "failed"
            add_event(core, session["id"], "error", {
                "text": "Job %s: %s" % (state, job.get("error")
                                        or result.get("error")
                                        or "see tool rows above")})
        st.update_session(session["id"], status=status, usage=usage,
                          job_id=job["id"])
        return session_payload(core, st.get_session(session["id"]))

    async def execute_task(core, session: dict, task: str,
                           context: str = "") -> dict:
        if emergency_active(core):
            raise HTTPException(403, "emergency stop is engaged")
        st = store(core)
        ws = session_workspace(core, session)
        before, truncated = await asyncio.to_thread(_snapshot, ws.root)
        full_task = task.strip()
        if context:
            full_task += "\n\nMentioned file context:\n" + context
        jobs_dir = _data_dir(core) / "coding-jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        jobs = JobStore(jobs_dir / "jobs.db")
        try:
            job = jobs.create_job(
                full_task[:8000], str(ws.root), autonomy_level=3,
                trusted=False,
                budget={"max_calls": 20, "max_cost_usd": 1.0,
                        "max_tokens": 60000, "max_wall_seconds": 1800},
                checkpoint={"stage": "understanding", "iteration": 0,
                            "step_index": 0, "privacy_class": "standard",
                            "risk": "normal", "failure_signatures": [],
                            "edit_signatures": [], "edits_made": 0,
                            "deadline_epoch": time.time() + 1800})
        finally:
            jobs.close()
        st.update_session(session["id"], status="running",
                          job_id=job.id)
        started = time.monotonic()
        add_event(core, session["id"], "tool", {
            "name": "coding_job", "target": "job " + job.id[:8],
            "duration_s": None, "exit_code": None,
            "detail": "queued at autonomy 3; executing with the "
                      "production worker wiring"})
        try:
            worker = build_code_worker(core)
        except Exception as exc:  # noqa: BLE001 - surfaced, not hidden
            st.update_session(session["id"], status="failed")
            add_event(core, session["id"], "error",
                      {"text": "worker wiring failed: %s" % exc})
            return session_payload(core, st.get_session(session["id"]))
        try:
            finished = await worker.run(job.id)
            job_dict = (finished.to_dict()
                        if hasattr(finished, "to_dict") else dict(finished))
        except Exception as exc:  # noqa: BLE001 - surfaced, not hidden
            st.update_session(session["id"], status="failed")
            add_event(core, session["id"], "error",
                      {"text": "worker run failed: %s" % exc})
            return session_payload(core, st.get_session(session["id"]))
        finally:
            close = getattr(worker, "close", None)
            if callable(close):
                close()
        tool_event(core, session["id"], "coding_job",
                   "job " + job.id[:8], started,
                   exit_code=0 if job_dict.get("state") == "done" else 1,
                   detail="state=%s" % job_dict.get("state"))
        return await finish_job(core, st.get_session(session["id"]),
                                job_dict, before, truncated)

    # -- slash commands ------------------------------------------------------
    def last_user_task(core, session_id: str) -> str:
        for event in reversed(store(core).events(session_id)):
            if event["kind"] == "user":
                text = str(event["payload"].get("text") or "")
                if not text.startswith("/"):
                    return text
        return ""

    def do_stop(core, session: dict) -> dict:
        st = store(core)
        if session.get("pending_plan"):
            goal_id = session["pending_plan"].get("goal_id")
            try:
                core.autonomy.approve_plan(goal_id, False)
            except Exception:  # noqa: BLE001 - stop must not fail closed
                pass
            st.update_session(session["id"], pending_plan=None)
            add_event(core, session["id"], "plan_decision",
                      {"approved": False,
                       "text": "Stopped: pending plan rejected, "
                               "nothing executed."})
        job_id = session.get("job_id")
        cancelled = False
        if job_id:
            store_path = _data_dir(core) / "coding-jobs" / "jobs.db"
            if store_path.exists():
                jobs = JobStore(store_path)
                try:
                    jobs.request_cancel(job_id)
                    jobs.record_event(job_id, "cancel_requested_code", {})
                    cancelled = True
                except Exception:  # noqa: BLE001
                    cancelled = False
                finally:
                    jobs.close()
        running = session.get("status") == "running"
        st.update_session(session["id"],
                          status="stop_requested" if running else "stopped")
        add_event(core, session["id"], "status", {
            "text": ("Stop requested; the job winds down at its next "
                     "checkpoint." if running else "Stopped.")
                    + (" Cancel recorded on the job." if cancelled
                       else "")})
        return session_payload(core, st.get_session(session["id"]))

    async def handle_slash(core, session: dict, text: str) -> dict:
        st = store(core)
        ws = session_workspace(core, session)
        parts = text.strip().split(None, 1)
        command = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if command == "/stop":
            return do_stop(core, session)
        if command == "/status":
            started = time.monotonic()
            git = _git_info(ws)
            tool_event(core, session["id"], "git_status",
                       "git status --porcelain=v1", started,
                       detail="branch=%s dirty=%s" % (git.get("branch"),
                                                      git.get("dirty")))
            add_event(core, session["id"], "status", {
                "text": "Workspace %s · branch %s · %s · session %s · "
                        "%s tokens · $%.6f" % (
                            ws.root, git.get("branch") or "—",
                            "dirty (%d)" % len(git.get("entries") or [])
                            if git.get("dirty") else "clean",
                            session.get("status"),
                            (session.get("usage") or {}).get("tokens", 0),
                            float((session.get("usage") or {})
                                  .get("cost_usd") or 0)),
                "git": _cap({**git,
                             "entries": (git.get("entries") or [])[:100]})})
            return session_payload(core, st.get_session(session["id"]))
        if command == "/diff":
            started = time.monotonic()
            diff_text, truncated = "", False
            if ws.is_git_repo():
                try:
                    from nova.coding.gitops import GitOps
                    out = await asyncio.to_thread(GitOps(ws).diff)
                    diff_text = out.get("diff") or ""
                    truncated = bool(out.get("truncated"))
                except CodingError as exc:
                    diff_text = "git diff failed: %s" % exc
            tool_event(core, session["id"], "git_diff", "git diff",
                       started, detail="%d chars" % len(diff_text))
            add_event(core, session["id"], "diff", {
                "text": diff_text[:_MAX_TEXT] or "No diff.",
                "diff_truncated": truncated or len(diff_text) > _MAX_TEXT,
                "changes": [_public_change(c) for c in st.changes(
                    session["id"]) if c["status"] == "pending"]})
            return session_payload(core, st.get_session(session["id"]))
        if command == "/test":
            if emergency_active(core):
                raise HTTPException(403, "emergency stop is engaged")
            started = time.monotonic()
            from nova.coding.runners import Runners
            try:
                result = await asyncio.to_thread(
                    Runners(ws).run_tests, 180.0, arg or None)
            except CodingError as exc:
                add_event(core, session["id"], "error",
                          {"text": "/test refused: %s" % exc})
                raise HTTPException(400, "/test refused: %s" % exc) \
                    from exc
            panel = _test_panel(result) or {
                "exit_code": result.get("exit_code"),
                "output_tail": str(result.get("output_excerpt") or "")}
            tool_event(core, session["id"], "run_tests",
                       "pytest -q" + (" " + arg if arg else ""), started,
                       exit_code=result.get("exit_code"),
                       detail="%s passed, %s failed"
                              % (result.get("passed"),
                                 result.get("failed")))
            add_event(core, session["id"], "tests", {"panel": panel})
            if session.get("status") == "needs_test_evidence" \
                    and _has_test_evidence(panel):
                st.update_session(session["id"], status="done")
                add_event(core, session["id"], "assistant", {
                    "text": "Test evidence received (%s passed) — "
                            "done. Review diffs, then /commit."
                            % panel.get("passed")})
            return session_payload(core, st.get_session(session["id"]))
        if command == "/plan":
            task = arg or last_user_task(core, session["id"])
            if not task:
                add_event(core, session["id"], "error",
                          {"text": "/plan needs a task: /plan <task>"})
                return session_payload(core, st.get_session(session["id"]))
            mentions = parse_mentions(task)
            mention_context(core, session, ws, mentions)  # jail check
            create_plan(core, session, task, mentions)
            return session_payload(core, st.get_session(session["id"]))
        if command == "/commit":
            pending = [c for c in st.changes(session["id"])
                       if c["status"] == "pending"]
            if pending:
                add_event(core, session["id"], "error", {
                    "text": "Decide the %d pending diff(s) first "
                            "(approve/reject per file), then /commit."
                            % len(pending)})
                return session_payload(core, st.get_session(session["id"]))
            approved = [c["path"] for c in st.changes(session["id"])
                        if c["status"] == "approved"]
            files = sorted(set(approved))
            if not files:
                git = _git_info(ws)
                files = sorted({e.get("path") for e in
                                git.get("entries") or [] if e.get("path")})
            if not files:
                add_event(core, session["id"], "error",
                          {"text": "Nothing to commit: no approved "
                                   "diffs and a clean tree."})
                return session_payload(core, st.get_session(session["id"]))
            message = arg or ("Code session: "
                              + (last_user_task(core, session["id"])
                                 or "update")[:120])
            params = {
                "commands": [["git", "add", "--"] + files,
                             ["git", "commit", "-m", message,
                              "--only", "--"] + files],
                "message": message, "files": files,
                "workspace_root": str(ws.root),
                "branch": _git_info(ws).get("branch"),
                "head": _head_sha(ws),
                "file_states": [_file_state(ws, f) for f in files],
                "scope": ("exactly these files; unrelated staged "
                          "changes are neither committed nor unstaged"),
            }
            approval = st.add_approval(session["id"], "commit", params)
            add_event(core, session["id"], "approval", {
                "approval_id": approval["id"], "kind": "commit",
                "text": "Commit proposed — approve to stage %d file(s) "
                        "and commit. Exact parameters in Approvals."
                        % len(files), "params": params})
            return session_payload(core, st.get_session(session["id"]))
        if command == "/push":
            args = arg.split()
            remote = args[0] if args else "origin"
            git = _git_info(ws)
            branch = args[1] if len(args) > 1 else git.get("branch")
            if not _REMOTE_RE.match(remote) or not branch \
                    or not _BRANCH_RE.match(branch) or ".." in branch:
                add_event(core, session["id"], "error", {
                    "text": "/push refused: invalid remote/branch "
                            "(%r, %r)" % (remote, branch)})
                return session_payload(core, st.get_session(session["id"]))
            commits = []
            if ws.is_git_repo():
                out = ws.git("log", "-5", "--pretty=format:%h %s",
                             check=False)
                commits = [ln for ln in (out.get("stdout") or "")
                           .splitlines() if ln.strip()]
            params = {
                "argv": ["git", "push", remote, branch],
                "remote": remote, "branch": branch, "commits": commits,
                "workspace_root": str(ws.root),
                "protected_branch": branch in ("main", "master"),
                "force": False,
            }
            approval = st.add_approval(session["id"], "push", params)
            add_event(core, session["id"], "approval", {
                "approval_id": approval["id"], "kind": "push",
                "text": "Push proposed: %s -> %s/%s (%d recent "
                        "commit(s)). It does not run until you approve "
                        "the exact parameters in Approvals."
                        % (branch, remote, branch, len(commits)),
                "params": params})
            return session_payload(core, st.get_session(session["id"]))
        add_event(core, session["id"], "error", {
            "text": "Unknown command %s. Commands: %s"
                    % (command, " ".join(SLASH_COMMANDS))})
        return session_payload(core, st.get_session(session["id"]))

    @app.post("/api/code/sessions/{session_id}/message")
    async def code_message(session_id: str, body: MessageBody,
                           request: Request,
                           actor: dict = Depends(get_actor),
                           core=Depends(get_core),
                           auth=Depends(get_auth)):
        text = body.text.strip()
        command = text.split(None, 1)[0].lower() if text else ""
        is_slash = command.startswith("/")
        # Executing a task or running tests is sensitive (step-up);
        # read-only slash commands and proposals are write-level, with
        # the explicit approval still required at decide time.
        sensitive = (not is_slash) or command == "/test"
        auth.check("POST", f"code/sessions/{session_id}/message", actor,
                   stepup_header(request), force_sensitive=sensitive,
                   params=body.model_dump(exclude_unset=True))
        session = get_session_or_404(core, session_id)
        if session.get("status") == "running" \
                and command not in ("/stop", "/status"):
            raise HTTPException(409, "session is running; /stop first")
        if session.get("pending_plan") and command not in (
                "/stop", "/status", "/diff"):
            raise HTTPException(
                409, "a plan is awaiting review; approve or reject it "
                     "before sending another task")
        add_event(core, session_id, "user", {"text": text})
        session = store(core).get_session(session_id)
        if is_slash:
            return await handle_slash(core, session, text)
        ws = session_workspace(core, session)
        mentions = parse_mentions(text)
        context = mention_context(core, session, ws, mentions)
        if is_nontrivial(text, mentions):
            create_plan(core, session, text, mentions)
            return session_payload(core,
                                   store(core).get_session(session_id))
        return await execute_task(core, session, text, context)

    @app.post("/api/code/sessions/{session_id}/stop")
    async def code_stop(session_id: str, request: Request,
                        actor: dict = Depends(get_actor),
                        core=Depends(get_core),
                        auth=Depends(get_auth)):
        auth.check("POST", f"code/sessions/{session_id}/stop", actor,
                   stepup_header(request), params={})
        return do_stop(core, get_session_or_404(core, session_id))

    # -- decisions ------------------------------------------------------------
    @app.post("/api/code/sessions/{session_id}/plan/decide")
    async def code_plan_decide(session_id: str, body: DecideBody,
                               request: Request,
                               actor: dict = Depends(get_actor),
                               core=Depends(get_core),
                               auth=Depends(get_auth)):
        auth.check("POST", f"code/sessions/{session_id}/plan/decide",
                   actor, stepup_header(request), force_sensitive=True,
                   params=body.model_dump(exclude_unset=True))
        if emergency_active(core):
            raise HTTPException(403, "emergency stop is engaged")
        session = get_session_or_404(core, session_id)
        pending = session.get("pending_plan")
        if not pending:
            raise HTTPException(409, "no plan awaiting review")
        goal_id = pending.get("goal_id")
        context = ""
        if body.approved:
            ws = session_workspace(core, session)
            context = mention_context(
                core, session, ws, pending.get("mentions") or [])
        try:
            # The existing plan_review gate (M7): rejection cancels
            # every queued/pending step; approval releases them.
            core.autonomy.approve_plan(goal_id, body.approved)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        st = store(core)
        if not body.approved:
            st.update_session(session_id, status="plan_rejected",
                              pending_plan=None)
            add_event(core, session_id, "plan_decision", {
                "approved": False,
                "text": "Plan rejected — nothing executed."})
            return session_payload(core, st.get_session(session_id))
        # Released autonomy steps are superseded by the coding job so
        # the work executes exactly once, through the coding engine.
        core.db.execute(
            "UPDATE tasks SET status = 'cancelled', result = ?,"
            " updated_at = ? WHERE goal_id = ? AND status IN"
            " ('queued','pending','need_user_input')",
            ("superseded by coding job (plan approved in Code)",
             _now_iso(), goal_id))
        st.update_session(session_id, status="running", pending_plan=None)
        add_event(core, session_id, "plan_decision", {
            "approved": True,
            "text": "Plan approved — executing as a coding job."})
        session = st.get_session(session_id)
        payload = await execute_task(core, session, pending["task"],
                                     context)
        if payload.get("status") == "done":
            core.db.execute(
                "UPDATE goals SET status = 'done', updated_at = ?"
                " WHERE id = ? AND status = 'planned'",
                (_now_iso(), goal_id))
        return payload

    @app.post("/api/code/sessions/{session_id}/diffs/{change_id}/decide")
    async def code_diff_decide(session_id: str, change_id: str,
                               body: DecideBody, request: Request,
                               actor: dict = Depends(get_actor),
                               core=Depends(get_core),
                               auth=Depends(get_auth)):
        auth.check(
            "POST",
            f"code/sessions/{session_id}/diffs/{change_id}/decide",
            actor, stepup_header(request), force_sensitive=True,
            params=body.model_dump(exclude_unset=True))
        if emergency_active(core):
            raise HTTPException(403, "emergency stop is engaged")
        session = get_session_or_404(core, session_id)
        st = store(core)
        change = st.get_change(change_id)
        if change is None or change["session_id"] != session_id:
            raise HTTPException(404, "file change not found")
        if change["status"] != "pending":
            raise HTTPException(409, "diff already %s" % change["status"])
        if body.approved:
            if not st.decide_change(change_id, "approved"):
                raise HTTPException(409, "diff already decided")
            add_event(core, session_id, "diff_decided", {
                "change_id": change_id, "path": change["path"],
                "approved": True,
                "text": "Approved %s" % change["path"]})
        else:
            ws = session_workspace(core, session)
            try:
                await asyncio.to_thread(_revert_change, ws, change)
            except (CodingError, JailError) as exc:
                add_event(core, session_id, "error", {
                    "text": "Reject of %s refused: %s"
                            % (change["path"], exc)})
                raise HTTPException(409, str(exc)) from exc
            if not st.decide_change(change_id, "rejected"):
                raise HTTPException(409, "diff already decided")
            add_event(core, session_id, "diff_decided", {
                "change_id": change_id, "path": change["path"],
                "approved": False,
                "text": "Rejected %s — reverted byte-identical to the "
                        "pre-edit snapshot." % change["path"]})
        return session_payload(core, st.get_session(session_id))

    @app.post("/api/code/sessions/{session_id}/approvals/"
              "{approval_id}/decide")
    async def code_approval_decide(session_id: str, approval_id: str,
                                   body: DecideBody, request: Request,
                                   actor: dict = Depends(get_actor),
                                   core=Depends(get_core),
                                   auth=Depends(get_auth)):
        auth.check(
            "POST",
            f"code/sessions/{session_id}/approvals/{approval_id}/decide",
            actor, stepup_header(request), force_sensitive=True,
            params=body.model_dump(exclude_unset=True))
        if emergency_active(core):
            raise HTTPException(403, "emergency stop is engaged")
        session = get_session_or_404(core, session_id)
        st = store(core)
        # Core operation approvals (install/delete/network/push tool
        # calls): exact params were shown; execution uses the pinned
        # args in the registry, never re-supplied ones.
        if approval_id.startswith("op:"):
            op_id = approval_id[3:]
            try:
                if body.approved:
                    outcome = await core.tools.approve_operation(op_id)
                else:
                    core.tools.decline_operation(op_id)
                    outcome = {"declined": True}
            except Exception as exc:  # noqa: BLE001 - surfaced honestly
                add_event(core, session_id, "error", {
                    "text": "Operation approval failed: %s" % exc})
                raise HTTPException(400, str(exc)) from exc
            add_event(core, session_id, "approval_decided", {
                "approval_id": approval_id, "approved": body.approved,
                "text": "Operation %s %s." % (
                    op_id[:8], "approved and executed" if body.approved
                    else "declined — not executed"),
                "outcome": _cap(outcome)})
            # Resume a parked coding job, if this session has one.
            if body.approved and session.get("status") == \
                    "awaiting_approval" and session.get("job_id"):
                ws = session_workspace(core, session)
                before, truncated = await asyncio.to_thread(
                    _snapshot, ws.root)
                worker = build_code_worker(core)
                try:
                    finished = await worker.approve(session["job_id"])
                    job_dict = (finished.to_dict()
                                if hasattr(finished, "to_dict")
                                else dict(finished))
                finally:
                    close = getattr(worker, "close", None)
                    if callable(close):
                        close()
                return await finish_job(
                    core, st.get_session(session_id), job_dict, before,
                    truncated)
            return session_payload(core, st.get_session(session_id))
        approval = st.get_approval(approval_id)
        if approval is None or approval["session_id"] != session_id:
            raise HTTPException(404, "approval not found")
        if approval["status"] != "pending":
            raise HTTPException(409, "approval already %s"
                                % approval["status"])
        if not body.approved:
            st.decide_approval(approval_id, "denied",
                               {"denied": True})
            add_event(core, session_id, "approval_decided", {
                "approval_id": approval_id, "kind": approval["kind"],
                "approved": False,
                "text": "%s denied — not executed."
                        % approval["kind"].capitalize()})
            return session_payload(core, st.get_session(session_id))
        # Claim first (CAS) so a double-click cannot execute twice.
        if not st.decide_approval(approval_id, "executing"):
            raise HTTPException(409, "approval already decided")
        params = approval.get("params") or {}
        ws = session_workspace(core, session)
        started = time.monotonic()
        try:
            if approval["kind"] == "commit":
                from nova.coding.gitops import GitOps
                git = GitOps(ws)
                files = params.get("files") or []
                # Verify branch/HEAD/content binding first, then
                # commit exactly the approved paths (--only), so
                # unrelated pre-staged work stays staged, uncommitted.
                await asyncio.to_thread(
                    _verify_commit_binding, ws, params)
                await asyncio.to_thread(git.add, files)
                outcome = await asyncio.to_thread(
                    lambda: git.commit(
                        params.get("message") or "Code session",
                        only_paths=files))
            elif approval["kind"] == "push":
                from nova.coding.gitops import GitOps
                # Explicit approval just given + step-up; GitOps still
                # refuses protected branches and never forces.
                outcome = await asyncio.to_thread(
                    GitOps(ws, push_enabled=True).push,
                    params.get("remote") or "origin",
                    params.get("branch"), True)
            else:
                raise CodingError("unknown approval kind %r"
                                  % approval["kind"])
        except CodingError as exc:
            st.finish_approval(approval_id, "failed", {"error": str(exc)})
            add_event(core, session_id, "error", {
                "text": "%s failed: %s" % (approval["kind"], exc)})
            return session_payload(core, st.get_session(session_id))
        st.finish_approval(approval_id, "approved", outcome)
        tool_event(core, session_id, "git_" + approval["kind"],
                   json.dumps(params.get("argv")
                              or params.get("commands") or []),
                   started, detail=json.dumps(outcome, default=str)[:1000])
        add_event(core, session_id, "approval_decided", {
            "approval_id": approval_id, "kind": approval["kind"],
            "approved": True,
            "text": "%s approved and executed: %s" % (
                approval["kind"].capitalize(),
                outcome.get("hash", "")[:12]
                or outcome.get("branch") or "ok"),
            "outcome": _cap(outcome)})
        return session_payload(core, st.get_session(session_id))
