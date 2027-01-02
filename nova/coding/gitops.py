"""Git operations for NOVA v1.2 Phase 2 coding tools.

Every command is an argv list run through ``CodingWorkspace.git``
(which owns cwd, env scrubbing, and hook disabling -- hooks must stay
disabled there; this layer never re-enables them).  Safety rules:

* ``add`` only stages jailed paths and refuses the coding state dir
  (``.nova-coding``) and ``.git``.
* ``commit`` refuses an empty/overlong message and an empty index;
  identity is pinned with ``-c user.name``/``-c user.email``.
* ``branch_create`` creates only -- it never checks anything out.
* ``push`` is triple-gated: ``push_enabled`` at construction, an
  explicit ``confirm=True``, and a non-protected branch.  Force push
  is never issued (there is no parameter for it).

Successful mutations record evidence (``kind="git"``); refusals and
git failures append a :class:`FailureRecord` when a store is supplied.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from nova.coding.workspace import CodingError
from nova.compute.evidence import FailureRecord

MAX_DIFF_CHARS = 100_000
MAX_SUBJECT_CHARS = 200
DEFAULT_AUTHOR_NAME = "NOVA"
DEFAULT_AUTHOR_EMAIL = "nova@localhost"

_REFNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_REMOTE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class GitOps:
    """Git facade bound to one :class:`CodingWorkspace`."""

    def __init__(self, ws: Any, ledger: Any = None, failures: Any = None,
                 push_enabled: bool = False,
                 protected_branches: Sequence[str] = ("main", "master")) -> None:
        self.ws = ws
        self.ledger = ledger
        self.failures = failures
        self.push_enabled = bool(push_enabled)
        self.protected_branches = tuple(protected_branches)

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------
    def _record_evidence(self, claim: str, excerpt: str,
                         extra: Dict[str, Any]) -> Optional[str]:
        if self.ledger is None:
            return None
        try:
            return self.ledger.record(
                claim, kind="git", extra=extra,
                outputs_excerpt=(excerpt or "")[:8000])
        except Exception:
            return None

    def _record_failure(self, attempt: str, context: str, evidence: str) -> None:
        if self.failures is None:
            return
        try:
            self.failures.append(FailureRecord(
                attempt=attempt, context=context,
                failure_evidence=(evidence or "")[:8000],
                tags=["coding", "git"], provenance="nova.coding.gitops"))
        except Exception:
            pass

    def _fail(self, operation: str, detail: str,
              context: str = "") -> CodingError:
        self._record_failure("git %s" % operation, context or operation, detail)
        return CodingError(detail)

    def _git(self, operation: str, *args: str,
             check: bool = True, env_extra: Any = None) -> Dict[str, Any]:
        result = self.ws.git(*args, check=False, env_extra=env_extra)
        if check and result.get("exit_code") != 0:
            detail = (result.get("stderr") or result.get("stdout")
                      or "git %s failed" % operation).strip()
            raise self._fail(
                operation,
                "git %s failed (exit %s): %s"
                % (args[0] if args else operation,
                   result.get("exit_code"), detail[:2000]),
                context="argv=%r" % (list(args),))
        return result

    def _jailed_rel(self, path: Any, operation: str) -> str:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise self._fail(operation, "path must be a non-empty string",
                             context=repr(path))
        try:
            resolved = Path(self.ws.resolve(str(path)))
            rel = str(self.ws.rel(resolved))
        except CodingError as exc:
            self._record_failure("git %s %s" % (operation, path),
                                 "path resolution", str(exc))
            raise
        parts = Path(rel).parts
        if parts and parts[0] in (".git", ".nova-coding"):
            raise self._fail(
                operation, "refusing to stage %s path: %s" % (parts[0], rel))
        try:
            state_rel = str(self.ws.rel(Path(self.ws.state_dir)))
        except Exception:
            state_rel = ""
        if state_rel and state_rel != "." and (
                rel == state_rel or rel.startswith(state_rel.rstrip("/") + "/")):
            raise self._fail(operation,
                             "refusing to stage coding state dir path: %s" % rel)
        return rel

    def _validate_refname(self, name: Any, operation: str) -> str:
        if not isinstance(name, str) or not name \
                or not _REFNAME_RE.match(name) \
                or ".." in name or "//" in name or "@{" in name \
                or name.endswith(("/", ".", ".lock")) \
                or name.startswith("-"):
            raise self._fail(operation, "invalid branch name: %r" % (name,))
        result = self.ws.git("check-ref-format", "--branch", name, check=False)
        if result.get("exit_code") != 0:
            raise self._fail(operation, "invalid branch name: %r" % (name,),
                             context=(result.get("stderr") or "")[:500])
        return name

    def _current_branch(self) -> Optional[str]:
        result = self.ws.git("symbolic-ref", "--short", "-q", "HEAD",
                             check=False)
        if result.get("exit_code") == 0:
            name = (result.get("stdout") or "").strip()
            return name or None
        result = self.ws.git("rev-parse", "--abbrev-ref", "HEAD", check=False)
        if result.get("exit_code") == 0:
            name = (result.get("stdout") or "").strip()
            return name or None
        return None

    # ------------------------------------------------------------------
    # read operations
    # ------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        """{branch, dirty, entries:[{status, path, ...}]}."""
        raw = self.ws.status_porcelain()
        entries: List[Dict[str, Any]] = []
        if isinstance(raw, str):
            lines = [ln for ln in raw.splitlines() if ln.strip()]
            for line in lines:
                xy = line[:2]
                path = line[3:] if len(line) > 3 else ""
                if " -> " in path:
                    old, path = path.split(" -> ", 1)
                else:
                    old = None
                entry = {"status": xy.strip() or "?", "xy": xy,
                         "index_status": xy[0], "worktree_status": xy[1],
                         "path": path.strip().strip('"')}
                if old:
                    entry["orig_path"] = old.strip().strip('"')
                entries.append(entry)
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                if isinstance(item, dict):
                    entries.append(dict(item))
                elif isinstance(item, str) and item.strip():
                    xy = item[:2]
                    entries.append({"status": xy.strip() or "?", "xy": xy,
                                    "path": item[3:].strip().strip('"')})
        return {"branch": self._current_branch(),
                "dirty": bool(entries), "entries": entries}

    def _untracked_diff(self, rel: Optional[str],
                        budget: int) -> str:
        """Synthetic unified diff for untracked files.

        Plain ``git diff`` omits new files -- exactly the shape a
        feature-add job produces -- so the verifier/security review
        would never see their content.  Read-only: lists via
        ``ls-files --others`` and renders added lines without
        touching the user's index (no ``add -N``).  Symlinks are not
        followed; binary files are noted, not dumped.
        """
        result = self.ws.git("ls-files", "--others",
                             "--exclude-standard", "-z", check=False)
        if result.get("exit_code") != 0:
            return ""
        names = [n for n in (result.get("stdout") or "").split("\x00")
                 if n]
        root = Path(self.ws.root)
        parts: List[str] = []
        used = 0
        for name in sorted(names):
            if rel is not None and not (
                    name == rel or name.startswith(rel.rstrip("/") + "/")):
                continue
            if name.split("/")[0] in (".git", ".nova-coding"):
                continue
            if used >= budget:
                parts.append("... (untracked diff truncated)\n")
                break
            target = root / name
            header = ("diff --git a/%s b/%s\nnew file\n"
                      "--- /dev/null\n+++ b/%s\n" % (name, name, name))
            try:
                if target.is_symlink():
                    body = "@@ -0,0 +1 @@\n+%s\n" % target.readlink()
                elif not target.is_file():
                    continue
                else:
                    raw = target.read_bytes()[:budget]
                    if b"\x00" in raw:
                        body = ("Binary file b/%s (untracked, %d bytes) "
                                "not shown\n" % (name, target.stat().st_size))
                    else:
                        text = raw.decode("utf-8", "replace")
                        lines = text.splitlines()
                        body = "@@ -0,0 +%d @@\n" % len(lines) + "".join(
                            "+" + line + "\n" for line in lines)
                        if text and not text.endswith("\n"):
                            body += "\\ No newline at end of file\n"
            except OSError:
                continue
            chunk = header + body
            parts.append(chunk)
            used += len(chunk)
        return "".join(parts)

    def diff(self, staged: bool = False,
             path: Optional[str] = None) -> Dict[str, Any]:
        args = ["diff"]
        if staged:
            args.append("--cached")
        rel = None
        if path is not None:
            rel = self._jailed_rel(path, "diff")
            args += ["--", rel]
        result = self._git("diff", *args)
        text = result.get("stdout") or ""
        if not staged:
            # Include untracked new files so diff review sees them.
            text += self._untracked_diff(
                rel, max(0, MAX_DIFF_CHARS - len(text)))
        truncated = len(text) > MAX_DIFF_CHARS
        return {"diff": text[:MAX_DIFF_CHARS], "staged": bool(staged),
                "path": rel, "truncated": truncated}

    def log(self, limit: int = 20) -> List[Dict[str, Any]]:
        if not isinstance(limit, int) or isinstance(limit, bool) \
                or limit < 1 or limit > 1000:
            raise self._fail("log", "limit must be an integer in 1..1000")
        fmt = "%H%x1f%s%x1f%an%x1f%aI%x1e"
        result = self.ws.git("log", "-n", str(limit),
                             "--pretty=format:" + fmt, check=False)
        if result.get("exit_code") != 0:
            stderr = result.get("stderr") or ""
            if "does not have any commits" in stderr \
                    or "bad default revision" in stderr \
                    or "unknown revision" in stderr:
                return []
            raise self._fail("log", "git log failed: %s" % stderr.strip()[:2000])
        commits = []
        for record in (result.get("stdout") or "").split("\x1e"):
            record = record.strip("\n")
            if not record.strip():
                continue
            parts = record.split("\x1f")
            while len(parts) < 4:
                parts.append("")
            commits.append({"hash": parts[0], "subject": parts[1],
                            "author": parts[2], "date": parts[3]})
        return commits

    def branch_list(self) -> List[Dict[str, Any]]:
        result = self._git(
            "branch_list", "branch",
            "--format=%(refname:short)%09%(HEAD)")
        branches = []
        for line in (result.get("stdout") or "").splitlines():
            if not line.strip():
                continue
            name, _, head = line.partition("\t")
            name = name.strip()
            branches.append({
                "name": name,
                "current": head.strip() == "*",
                "protected": name in self.protected_branches,
            })
        return branches

    # ------------------------------------------------------------------
    # mutations
    # ------------------------------------------------------------------
    def branch_create(self, name: str) -> Dict[str, Any]:
        """Create a branch at HEAD.  Never checks it out."""
        self._validate_refname(name, "branch_create")
        self._git("branch_create", "branch", name)
        evidence_id = self._record_evidence(
            "git branch_create: %s" % name, "",
            {"operation": "branch_create", "branch": name})
        return {"branch": name, "created": True, "evidence_id": evidence_id}

    def add(self, paths: Union[str, Sequence[str]]) -> Dict[str, Any]:
        if isinstance(paths, (str, Path)):
            paths = [paths]  # type: ignore[list-item]
        if not paths:
            raise self._fail("add", "no paths given to stage")
        rels = [self._jailed_rel(p, "add") for p in paths]
        self._git("add", "add", "--", *rels)
        evidence_id = self._record_evidence(
            "git add: %s" % ", ".join(rels), "",
            {"operation": "add", "paths": rels})
        return {"added": rels, "paths": rels, "evidence_id": evidence_id}

    def commit(self, message: str, author_name: Optional[str] = None,
               author_email: Optional[str] = None,
               only_paths: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Commit.  With ``only_paths``, commit exactly those paths
        (``git commit --only``): unrelated pre-staged changes are
        neither committed nor unstaged.  Without it, commit the
        whole index (legacy behaviour for direct callers)."""
        if not isinstance(message, str) or not message.strip():
            raise self._fail("commit", "commit message must be non-empty")
        message = message.strip()
        first_line = message.splitlines()[0]
        if len(first_line) > MAX_SUBJECT_CHARS:
            raise self._fail(
                "commit",
                "commit subject exceeds %d chars (%d)"
                % (MAX_SUBJECT_CHARS, len(first_line)))
        name = author_name if author_name is not None else DEFAULT_AUTHOR_NAME
        email = (author_email if author_email is not None
                 else DEFAULT_AUTHOR_EMAIL)
        if not isinstance(name, str) or not name.strip() \
                or "\n" in name or "<" in name or ">" in name:
            raise self._fail("commit", "invalid author name: %r" % (name,))
        if not isinstance(email, str) or "@" not in email \
                or any(c in email for c in " \t\n<>"):
            raise self._fail("commit", "invalid author email: %r" % (email,))
        rels: List[str] = []
        if only_paths is not None:
            if not only_paths:
                raise self._fail("commit", "no paths given to commit")
            rels = [self._jailed_rel(p, "commit") for p in only_paths]
        else:
            staged_check = self.ws.git("diff", "--cached", "--quiet",
                                       check=False)
            if staged_check.get("exit_code") == 0:
                raise self._fail("commit", "nothing staged to commit")
            if staged_check.get("exit_code") != 1:
                raise self._fail(
                    "commit",
                    "could not inspect index: %s"
                    % (staged_check.get("stderr") or "").strip()[:1000])
        # Identity via env, not -c: caller -c is refused by the
        # workspace so neutralisation pins cannot be overridden.
        identity = {"GIT_AUTHOR_NAME": name.strip(),
                    "GIT_AUTHOR_EMAIL": email.strip(),
                    "GIT_COMMITTER_NAME": name.strip(),
                    "GIT_COMMITTER_EMAIL": email.strip()}
        argv = ["commit", "-m", message]
        if rels:
            argv += ["--only", "--"] + rels
        result = self._git("commit", *argv, env_extra=identity)
        head = self._git("commit", "rev-parse", "HEAD")
        commit_hash = (head.get("stdout") or "").strip()
        branch = self._current_branch()
        evidence_id = self._record_evidence(
            "git commit %s on %s: %s" % (commit_hash[:12], branch, first_line),
            result.get("stdout") or "",
            {"operation": "commit", "hash": commit_hash, "branch": branch,
             "subject": first_line, "paths": rels or None})
        return {"hash": commit_hash, "message": message, "branch": branch,
                "paths": rels or None, "evidence_id": evidence_id}

    def stash_push(self, message: Optional[str] = None) -> Dict[str, Any]:
        args = ["stash", "push"]
        if message:
            if not isinstance(message, str):
                raise self._fail("stash_push", "message must be a string")
            args += ["-m", message]
        result = self._git("stash_push", *args)
        output = (result.get("stdout") or "").strip()
        stashed = "No local changes" not in output
        evidence_id = self._record_evidence(
            "git stash_push: %s" % ("stashed" if stashed else "nothing to stash"),
            output, {"operation": "stash_push", "stashed": stashed})
        return {"stashed": stashed, "output": output,
                "evidence_id": evidence_id}

    def stash_pop(self) -> Dict[str, Any]:
        result = self._git("stash_pop", "stash", "pop")
        output = (result.get("stdout") or "").strip()
        evidence_id = self._record_evidence(
            "git stash_pop", output, {"operation": "stash_pop"})
        return {"popped": True, "output": output,
                "evidence_id": evidence_id}

    def push(self, remote: str = "origin", branch: Optional[str] = None,
             confirm: bool = False) -> Dict[str, Any]:
        """Push a non-protected branch.  Triple-gated; never force."""
        if not self.push_enabled:
            raise self._fail(
                "push", "push is disabled (push_enabled=False at construction)")
        if confirm is not True:
            raise self._fail(
                "push", "push requires explicit confirm=True")
        if not isinstance(remote, str) or not _REMOTE_RE.match(remote):
            raise self._fail("push", "invalid remote name: %r" % (remote,))
        target = branch if branch is not None else self._current_branch()
        if not target:
            raise self._fail("push", "no branch to push (detached HEAD?)")
        self._validate_refname(target, "push")
        if target in self.protected_branches:
            raise self._fail(
                "push",
                "refusing to push protected branch %r" % (target,),
                context="protected=%r" % (self.protected_branches,))
        result = self._git("push", "push", remote, target)
        output = ((result.get("stdout") or "")
                  + (result.get("stderr") or "")).strip()
        evidence_id = self._record_evidence(
            "git push %s %s" % (remote, target), output,
            {"operation": "push", "remote": remote, "branch": target})
        return {"pushed": True, "remote": remote, "branch": target,
                "output": output, "evidence_id": evidence_id}


__all__ = ["GitOps", "MAX_DIFF_CHARS", "MAX_SUBJECT_CHARS"]
