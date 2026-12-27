"""File editing engine for NOVA v1.2 Phase 2 coding tools.

All paths go through ``CodingWorkspace.resolve`` (the jail).  Every
successful mutation:

* snapshots the originals under ``state_dir/backups/<id>/`` with an
  undo-record ``manifest.json`` (see :meth:`Editor.undo_last`),
* writes atomically (temp file in the same directory + ``os.replace``),
* returns a unified-diff artifact, and
* records an evidence-ledger entry (``kind="edit"``) when a ledger is
  supplied.

Failures (validation or I/O) append a :class:`FailureRecord` when a
failure store is supplied, then raise :class:`CodingError`.
``multi_edit`` and ``apply_unified_diff`` are all-or-nothing: every
change is staged and validated in memory before any byte is written,
and a write failure rolls the originals back.

Text is handled internally with ``\\n`` newlines; the dominant newline
style of an existing file (LF vs CRLF) is restored on write.  Files
are capped at 2 MiB.
"""
from __future__ import annotations

import datetime as _dt
import difflib
import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nova.coding.workspace import CodingError
from nova.compute.evidence import FailureRecord

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 2 * 1024 * 1024
_DIFF_EXCERPT_CAP = 8000


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _detect_newline(raw: bytes) -> str:
    crlf = raw.count(b"\r\n")
    lone_lf = raw.count(b"\n") - crlf
    return "\r\n" if crlf > lone_lf else "\n"


def _unified_diff(rel: str, old: Optional[str], new: Optional[str]) -> str:
    old_lines = (old or "").splitlines()
    new_lines = (new or "").splitlines()
    diff = difflib.unified_diff(
        old_lines, new_lines,
        fromfile="/dev/null" if old is None else "a/" + rel,
        tofile="/dev/null" if new is None else "b/" + rel,
        lineterm="",
    )
    text = "\n".join(diff)
    return text + "\n" if text else ""


class Editor:
    """Jailed file editor bound to one :class:`CodingWorkspace`."""

    def __init__(self, ws: Any, ledger: Any = None, failures: Any = None) -> None:
        self.ws = ws
        self.ledger = ledger
        self.failures = failures

    # ------------------------------------------------------------------
    # evidence / failure plumbing
    # ------------------------------------------------------------------
    def _record_evidence(self, claim: str, diff: str, extra: Dict[str, Any]) -> Optional[str]:
        if self.ledger is None:
            return None
        try:
            return self.ledger.record(
                claim, kind="edit", extra=extra,
                outputs_excerpt=diff[:_DIFF_EXCERPT_CAP])
        except Exception:
            return None

    def _record_failure(self, attempt: str, context: str, evidence: str) -> None:
        if self.failures is None:
            return
        try:
            self.failures.append(FailureRecord(
                attempt=attempt, context=context,
                failure_evidence=evidence[:_DIFF_EXCERPT_CAP],
                tags=["coding", "edit"], provenance="nova.coding.edit"))
        except Exception:
            pass

    def _fail(self, operation: str, detail: str, context: str = "") -> CodingError:
        self._record_failure("edit %s" % operation, context or operation, detail)
        return CodingError(detail)

    # ------------------------------------------------------------------
    # path / content helpers
    # ------------------------------------------------------------------
    def _resolve(self, path: Any, operation: str,
                 must_exist: bool = False) -> Tuple[str, Path]:
        if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
            raise self._fail(operation, "path must be a non-empty string",
                             context=repr(path))
        try:
            resolved = Path(self.ws.resolve(str(path), must_exist=must_exist))
            rel = str(self.ws.rel(resolved))
        except CodingError as exc:
            self._record_failure("edit %s %s" % (operation, path),
                                 "path resolution", str(exc))
            raise
        parts = Path(rel).parts
        if parts and parts[0] in (".git", ".nova-coding"):
            raise self._fail(operation,
                             "refusing to edit inside %s: %s"
                             % (parts[0], rel))
        # Never edit our own state dir (backups/ledger live there).
        try:
            state_rel = str(self.ws.rel(Path(self.ws.state_dir)))
        except Exception:
            state_rel = ""
        if state_rel and state_rel != "." and (
                rel == state_rel or rel.startswith(state_rel.rstrip("/") + "/")):
            raise self._fail(operation,
                             "refusing to edit inside coding state dir: %s" % rel)
        return rel, resolved

    def _read_original(self, rel: str, resolved: Path,
                       operation: str) -> Tuple[Optional[bytes], Optional[str], str]:
        """(raw bytes, normalized text, newline style); Nones if absent."""
        if not resolved.exists():
            return None, None, "\n"
        if resolved.is_dir():
            raise self._fail(operation, "path is a directory: %s" % rel)
        raw = resolved.read_bytes()
        if len(raw) > MAX_FILE_BYTES:
            raise self._fail(
                operation,
                "file exceeds %d byte cap: %s (%d bytes)"
                % (MAX_FILE_BYTES, rel, len(raw)))
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise self._fail(operation, "file is not valid UTF-8 text: %s" % rel,
                             context=str(exc))
        return raw, _normalize(text), _detect_newline(raw)

    def _check_content(self, content: Any, operation: str, rel: str) -> str:
        if not isinstance(content, str):
            raise self._fail(operation, "content for %s must be a string" % rel)
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise self._fail(
                operation,
                "content exceeds %d byte cap for %s" % (MAX_FILE_BYTES, rel))
        return _normalize(content)

    # ------------------------------------------------------------------
    # staging: ops mutate `staged` {rel: Optional[str]} in memory only
    # ------------------------------------------------------------------
    def _stage_load(self, staged: Dict[str, Optional[str]],
                    originals: Dict[str, Optional[bytes]],
                    newlines: Dict[str, str],
                    path: Any, operation: str) -> Tuple[str, Optional[str]]:
        rel, resolved = self._resolve(path, operation)
        if rel not in originals:
            raw, text, newline = self._read_original(rel, resolved, operation)
            originals[rel] = raw
            newlines[rel] = newline
            staged[rel] = text
        return rel, staged[rel]

    def _op_create(self, staged, originals, newlines, spec: Dict[str, Any]) -> str:
        rel, current = self._stage_load(
            staged, originals, newlines, spec.get("path"), "create_file")
        if current is not None and not spec.get("overwrite"):
            raise self._fail("create_file", "file already exists: %s" % rel)
        staged[rel] = self._check_content(spec.get("content"), "create_file", rel)
        return rel

    def _op_replace(self, staged, originals, newlines, spec: Dict[str, Any]) -> str:
        rel, current = self._stage_load(
            staged, originals, newlines, spec.get("path"), "replace_block")
        if current is None:
            raise self._fail("replace_block", "file does not exist: %s" % rel)
        old, new = spec.get("old"), spec.get("new")
        if not isinstance(old, str) or old == "":
            raise self._fail("replace_block",
                             "old block must be a non-empty string (%s)" % rel)
        if not isinstance(new, str):
            raise self._fail("replace_block",
                             "new block must be a string (%s)" % rel)
        old_n, new_n = _normalize(old), _normalize(new)
        count = current.count(old_n)
        if count == 0:
            raise self._fail(
                "replace_block",
                "old block not found in %s (0 matches)" % rel,
                context="old block excerpt: %r" % old_n[:200])
        if count > 1:
            raise self._fail(
                "replace_block",
                "old block matches %d times in %s; unique match required"
                % (count, rel),
                context="old block excerpt: %r" % old_n[:200])
        staged[rel] = self._check_content(
            current.replace(old_n, new_n, 1), "replace_block", rel)
        return rel

    def _op_insert(self, staged, originals, newlines, spec: Dict[str, Any]) -> str:
        rel, current = self._stage_load(
            staged, originals, newlines, spec.get("path"), "insert_lines")
        if current is None:
            raise self._fail("insert_lines", "file does not exist: %s" % rel)
        line, text = spec.get("line"), spec.get("text")
        if not isinstance(line, int) or isinstance(line, bool):
            raise self._fail("insert_lines", "line must be an integer (%s)" % rel)
        if not isinstance(text, str):
            raise self._fail("insert_lines", "text must be a string (%s)" % rel)
        lines = current.splitlines()
        if line < 1 or line > len(lines) + 1:
            raise self._fail(
                "insert_lines",
                "line %d out of range 1..%d for %s" % (line, len(lines) + 1, rel))
        had_trailing = current.endswith("\n") or current == ""
        new_lines = _normalize(text).splitlines()
        lines[line - 1:line - 1] = new_lines
        result = "\n".join(lines)
        if lines and (had_trailing or line > len(lines) - len(new_lines)):
            result += "\n"
        staged[rel] = self._check_content(result, "insert_lines", rel)
        return rel

    def _op_delete_lines(self, staged, originals, newlines,
                         spec: Dict[str, Any]) -> str:
        rel, current = self._stage_load(
            staged, originals, newlines, spec.get("path"), "delete_lines")
        if current is None:
            raise self._fail("delete_lines", "file does not exist: %s" % rel)
        start, end = spec.get("start"), spec.get("end")
        lines = current.splitlines()
        if (not isinstance(start, int) or not isinstance(end, int)
                or isinstance(start, bool) or isinstance(end, bool)
                or start < 1 or end < start or end > len(lines)):
            raise self._fail(
                "delete_lines",
                "invalid line range %r..%r for %s (%d lines)"
                % (start, end, rel, len(lines)))
        had_trailing = current.endswith("\n")
        del lines[start - 1:end]
        result = "\n".join(lines)
        if lines and had_trailing:
            result += "\n"
        staged[rel] = self._check_content(result, "delete_lines", rel)
        return rel

    def _op_delete(self, staged, originals, newlines, spec: Dict[str, Any]) -> str:
        rel, current = self._stage_load(
            staged, originals, newlines, spec.get("path"), "delete_file")
        if current is None:
            raise self._fail("delete_file", "file does not exist: %s" % rel)
        staged[rel] = None
        return rel

    _OPS = {
        "create": "_op_create", "create_file": "_op_create",
        "replace": "_op_replace", "replace_block": "_op_replace",
        "insert": "_op_insert", "insert_lines": "_op_insert",
        "delete_lines": "_op_delete_lines",
        "delete": "_op_delete", "delete_file": "_op_delete",
    }

    # ------------------------------------------------------------------
    # commit / backup / rollback
    # ------------------------------------------------------------------
    def _atomic_write(self, resolved: Path, data: bytes) -> None:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        mode = None
        if resolved.exists():
            mode = resolved.stat().st_mode & 0o777
        fd, tmp = tempfile.mkstemp(dir=str(resolved.parent),
                                   prefix=".nova-edit-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if mode is not None:
                os.chmod(tmp, mode)
            os.replace(tmp, resolved)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _write_backup(self, operation: str, rels: List[str],
                      originals: Dict[str, Optional[bytes]]) -> Tuple[str, Path, Dict[str, Any]]:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        backup_id = "%s-%s" % (stamp, uuid.uuid4().hex[:8])
        backup_dir = Path(self.ws.state_dir) / "backups" / backup_id
        backup_dir.mkdir(parents=True, exist_ok=False)
        entries = []
        for index, rel in enumerate(rels):
            raw = originals.get(rel)
            blob = None
            if raw is not None:
                blob = "%04d.blob" % index
                (backup_dir / blob).write_bytes(raw)
            entries.append({"path": rel, "existed": raw is not None,
                            "backup_file": blob})
        manifest = {"id": backup_id, "timestamp": _now(),
                    "operation": operation, "paths": entries,
                    "undone": False, "rolled_back": False}
        (backup_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return backup_id, backup_dir, manifest

    @staticmethod
    def _save_manifest(backup_dir: Path, manifest: Dict[str, Any]) -> None:
        (backup_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    def _commit(self, operation: str, staged: Dict[str, Optional[str]],
                originals: Dict[str, Optional[bytes]],
                newlines: Dict[str, str]) -> Dict[str, Any]:
        # Only paths whose final state differs from the original.
        changed: List[str] = []
        for rel, new_text in staged.items():
            raw = originals.get(rel)
            old_text = None if raw is None else _normalize(raw.decode("utf-8"))
            if old_text != new_text:
                changed.append(rel)
        if not changed:
            diff = ""
            evidence_id = self._record_evidence(
                "edit %s: no changes" % operation, diff,
                {"operation": operation, "paths": sorted(staged),
                 "backup_id": None, "noop": True})
            return {"path": next(iter(staged), None),
                    "paths": sorted(staged), "diff": diff,
                    "evidence_id": evidence_id, "backup_id": None,
                    "changed": False}
        backup_id, backup_dir, manifest = self._write_backup(
            operation, changed, originals)
        diffs = []
        try:
            for rel in changed:
                raw = originals.get(rel)
                old_text = None if raw is None else _normalize(raw.decode("utf-8"))
                new_text = staged[rel]
                diffs.append(_unified_diff(rel, old_text, new_text))
                resolved = Path(self.ws.resolve(rel))
                if new_text is None:
                    if resolved.exists():
                        resolved.unlink()
                else:
                    data = new_text.replace("\n", newlines.get(rel, "\n"))
                    self._atomic_write(resolved, data.encode("utf-8"))
        except Exception as exc:
            # Roll back every touched path to its original bytes.
            for rel in changed:
                try:
                    resolved = Path(self.ws.resolve(rel))
                    raw = originals.get(rel)
                    if raw is None:
                        if resolved.exists():
                            resolved.unlink()
                    else:
                        self._atomic_write(resolved, raw)
                except Exception:
                    logger.exception("rollback failed for %s", rel)
            manifest["undone"] = True
            manifest["rolled_back"] = True
            try:
                self._save_manifest(backup_dir, manifest)
            except Exception:
                logger.exception("saving rollback manifest failed")
            raise self._fail(
                operation,
                "write failed and originals were rolled back: %s" % exc,
                context="paths=%r backup_id=%s" % (changed, backup_id))
        diff = "".join(diffs)
        evidence_id = self._record_evidence(
            "edit %s: %s" % (operation, ", ".join(changed)), diff,
            {"operation": operation, "paths": changed, "backup_id": backup_id})
        return {"path": changed[0] if len(changed) == 1 else None,
                "paths": changed, "diff": diff,
                "evidence_id": evidence_id, "backup_id": backup_id,
                "changed": True}

    def _single(self, operation: str, spec: Dict[str, Any]) -> Dict[str, Any]:
        staged: Dict[str, Optional[str]] = {}
        originals: Dict[str, Optional[bytes]] = {}
        newlines: Dict[str, str] = {}
        getattr(self, self._OPS[operation])(staged, originals, newlines, spec)
        return self._commit(operation, staged, originals, newlines)

    # ------------------------------------------------------------------
    # public single-file operations
    # ------------------------------------------------------------------
    def create_file(self, path: str, content: str,
                    overwrite: bool = False) -> Dict[str, Any]:
        return self._single("create_file",
                            {"path": path, "content": content,
                             "overwrite": overwrite})

    def replace_block(self, path: str, old: str, new: str) -> Dict[str, Any]:
        return self._single("replace_block",
                            {"path": path, "old": old, "new": new})

    def insert_lines(self, path: str, line: int, text: str) -> Dict[str, Any]:
        """Insert ``text`` before 1-based ``line`` (``len+1`` appends)."""
        return self._single("insert_lines",
                            {"path": path, "line": line, "text": text})

    def delete_lines(self, path: str, start: int, end: int) -> Dict[str, Any]:
        """Delete 1-based inclusive line range ``start..end``."""
        return self._single("delete_lines",
                            {"path": path, "start": start, "end": end})

    def delete_file(self, path: str) -> Dict[str, Any]:
        return self._single("delete_file", {"path": path})

    def multi_edit(self, edits: List[Dict[str, Any]]) -> Dict[str, Any]:
        """All-or-nothing transaction over a list of edit dicts.

        Each edit: ``{"op": create|replace|insert|delete_lines|delete,
        "path": ..., ...}`` with the fields of the matching single op
        (create: content/overwrite; replace: old/new; insert:
        line/text; delete_lines: start/end).  All edits are staged and
        validated in memory first; any failure leaves the tree
        untouched (including deleting nothing that was only staged).
        """
        if not isinstance(edits, list) or not edits:
            raise self._fail("multi_edit", "edits must be a non-empty list")
        staged: Dict[str, Optional[str]] = {}
        originals: Dict[str, Optional[bytes]] = {}
        newlines: Dict[str, str] = {}
        for index, spec in enumerate(edits):
            if not isinstance(spec, dict):
                raise self._fail("multi_edit",
                                 "edit %d is not a dict" % index)
            op = spec.get("op")
            handler = self._OPS.get(op) if isinstance(op, str) else None
            if handler is None:
                raise self._fail("multi_edit",
                                 "edit %d has unknown op %r" % (index, op))
            getattr(self, handler)(staged, originals, newlines, spec)
        return self._commit("multi_edit", staged, originals, newlines)

    # ------------------------------------------------------------------
    # unified diff application
    # ------------------------------------------------------------------
    def apply_unified_diff(self, diff_text: str,
                           dry_run: bool = False) -> Dict[str, Any]:
        """Apply a unified diff (own parser; no external ``patch``).

        Supports ``---``/``+++`` headers, ``@@`` hunks with
        context/add/remove lines, ``/dev/null`` create/delete, and
        multi-file diffs (all-or-nothing).  Binary diffs and renames
        are rejected.  ``dry_run`` validates and reports only.
        """
        operation = "apply_unified_diff"
        if not isinstance(diff_text, str) or not diff_text.strip():
            raise self._fail(operation, "diff_text must be a non-empty string")
        if "Binary files" in diff_text or "GIT binary patch" in diff_text:
            raise self._fail(operation, "binary diffs are not supported")
        sections = self._parse_diff(diff_text)
        if not sections:
            raise self._fail(operation, "no file sections found in diff")
        staged: Dict[str, Optional[str]] = {}
        originals: Dict[str, Optional[bytes]] = {}
        newlines: Dict[str, str] = {}
        for section in sections:
            self._stage_diff_section(section, staged, originals, newlines)
        if dry_run:
            diffs = []
            for rel, new_text in staged.items():
                raw = originals.get(rel)
                old_text = None if raw is None else _normalize(raw.decode("utf-8"))
                diffs.append(_unified_diff(rel, old_text, new_text))
            return {"path": next(iter(staged), None),
                    "paths": sorted(staged), "diff": "".join(diffs),
                    "evidence_id": None, "backup_id": None,
                    "dry_run": True, "applied": False, "changed": True}
        result = self._commit(operation, staged, originals, newlines)
        result["dry_run"] = False
        result["applied"] = True
        return result

    @staticmethod
    def _diff_header_path(raw: str) -> Optional[str]:
        """Header path after ---/+++; None means /dev/null."""
        value = raw.strip().split("\t")[0].strip()
        if value == "/dev/null":
            return None
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]
        if value.startswith(("a/", "b/")):
            value = value[2:]
        return value

    def _parse_diff(self, diff_text: str) -> List[Dict[str, Any]]:
        operation = "apply_unified_diff"
        lines = _normalize(diff_text).split("\n")
        sections: List[Dict[str, Any]] = []
        i = 0
        hunk_re = re.compile(
            r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
        while i < len(lines):
            line = lines[i]
            if line.startswith("diff --git ") or line.startswith("index ") \
                    or line.startswith(("new file mode", "deleted file mode",
                                        "old mode", "new mode",
                                        "similarity index", "rename from",
                                        "rename to")):
                if line.startswith(("rename from", "rename to")):
                    raise self._fail(operation, "renames are not supported")
                i += 1
                continue
            if not line.startswith("--- "):
                if line.strip() == "":
                    i += 1
                    continue
                raise self._fail(operation,
                                 "unexpected line in diff: %r" % line[:120])
            old_path = self._diff_header_path(line[4:])
            i += 1
            if i >= len(lines) or not lines[i].startswith("+++ "):
                raise self._fail(operation, "missing +++ header after ---")
            new_path = self._diff_header_path(lines[i][4:])
            i += 1
            hunks = []
            while i < len(lines) and lines[i].startswith("@@"):
                match = hunk_re.match(lines[i])
                if not match:
                    raise self._fail(operation,
                                     "malformed hunk header: %r" % lines[i][:120])
                old_start = int(match.group(1))
                old_count = int(match.group(2)) if match.group(2) is not None else 1
                new_start = int(match.group(3))
                new_count = int(match.group(4)) if match.group(4) is not None else 1
                i += 1
                body: List[Tuple[str, str]] = []
                seen_old = seen_new = 0
                while seen_old < old_count or seen_new < new_count:
                    if i >= len(lines):
                        raise self._fail(operation, "truncated hunk body")
                    body_line = lines[i]
                    if body_line.startswith("\\"):
                        body.append(("\\", body_line))
                        i += 1
                        continue
                    if body_line == "":
                        kind, text = " ", ""
                    elif body_line[0] in " +-":
                        kind, text = body_line[0], body_line[1:]
                    else:
                        raise self._fail(
                            operation,
                            "malformed hunk line: %r" % body_line[:120])
                    if kind in " -":
                        seen_old += 1
                    if kind in " +":
                        seen_new += 1
                    if seen_old > old_count or seen_new > new_count:
                        raise self._fail(operation,
                                         "hunk body exceeds declared counts")
                    body.append((kind, text))
                    i += 1
                # A trailing "\ No newline" marker belongs to this hunk.
                if i < len(lines) and lines[i].startswith("\\"):
                    body.append(("\\", lines[i]))
                    i += 1
                hunks.append({"old_start": old_start, "old_count": old_count,
                              "new_start": new_start, "new_count": new_count,
                              "body": body})
            if not hunks:
                raise self._fail(operation,
                                 "file section without hunks: %r" % (old_path,))
            sections.append({"old_path": old_path, "new_path": new_path,
                             "hunks": hunks})
        return sections

    def _stage_diff_section(self, section, staged, originals, newlines) -> None:
        operation = "apply_unified_diff"
        old_path, new_path = section["old_path"], section["new_path"]
        if old_path is None and new_path is None:
            raise self._fail(operation, "diff section has /dev/null on both sides")
        if old_path is not None and new_path is not None and old_path != new_path:
            raise self._fail(operation,
                             "renames are not supported: %s -> %s"
                             % (old_path, new_path))
        target = new_path if new_path is not None else old_path
        if target is None or target.startswith("/") or ".." in Path(target).parts:
            raise self._fail(operation, "unsafe path in diff: %r" % (target,))
        rel, current = self._stage_load(staged, originals, newlines,
                                        target, operation)
        if old_path is None and current is not None:
            raise self._fail(operation,
                             "diff creates %s but it already exists" % rel)
        if old_path is not None and current is None:
            raise self._fail(operation,
                             "diff modifies %s but it does not exist" % rel)
        working = (current or "").splitlines()
        had_trailing = bool(current) and current.endswith("\n")
        no_trailing_marker = False
        delta = 0
        for hunk in section["hunks"]:
            old_seg = [t for k, t in hunk["body"] if k in " -"]
            new_seg = [t for k, t in hunk["body"] if k in " +"]
            if hunk["old_count"] == 0:
                pos = hunk["old_start"] + delta
            else:
                pos = hunk["old_start"] - 1 + delta
            if pos < 0 or pos + len(old_seg) > len(working):
                raise self._fail(
                    operation,
                    "hunk for %s does not apply (position out of range)" % rel)
            if working[pos:pos + len(old_seg)] != old_seg:
                raise self._fail(
                    operation,
                    "hunk context mismatch in %s at line %d"
                    % (rel, hunk["old_start"]),
                    context="expected %r found %r"
                            % (old_seg[:5], working[pos:pos + len(old_seg)][:5]))
            working[pos:pos + len(old_seg)] = new_seg
            delta += len(new_seg) - len(old_seg)
            # Track a "\ No newline at end of file" marker on the new side.
            body = hunk["body"]
            for idx, (kind, _text) in enumerate(body):
                if kind == "\\" and idx > 0 and body[idx - 1][0] in " +":
                    if pos + len(new_seg) >= len(working):
                        no_trailing_marker = True
        if new_path is None:
            if working:
                raise self._fail(
                    operation,
                    "delete diff for %s leaves content behind" % rel)
            staged[rel] = None
            return
        result = "\n".join(working)
        if working and not no_trailing_marker:
            # Created/appended content ends with a newline unless the
            # original lacked one and nothing was added at the end.
            if old_path is None or had_trailing or section["hunks"][-1]["new_count"]:
                result += "\n"
        staged[rel] = self._check_content(result, operation, rel)

    # ------------------------------------------------------------------
    # backups / undo
    # ------------------------------------------------------------------
    def _backup_manifests(self) -> List[Tuple[Path, Dict[str, Any]]]:
        base = Path(self.ws.state_dir) / "backups"
        found = []
        if base.is_dir():
            for manifest_path in sorted(base.glob("*/manifest.json")):
                try:
                    manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                found.append((manifest_path.parent, manifest))
        found.sort(key=lambda item: item[1].get("id", ""))
        return found

    def list_backups(self) -> List[Dict[str, Any]]:
        """Backup records, newest first."""
        return [{"id": m.get("id"), "timestamp": m.get("timestamp"),
                 "operation": m.get("operation"),
                 "paths": [p.get("path") for p in m.get("paths", [])],
                 "undone": bool(m.get("undone"))}
                for _dir, m in reversed(self._backup_manifests())]

    def undo_last(self) -> Dict[str, Any]:
        """Restore the most recent not-yet-undone edit's originals."""
        for backup_dir, manifest in reversed(self._backup_manifests()):
            if manifest.get("undone"):
                continue
            restored = []
            for entry in manifest.get("paths", []):
                rel = entry["path"]
                resolved = Path(self.ws.resolve(rel))
                if entry.get("existed"):
                    data = (backup_dir / entry["backup_file"]).read_bytes()
                    self._atomic_write(resolved, data)
                elif resolved.exists():
                    resolved.unlink()
                restored.append(rel)
            manifest["undone"] = True
            self._save_manifest(backup_dir, manifest)
            evidence_id = self._record_evidence(
                "edit undo_last: %s" % ", ".join(restored), "",
                {"operation": "undo_last", "paths": restored,
                 "backup_id": manifest.get("id")})
            return {"path": restored[0] if len(restored) == 1 else None,
                    "paths": restored, "restored": restored, "diff": "",
                    "evidence_id": evidence_id,
                    "backup_id": manifest.get("id")}
        raise self._fail("undo_last", "no edit backup available to undo")


__all__ = ["Editor", "MAX_FILE_BYTES"]
