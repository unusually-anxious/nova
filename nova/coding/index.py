"""Incremental SQLite code index + context packs (v1.2 Phase 2).

The index lives at ``<root>/.nova-coding/index.sqlite`` with three
tables -- ``files(path, sha, mtime, size, language)``,
``symbols(name, kind, path, line)``, ``imports(module, path)``.
Rebuilding is incremental: a file whose sha is unchanged is not
reparsed (only its mtime/size are refreshed), changed files are
reparsed, and vanished files are deleted from every table.

``context_pack`` ranks symbol matches above filename matches above text
matches and returns bounded, redacted, untrusted-delimited snippets
with ``path:line`` citations -- the unit a model should cite rather
than inventing locations.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from nova.compute.evidence import redact_secrets

from .explore import (
    MAX_FILE_BYTES,
    _is_binary,
    _read_text_bounded,
    delimit_untrusted,
    iter_workspace_files,
    js_imports,
    outline as _outline,
    python_imports,
    symbols_for_text,
)
from .workspace import CodingError, CodingWorkspace

_LANGUAGES = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript",
    ".cts": "typescript",
    ".json": "json", ".toml": "toml", ".md": "markdown",
    ".txt": "text", ".yml": "yaml", ".yaml": "yaml",
    ".html": "html", ".css": "css", ".sh": "shell", ".rs": "rust",
    ".go": "go", ".java": "java", ".c": "c", ".h": "c",
    ".cpp": "cpp", ".hpp": "cpp",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    sha TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    language TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS symbols (
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    line INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS imports (
    module TEXT NOT NULL,
    path TEXT NOT NULL,
    PRIMARY KEY (module, path)
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(path);
CREATE INDEX IF NOT EXISTS idx_imports_module ON imports(module);
CREATE INDEX IF NOT EXISTS idx_imports_path ON imports(path);
"""


def _language_for(rel: str) -> str:
    return _LANGUAGES.get(Path(rel).suffix.lower(), "text")


def _module_for_path(rel: str) -> Optional[str]:
    """Dotted Python module a path provides, or None."""
    if not rel.endswith(".py"):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return None
    return ".".join(parts)


class CodeIndex:
    """SQLite index over one :class:`CodingWorkspace`."""

    def __init__(self, ws: CodingWorkspace) -> None:
        self.ws = ws
        self.db_path = ws.state_dir / "index.sqlite"
        # Alias: some callers reach for .path / .db_path interchangeably.
        self.path = self.db_path

    # -- connection ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.ws._ensure_state()
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        return conn

    def _ensure_built(self) -> None:
        if not self.db_path.exists():
            self.build()

    # -- build ----------------------------------------------------------------
    def build(self) -> dict:
        """Incrementally (re)build.  Returns counts:
        ``{files, symbols, changed, unchanged, removed}``."""
        conn = self._connect()
        try:
            existing = {
                row["path"]: (row["sha"], row["mtime"], row["size"])
                for row in conn.execute(
                    "SELECT path, sha, mtime, size FROM files")
            }
            current: Set[str] = set()
            changed = 0
            unchanged = 0
            with conn:  # single transaction
                for rel, path in iter_workspace_files(self.ws):
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    if stat.st_size > MAX_FILE_BYTES:
                        continue
                    current.add(rel)
                    prior = existing.get(rel)
                    if prior is not None and prior[1] == stat.st_mtime \
                            and prior[2] == stat.st_size:
                        unchanged += 1
                        continue
                    try:
                        data = path.read_bytes()
                    except OSError:
                        current.discard(rel)
                        continue
                    sha = hashlib.sha256(data).hexdigest()
                    if prior is not None and prior[0] == sha:
                        conn.execute(
                            "UPDATE files SET mtime = ?, size = ? "
                            "WHERE path = ?",
                            (stat.st_mtime, stat.st_size, rel))
                        unchanged += 1
                        continue
                    changed += 1
                    conn.execute(
                        "INSERT OR REPLACE INTO files "
                        "(path, sha, mtime, size, language) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (rel, sha, stat.st_mtime, stat.st_size,
                         _language_for(rel)))
                    conn.execute("DELETE FROM symbols WHERE path = ?",
                                 (rel,))
                    conn.execute("DELETE FROM imports WHERE path = ?",
                                 (rel,))
                    if _is_binary(data):
                        continue
                    text = data.decode("utf-8", errors="replace")
                    for symbol in symbols_for_text(rel, text):
                        conn.execute(
                            "INSERT INTO symbols (name, kind, path, line) "
                            "VALUES (?, ?, ?, ?)",
                            (symbol["name"], symbol["kind"], rel,
                             int(symbol["line"])))
                    modules: List[str] = []
                    if rel.endswith(".py"):
                        modules = python_imports(rel, text)
                    elif Path(rel).suffix.lower() in (
                            ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
                            ".mts", ".cts"):
                        modules = js_imports(text)
                    for module in sorted(set(modules)):
                        conn.execute(
                            "INSERT OR IGNORE INTO imports (module, path) "
                            "VALUES (?, ?)", (module, rel))
                removed = 0
                for stale in sorted(set(existing) - current):
                    conn.execute("DELETE FROM files WHERE path = ?",
                                 (stale,))
                    conn.execute("DELETE FROM symbols WHERE path = ?",
                                 (stale,))
                    conn.execute("DELETE FROM imports WHERE path = ?",
                                 (stale,))
                    removed += 1
            files_count = conn.execute(
                "SELECT COUNT(*) FROM files").fetchone()[0]
            symbols_count = conn.execute(
                "SELECT COUNT(*) FROM symbols").fetchone()[0]
            return {
                "files": files_count,
                "symbols": symbols_count,
                "changed": changed,
                "unchanged": unchanged,
                "removed": removed,
            }
        finally:
            conn.close()

    # -- queries ---------------------------------------------------------------
    def find_symbol(self, name: str, exact: bool = False,
                    limit: int = 200) -> List[dict]:
        """Symbols named (exact) or containing (substring,
        case-insensitive) *name*."""
        if not name:
            raise CodingError("symbol name must be non-empty")
        self._ensure_built()
        conn = self._connect()
        try:
            if exact:
                rows = conn.execute(
                    "SELECT name, kind, path, line FROM symbols "
                    "WHERE name = ? ORDER BY path, line LIMIT ?",
                    (name, limit)).fetchall()
            else:
                escaped = (name.replace("\\", "\\\\")
                           .replace("%", "\\%").replace("_", "\\_"))
                rows = conn.execute(
                    "SELECT name, kind, path, line FROM symbols "
                    "WHERE name LIKE ? ESCAPE '\\' "
                    "ORDER BY path, line LIMIT ?",
                    (f"%{escaped}%", limit)).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def _indexed_files(self) -> List[str]:
        self._ensure_built()
        conn = self._connect()
        try:
            return [row[0] for row in conn.execute(
                "SELECT path FROM files ORDER BY path")]
        finally:
            conn.close()

    def references(self, name: str, max_results: int = 200) -> List[dict]:
        """Word-boundary occurrences of *name* in indexed text files,
        as ``{path, line, text}`` (redacted, line-capped).  File
        contents are read bounded, never stored in the index."""
        if not name or not re.fullmatch(r"[A-Za-z_$][\w$]*", name):
            raise CodingError(f"invalid symbol name: {name!r}")
        pattern = re.compile(r"\b" + re.escape(name) + r"\b")
        results: List[dict] = []
        for rel in self._indexed_files():
            try:
                path = self.ws.resolve(rel)
            except CodingError:
                continue
            text = _read_text_bounded(path)
            if text is None:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    results.append({
                        "path": rel, "line": lineno,
                        "text": redact_secrets(line.rstrip("\r\n"))[:500],
                    })
                    if len(results) >= max_results:
                        return results
        return results

    def related_files(self, path: Any) -> List[str]:
        """Same-directory files plus importers/importees of *path*,
        sorted, excluding *path* itself."""
        rel = self.ws.rel(self.ws.resolve(path))
        self._ensure_built()
        conn = self._connect()
        try:
            indexed = [row[0] for row in conn.execute(
                "SELECT path FROM files ORDER BY path")]
            import_rows = conn.execute(
                "SELECT module, path FROM imports").fetchall()
        finally:
            conn.close()
        related: Set[str] = set()
        directory = rel.rsplit("/", 1)[0] if "/" in rel else ""
        for other in indexed:
            if other == rel:
                continue
            other_dir = other.rsplit("/", 1)[0] if "/" in other else ""
            if other_dir == directory:
                related.add(other)

        module_by_path = {p: _module_for_path(p) for p in indexed}
        path_by_module = {m: p for p, m in module_by_path.items() if m}
        own_module = _module_for_path(rel)

        def module_matches(imported: str, provided: str) -> bool:
            return imported == provided \
                or imported.startswith(provided + ".") \
                or provided.startswith(imported + ".")

        for row in import_rows:
            module, importer = row["module"], row["path"]
            # Importers of this file.
            if own_module and importer != rel and \
                    module_matches(module, own_module):
                related.add(importer)
            # Importees of this file.
            if importer == rel:
                for provided, provider_path in path_by_module.items():
                    if provider_path != rel and \
                            module_matches(module, provided):
                        related.add(provider_path)
        related.discard(rel)
        return sorted(related)

    # -- context pack ------------------------------------------------------------
    def context_pack(self, query: str, max_chars: int = 12000) -> dict:
        """Ranked, budgeted snippets for *query*.

        Ranking: symbol match > filename match > text match.  Each
        snippet is redacted and untrusted-delimited, carries a
        ``path:line`` citation, and the summed snippet text never
        exceeds *max_chars*.
        """
        if not isinstance(query, str) or not query.strip():
            raise CodingError("query must be a non-empty string")
        if max_chars < 1:
            raise CodingError("max_chars must be >= 1")
        self._ensure_built()
        query = query.strip()
        tokens = [t for t in re.split(r"[^A-Za-z0-9_$]+", query) if t]
        if not tokens:
            tokens = [query]

        # path -> [score, focus_line or None]
        candidates: Dict[str, List[Any]] = {}

        def bump(path: str, score: int,
                 focus: Optional[int] = None) -> None:
            entry = candidates.setdefault(path, [0, None])
            entry[0] = max(entry[0], score)
            if focus is not None and entry[1] is None:
                entry[1] = focus

        for token in tokens:
            for symbol in self.find_symbol(token):
                exact = symbol["name"] == token
                bump(symbol["path"], 100 if exact else 80, symbol["line"])
        indexed = self._indexed_files()
        lowered_query = query.lower()
        for rel in indexed:
            basename = rel.rsplit("/", 1)[-1].lower()
            if lowered_query in basename or any(
                    t.lower() in basename for t in tokens):
                bump(rel, 60)
            elif lowered_query in rel.lower():
                bump(rel, 40)
        # Text matches (bounded reads of indexed files).
        token_patterns = [
            re.compile(re.escape(t), re.IGNORECASE) for t in tokens]
        for rel in indexed:
            if candidates.get(rel, [0])[0] >= 80:
                continue  # already top-ranked; focus line known
            try:
                path = self.ws.resolve(rel)
            except CodingError:
                continue
            text = _read_text_bounded(path)
            if text is None:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if any(p.search(line) for p in token_patterns):
                    bump(rel, 20, lineno)
                    break

        ranked = sorted(candidates.items(),
                        key=lambda item: (-item[1][0], item[0]))
        snippets: List[dict] = []
        chars = 0
        truncated = False
        for rel, (score, focus) in ranked:
            remaining = max_chars - chars
            if remaining < 200:
                truncated = True
                break
            snippet = self._make_snippet(rel, focus, score, remaining)
            if snippet is None:
                continue
            if snippet.pop("_cut", False):
                truncated = True
            snippets.append(snippet)
            chars += len(snippet["text"])
        else:
            truncated = truncated or len(snippets) < len(ranked)
        if len(snippets) < len(ranked):
            truncated = True
        return {
            "snippets": snippets,
            "chars": chars,
            "truncated": truncated,
            "untrusted": True,
        }

    def _make_snippet(self, rel: str, focus: Optional[int], score: int,
                      budget: int) -> Optional[dict]:
        try:
            path = self.ws.resolve(rel)
        except CodingError:
            return None
        text = _read_text_bounded(path)
        if text is None:
            return None
        lines = text.splitlines()
        if not lines:
            return None
        focus_line = focus if focus and 1 <= focus <= len(lines) else 1
        start = max(1, focus_line - 5)
        end = min(len(lines), focus_line + 15)
        # Prefer the whole symbol body when the focus is a definition.
        try:
            for symbol in _outline(self.ws, rel).get("symbols", []):
                if symbol["line"] == focus_line and \
                        symbol.get("end_line", focus_line) > focus_line:
                    start = max(1, focus_line - 2)
                    end = min(len(lines),
                              max(end, min(symbol["end_line"],
                                           focus_line + 60)))
                    break
        except CodingError:
            pass
        body = "\n".join(lines[start - 1:end])
        delimited = delimit_untrusted(rel, redact_secrets(body))
        cut = False
        if len(delimited) > budget:
            # Shrink from the end, keeping the delimiter intact.
            overhead = len(delimit_untrusted(rel, ""))
            room = budget - overhead
            if room < 50:
                return None
            body = redact_secrets(body)[:room]
            # Keep end_line honest about what survived.
            kept = body.count("\n") + 1
            end = min(end, start + kept - 1)
            delimited = delimit_untrusted(rel, body)
            cut = True
        return {
            "path": rel,
            "start_line": start,
            "end_line": end,
            "text": delimited,
            "citation": f"{rel}:{focus_line}",
            "score": score,
            "untrusted": True,
            "_cut": cut,
        }


__all__ = ["CodeIndex"]
