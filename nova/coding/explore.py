"""Repository exploration for the coding engine (v1.2 Phase 2).

Everything here treats repository content as *untrusted*: file contents
are secret-redacted and returned both raw-redacted and wrapped in an
``<untrusted_repo_content>`` delimiter (with any closing delimiter inside
the content escaped) so a model consuming them can tell data from
instructions.  Traversal is ``.gitignore``-aware, never follows symlinks
out of the jail, and every operation is bounded (entry counts, byte
caps, result caps, line-length caps).
"""
from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, Tuple

from nova.compute.evidence import redact_secrets

from .workspace import CodingError, CodingWorkspace, scrubbed_env

ALWAYS_SKIP = frozenset({
    ".git", ".nova-coding", "__pycache__", "node_modules", ".venv",
    ".hg", ".svn", ".tox", ".mypy_cache", ".pytest_cache",
})
MAX_FILE_BYTES = 1024 * 1024          # search/index per-file cap
MAX_LINE_CHARS = 500
_RG_COLLECT_CAP = 20000               # matched lines buffered from rg


# ---------------------------------------------------------------------------
# .gitignore handling (root .gitignore, fnmatch-style patterns)
# ---------------------------------------------------------------------------

class _Pattern:
    __slots__ = ("negated", "dir_only", "anchored", "regex", "raw")

    def __init__(self, raw: str) -> None:
        self.raw = raw
        text = raw.strip()
        self.negated = text.startswith("!")
        if self.negated:
            text = text[1:]
        self.dir_only = text.endswith("/")
        if self.dir_only:
            text = text[:-1]
        self.anchored = "/" in text.strip("/")
        text = text.strip("/")
        self.regex = re.compile("^" + _glob_to_regex(text) + "$")


def _glob_to_regex(pattern: str) -> str:
    """Translate a gitignore-style glob to regex.  ``*``/``?`` do not
    cross ``/``; ``**`` does."""
    out: List[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        char = pattern[i]
        if char == "*":
            if pattern[i:i + 2] == "**":
                # **/ , /**/ , /** and bare **
                if pattern[i:i + 3] == "**/":
                    out.append("(?:.*/)?")
                    i += 3
                elif i > 0 and pattern[i - 1] == "/" and i + 2 == n:
                    out.append(".*")
                    i += 2
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[":
            j = i + 1
            if j < n and pattern[j] in "!^":
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape("["))
                i += 1
            else:
                stuff = pattern[i + 1:j]
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                out.append("[" + stuff.replace("\\", "\\\\") + "]")
                i = j + 1
        else:
            out.append(re.escape(char))
            i += 1
    return "".join(out)


def load_ignore_patterns(ws: CodingWorkspace) -> List[_Pattern]:
    patterns: List[_Pattern] = []
    gitignore = ws.root / ".gitignore"
    try:
        lines = gitignore.read_text(
            encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return patterns
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        patterns.append(_Pattern(line))
    return patterns


def is_ignored(rel_posix: str, is_dir: bool,
               patterns: Sequence[_Pattern]) -> bool:
    """Last matching pattern wins; a pattern matching a parent directory
    ignores everything under it."""
    parts = rel_posix.split("/")
    if any(part in ALWAYS_SKIP for part in parts):
        return True
    ignored = False
    for pattern in patterns:
        if _pattern_matches(pattern, rel_posix, is_dir):
            ignored = not pattern.negated
    return ignored


def _pattern_matches(pattern: _Pattern, rel_posix: str, is_dir: bool) -> bool:
    parts = rel_posix.split("/")
    # Candidates: the path itself plus every parent directory prefix.
    candidates: List[Tuple[str, bool]] = []
    for i in range(1, len(parts)):
        candidates.append(("/".join(parts[:i]), True))
    candidates.append((rel_posix, is_dir))
    for candidate, candidate_is_dir in candidates:
        if pattern.dir_only and not candidate_is_dir:
            continue
        if pattern.anchored:
            if pattern.regex.match(candidate):
                return True
        else:
            # Unanchored: match against any suffix of the path, which
            # covers both basename matching and directory prefixes.
            cand_parts = candidate.split("/")
            for start in range(len(cand_parts)):
                if pattern.regex.match("/".join(cand_parts[start:])):
                    return True
    return False


def _glob_match(glob: str, rel_posix: str) -> bool:
    """User-supplied glob (search filter): match path or basename."""
    if fnmatch.fnmatch(rel_posix, glob) or \
            fnmatch.fnmatch(rel_posix.rsplit("/", 1)[-1], glob):
        return True
    regex = re.compile("^" + _glob_to_regex(glob.strip("/")) + "$")
    if regex.match(rel_posix):
        return True
    parts = rel_posix.split("/")
    return any(regex.match("/".join(parts[i:]))
               for i in range(1, len(parts)))


# ---------------------------------------------------------------------------
# Traversal
# ---------------------------------------------------------------------------

def _walk(ws: CodingWorkspace, patterns: Sequence[_Pattern],
          max_depth: Optional[int] = None
          ) -> Iterator[Tuple[str, Path, str]]:
    """Yield ``(rel_posix, path, type)`` depth-first, names sorted.

    Ignored entries are not yielded; ignored directories are pruned
    unless a negation pattern might re-include something beneath them.
    Symlinked directories are yielded (as ``symlink``) but never
    descended into.
    """
    has_negation = any(p.negated for p in patterns)

    def recurse(directory: Path, prefix: str, depth: int
                ) -> Iterator[Tuple[str, Path, str]]:
        try:
            children = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if child.name in ALWAYS_SKIP:
                continue
            rel = f"{prefix}/{child.name}" if prefix else child.name
            if child.is_symlink():
                kind = "symlink"
                is_dir = False
            elif child.is_dir():
                kind = "dir"
                is_dir = True
            else:
                kind = "file"
                is_dir = False
            ignored = is_ignored(rel, is_dir, patterns)
            if not ignored:
                yield rel, child, kind
            if kind == "dir" and (max_depth is None or depth < max_depth):
                if ignored and not has_negation:
                    continue
                yield from recurse(child, rel, depth + 1)

    yield from recurse(ws.root, "", 1)


def iter_workspace_files(ws: CodingWorkspace) -> Iterator[Tuple[str, Path]]:
    """All non-ignored regular files (no symlinks), sorted by path."""
    patterns = load_ignore_patterns(ws)
    found = [(rel, path) for rel, path, kind in _walk(ws, patterns)
             if kind == "file"]
    found.sort(key=lambda item: item[0])
    yield from found


def tree(ws: CodingWorkspace, max_entries: int = 500,
         max_depth: int = 6) -> dict:
    """Bounded, .gitignore-aware listing of the workspace."""
    if max_entries < 0 or max_depth < 1:
        raise CodingError("max_entries must be >= 0 and max_depth >= 1")
    patterns = load_ignore_patterns(ws)
    entries: List[dict] = []
    truncated = False
    for rel, path, kind in _walk(ws, patterns, max_depth=max_depth):
        if len(entries) >= max_entries:
            truncated = True
            break
        size = 0
        if kind == "file":
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
        elif kind == "symlink":
            try:
                size = path.lstat().st_size
            except OSError:
                size = 0
        entries.append({"path": rel, "type": kind, "size": size})
        if kind == "dir" and rel.count("/") + 1 >= max_depth:
            # Depth cap may hide children.
            try:
                if any(True for _ in path.iterdir()):
                    truncated = True
            except OSError:
                pass
    entries.sort(key=lambda e: e["path"])
    return {"entries": entries, "truncated": truncated}


# ---------------------------------------------------------------------------
# Untrusted-content delimiting
# ---------------------------------------------------------------------------

def delimit_untrusted(path: str, content: str) -> str:
    safe_path = (str(path).replace("&", "&amp;").replace('"', "&quot;")
                 .replace("<", "&lt;").replace(">", "&gt;"))
    safe_content = content.replace(
        "</untrusted_repo_content", "<\\/untrusted_repo_content")
    return (f'<untrusted_repo_content path="{safe_path}">\n'
            f"{safe_content}\n</untrusted_repo_content>")


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

def read_file(ws: CodingWorkspace, path: Any, start_line: int = 1,
              end_line: Optional[int] = None,
              max_bytes: int = 200000) -> dict:
    """Read a line range, redacted and delimited as untrusted.

    ``content`` is the redacted text; ``delimited_content`` wraps it in
    ``<untrusted_repo_content>`` markers.  ``truncated`` means the byte
    budget cut the requested range short.
    """
    if start_line < 1:
        raise CodingError("start_line must be >= 1")
    if end_line is not None and end_line < start_line:
        raise CodingError("end_line must be >= start_line")
    if max_bytes < 1:
        raise CodingError("max_bytes must be >= 1")
    resolved = ws.resolve(path, must_exist=True)
    if not resolved.is_file():
        raise CodingError(f"not a file: {path!r}")
    rel = ws.rel(resolved)

    with open(resolved, "rb") as handle:
        head = handle.read(8192)
    if _is_binary(head):
        return {
            "path": rel, "content": "", "delimited_content":
                delimit_untrusted(rel, "[binary file omitted]"),
            "start_line": start_line, "end_line": start_line - 1,
            "total_lines": 0, "truncated": False, "binary": True,
            "untrusted": True,
        }

    selected: List[str] = []
    used = 0
    truncated = False
    total_lines = 0
    last_returned = start_line - 1
    ends_with_newline = False
    with open(resolved, "rb") as handle:
        for raw in handle:
            total_lines += 1
            ends_with_newline = raw.endswith(b"\n")
            if total_lines < start_line:
                continue
            if end_line is not None and total_lines > end_line:
                continue
            if truncated:
                continue
            line = raw.decode("utf-8", errors="replace")
            line = line.rstrip("\r\n")
            cost = len(line.encode("utf-8", errors="replace")) + 1
            if used + cost > max_bytes:
                room = max_bytes - used
                if room > 1:
                    selected.append(line[:room - 1])
                    last_returned = total_lines
                truncated = True
                continue
            selected.append(line)
            used += cost
            last_returned = total_lines

    content = "\n".join(selected)
    if selected and not truncated and \
            (last_returned < total_lines or ends_with_newline):
        content += "\n"
    content = redact_secrets(content)
    actual_end = last_returned
    if not selected:
        actual_end = min(end_line if end_line is not None else total_lines,
                         total_lines)
        if start_line > total_lines:
            actual_end = total_lines
    return {
        "path": rel,
        "content": content,
        "delimited_content": delimit_untrusted(rel, content),
        "start_line": start_line,
        "end_line": actual_end,
        "total_lines": total_lines,
        "truncated": truncated,
        "binary": False,
        "untrusted": True,
    }


def _read_text_bounded(path: Path, cap: int = MAX_FILE_BYTES) -> Optional[str]:
    """Text of a file up to *cap* bytes, or None if binary/oversized."""
    try:
        if path.stat().st_size > cap:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if _is_binary(data):
        return None
    return data.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# search_text
# ---------------------------------------------------------------------------

_NESTED_QUANTIFIER_RE = re.compile(
    r"\((?:\?[:=!<][^)]*)?[^)]*(?:[+*]|\{\d+(?:,\d*)?\})[^)]*\)"
    r"\s*(?:[+*]|\{\d)")


def _validate_regex(query: str) -> "re.Pattern":
    if len(query) > 200:
        raise CodingError("regex pattern too long (max 200 chars)")
    if _NESTED_QUANTIFIER_RE.search(query):
        raise CodingError(
            "regex rejected: nested quantifier risks "
            "catastrophic backtracking")
    try:
        return re.compile(query)
    except re.error as exc:
        raise CodingError(f"invalid regex: {exc}") from exc


def _clean_match_line(text: str) -> str:
    return redact_secrets(text.rstrip("\r\n"))[:MAX_LINE_CHARS]


def _search_python(ws: CodingWorkspace, query: str, regex: bool,
                   max_results: int, glob: Optional[str]
                   ) -> Tuple[List[dict], bool]:
    pattern = _validate_regex(query) if regex else None
    matches: List[dict] = []
    truncated = False
    for rel, path in iter_workspace_files(ws):
        if glob and not _glob_match(glob, rel):
            continue
        text = _read_text_bounded(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            hit = bool(pattern.search(line)) if pattern else query in line
            if not hit:
                continue
            if len(matches) >= max_results:
                truncated = True
                return matches, truncated
            matches.append({"path": rel, "line": lineno,
                            "text": _clean_match_line(line)})
    matches.sort(key=lambda m: (m["path"], m["line"]))
    return matches, truncated


def _search_rg(ws: CodingWorkspace, query: str, regex: bool,
               max_results: int, glob: Optional[str], rg: str
               ) -> Optional[Tuple[List[dict], bool]]:
    """ripgrep engine; returns None to signal 'fall back to Python'
    (e.g. a Python-valid regex ripgrep cannot compile)."""
    patterns = load_ignore_patterns(ws)
    argv = [
        rg, "--json", "--hidden", "--no-require-git",
        "--no-ignore-parent", "--no-ignore-global", "--no-ignore-exclude",
        "--max-filesize", str(MAX_FILE_BYTES),
        "--max-columns", "2000", "--max-columns-preview",
    ]
    for name in sorted(ALWAYS_SKIP):
        argv += ["-g", f"!{name}/**", "-g", f"!**/{name}/**"]
    if glob:
        argv += ["-g", glob]
    if not regex:
        argv.append("-F")
    argv += ["-e", query, "--", "."]
    try:
        proc = subprocess.Popen(
            argv, cwd=str(ws.root), env=scrubbed_env(),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            errors="replace")
    except OSError:
        return None
    matches: List[dict] = []
    collected_truncated = False
    assert proc.stdout is not None
    try:
        for raw_line in proc.stdout:
            if len(matches) >= _RG_COLLECT_CAP:
                collected_truncated = True
                proc.kill()
                break
            try:
                event = json.loads(raw_line)
            except ValueError:
                continue
            if event.get("type") != "match":
                continue
            data = event.get("data") or {}
            path_text = ((data.get("path") or {}).get("text") or "")
            rel = path_text[2:] if path_text.startswith("./") else path_text
            rel = rel.replace(os.sep, "/")
            if not rel or is_ignored(rel, False, patterns):
                continue
            if glob and not _glob_match(glob, rel):
                continue
            lines_text = ((data.get("lines") or {}).get("text") or "")
            matches.append({
                "path": rel,
                "line": int(data.get("line_number") or 0),
                "text": _clean_match_line(lines_text),
            })
    finally:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise CodingError("search timed out")
    if proc.returncode not in (0, 1) and not collected_truncated:
        return None  # rg rejected the pattern etc.; Python decides.
    matches.sort(key=lambda m: (m["path"], m["line"]))
    truncated = collected_truncated or len(matches) > max_results
    return matches[:max_results], truncated


def search_text(ws: CodingWorkspace, query: str, regex: bool = False,
                max_results: int = 100,
                glob: Optional[str] = None) -> dict:
    """Literal or regex search over non-ignored text files.

    Uses ripgrep when available, else a Python scan with identical
    filtering.  Regexes are length-capped and screened for nested
    quantifiers (ReDoS heuristic) before either engine sees them.
    """
    if not isinstance(query, str) or not query:
        raise CodingError("query must be a non-empty string")
    if max_results < 1:
        raise CodingError("max_results must be >= 1")
    if regex:
        _validate_regex(query)  # reject before any engine runs
    rg = shutil.which("rg")
    if rg:
        result = _search_rg(ws, query, regex, max_results, glob, rg)
        if result is not None:
            matches, truncated = result
            return {"matches": matches, "truncated": truncated,
                    "engine": "rg"}
    matches, truncated = _search_python(ws, query, regex, max_results, glob)
    return {"matches": matches, "truncated": truncated, "engine": "python"}


# ---------------------------------------------------------------------------
# outline
# ---------------------------------------------------------------------------

_PY_EXTS = {".py", ".pyi"}
_JS_EXTS = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts"}

_JS_PATTERNS = [
    # (regex, kind, name_group)
    (re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
                r"function\s*\*?\s*([A-Za-z_$][\w$]*)"), "function"),
    (re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?"
                r"class\s+([A-Za-z_$][\w$]*)"), "class"),
    (re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+"
                r"([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?"
                r"(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"), "function"),
    (re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+"
                r"([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?function\b"),
     "function"),
    (re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)"),
     "interface"),
    (re.compile(r"^\s*(?:export\s+)?(?:declare\s+)?enum\s+"
                r"([A-Za-z_$][\w$]*)"), "enum"),
    (re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*="),
     "type"),
    (re.compile(r"^\s*import\s+(?:[^'\"]*?\sfrom\s+)?['\"]([^'\"]+)['\"]"),
     "import"),
]
_JS_METHOD_RE = re.compile(
    r"^\s+(?:(?:public|private|protected|static|async|get|set|readonly)\s+)*"
    r"([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::[^{]+)?\{")
_JS_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "catch", "return", "function",
    "constructor",  # kept out: not a named symbol callers search for
})


def _brace_end(lines: List[str], start_idx: int) -> int:
    """1-based end line of the brace block starting at/after start_idx."""
    depth = 0
    seen_open = False
    for idx in range(start_idx, min(len(lines), start_idx + 500)):
        for char in lines[idx]:
            if char == "{":
                depth += 1
                seen_open = True
            elif char == "}":
                depth -= 1
                if seen_open and depth <= 0:
                    return idx + 1
        if not seen_open and idx > start_idx + 2:
            break
    return start_idx + 1


def _outline_python(text: str) -> List[dict]:
    tree_ast = ast.parse(text)
    symbols: List[dict] = []

    def visit(node: ast.AST, parent: Optional[str],
              parent_kind: Optional[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if parent_kind == "class" else "function"
                symbols.append({
                    "name": child.name, "kind": kind,
                    "line": child.lineno,
                    "end_line": child.end_lineno or child.lineno,
                    "parent": parent,
                })
                visit(child, child.name, kind)
            elif isinstance(child, ast.ClassDef):
                symbols.append({
                    "name": child.name, "kind": "class",
                    "line": child.lineno,
                    "end_line": child.end_lineno or child.lineno,
                    "parent": parent,
                })
                visit(child, child.name, "class")
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    symbols.append({
                        "name": alias.name, "kind": "import",
                        "line": child.lineno,
                        "end_line": child.end_lineno or child.lineno,
                        "parent": parent,
                    })
            elif isinstance(child, ast.ImportFrom):
                module = ("." * child.level) + (child.module or "")
                symbols.append({
                    "name": module, "kind": "import",
                    "line": child.lineno,
                    "end_line": child.end_lineno or child.lineno,
                    "parent": parent,
                })
            else:
                visit(child, parent, parent_kind)

    visit(tree_ast, None, None)
    symbols.sort(key=lambda s: (s["line"], s["name"]))
    return symbols


def _outline_js(text: str) -> List[dict]:
    lines = text.splitlines()
    symbols: List[dict] = []
    # Stack of (class_name, brace_depth_at_class_body).
    class_stack: List[Tuple[str, int]] = []
    depth = 0
    for idx, line in enumerate(lines):
        lineno = idx + 1
        while class_stack and depth < class_stack[-1][1]:
            class_stack.pop()
        matched = False
        for pattern, kind in _JS_PATTERNS:
            match = pattern.match(line)
            if match:
                name = match.group(1)
                parent = class_stack[-1][0] if class_stack else None
                symbols.append({
                    "name": name, "kind": kind, "line": lineno,
                    "end_line": _brace_end(lines, idx)
                    if ("{" in line or kind in ("class", "interface",
                                                 "enum")
                        or (kind == "function"
                            and re.search(r"\bfunction\b", line)))
                    else lineno,
                    "parent": parent,
                })
                if kind == "class":
                    class_stack.append((name, depth + 1))
                matched = True
                break
        if not matched and class_stack:
            method = _JS_METHOD_RE.match(line)
            if method and method.group(1) not in _JS_KEYWORDS:
                symbols.append({
                    "name": method.group(1), "kind": "method",
                    "line": lineno, "end_line": _brace_end(lines, idx),
                    "parent": class_stack[-1][0],
                })
        depth += line.count("{") - line.count("}")
        if depth < 0:
            depth = 0
    symbols.sort(key=lambda s: (s["line"], s["name"]))
    return symbols


def outline(ws: CodingWorkspace, path: Any) -> dict:
    """Symbols in one file: Python via AST, JS/TS via regex.

    Unparseable files yield ``symbols: []`` plus an ``error`` note rather
    than raising -- exploration should survive broken code.
    """
    resolved = ws.resolve(path, must_exist=True)
    if not resolved.is_file():
        raise CodingError(f"not a file: {path!r}")
    rel = ws.rel(resolved)
    ext = resolved.suffix.lower()
    if ext not in _PY_EXTS and ext not in _JS_EXTS:
        return {"path": rel, "symbols": []}
    text = _read_text_bounded(resolved)
    if text is None:
        return {"path": rel, "symbols": [],
                "error": "binary or oversized file"}
    try:
        symbols = _outline_python(text) if ext in _PY_EXTS \
            else _outline_js(text)
    except SyntaxError as exc:
        return {"path": rel, "symbols": [], "error": f"syntax error: {exc}"}
    return {"path": rel, "symbols": symbols}


def symbols_for_text(rel: str, text: str) -> List[dict]:
    """Outline symbols from already-read text (used by the index)."""
    ext = Path(rel).suffix.lower()
    try:
        if ext in _PY_EXTS:
            return _outline_python(text)
        if ext in _JS_EXTS:
            return _outline_js(text)
    except SyntaxError:
        return []
    return []


# ---------------------------------------------------------------------------
# dependencies
# ---------------------------------------------------------------------------

def python_imports(rel: str, text: str) -> List[str]:
    """Dotted modules imported by one Python file (relative imports
    resolved against the file's package)."""
    try:
        tree_ast = ast.parse(text)
    except SyntaxError:
        return []
    package_parts = rel.split("/")[:-1]
    modules: List[str] = []
    for node in ast.walk(tree_ast):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[:len(package_parts) - (node.level - 1)] \
                    if node.level - 1 <= len(package_parts) else []
                parts = list(base)
                if node.module:
                    parts.extend(node.module.split("."))
                if parts:
                    modules.append(".".join(parts))
                # `from . import submodule` -- names may be submodules.
                if not node.module:
                    for alias in node.names:
                        modules.append(".".join(parts + [alias.name])
                                       if parts else alias.name)
            elif node.module:
                modules.append(node.module)
    return modules


_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+(?:[^'"]*?\sfrom\s+)?|require\s*\(\s*|import\s*\(\s*)"""
    r"""['"]([^'"]+)['"]""")


def js_imports(text: str) -> List[str]:
    return _JS_IMPORT_RE.findall(text)


def _parse_requirements(text: str) -> List[dict]:
    entries = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*(.*)$",
                         line)
        if match:
            entries.append({"name": match.group(1),
                            "specifier": match.group(2).strip(),
                            "raw": line})
    return entries


def _parse_pyproject(text: str) -> dict:
    result: dict = {"name": None, "dependencies": [],
                    "optional_dependencies": {}}
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]
    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            data = {}
        project = data.get("project") or {}
        result["name"] = project.get("name")
        result["dependencies"] = [str(d) for d in
                                  project.get("dependencies") or []]
        optional = project.get("optional-dependencies") or {}
        result["optional_dependencies"] = {
            str(k): [str(d) for d in v] for k, v in optional.items()
            if isinstance(v, list)}
        return result
    # Regex fallback (3.10): [project] name + dependencies arrays.
    name_match = re.search(
        r"\[project\][^\[]*?^\s*name\s*=\s*[\"']([^\"']+)[\"']",
        text, re.MULTILINE | re.DOTALL)
    if name_match:
        result["name"] = name_match.group(1)
    dep_match = re.search(r"^\s*dependencies\s*=\s*\[(.*?)\]",
                          text, re.MULTILINE | re.DOTALL)
    if dep_match:
        result["dependencies"] = re.findall(
            r"[\"']([^\"']+)[\"']", dep_match.group(1))
    return result


def dependencies(ws: CodingWorkspace) -> dict:
    """Manifests + Python import graph.

    ``imports`` maps module -> files importing it; ``internal_edges``
    holds ``[file, module]`` pairs where the module resolves inside this
    workspace.
    """
    manifests: dict = {}
    req = ws.root / "requirements.txt"
    if req.is_file():
        text = _read_text_bounded(req)
        if text is not None:
            manifests["requirements.txt"] = _parse_requirements(text)
    pyproject = ws.root / "pyproject.toml"
    if pyproject.is_file():
        text = _read_text_bounded(pyproject)
        if text is not None:
            manifests["pyproject.toml"] = _parse_pyproject(text)
    package_json = ws.root / "package.json"
    if package_json.is_file():
        text = _read_text_bounded(package_json)
        if text is not None:
            try:
                data = json.loads(text)
            except ValueError:
                data = {}
            manifests["package.json"] = {
                "name": data.get("name"),
                "dependencies": data.get("dependencies") or {},
                "devDependencies": data.get("devDependencies") or {},
            }

    files = list(iter_workspace_files(ws))
    # Internal module roots: top-level packages and modules.
    internal_roots = set()
    for rel, _path in files:
        parts = rel.split("/")
        if len(parts) == 1 and rel.endswith(".py"):
            internal_roots.add(rel[:-3])
        elif len(parts) > 1 and parts[-1] == "__init__.py":
            internal_roots.add(parts[0])

    imports: dict = {}
    internal_edges: List[List[str]] = []
    for rel, path in files:
        if not rel.endswith(".py"):
            continue
        text = _read_text_bounded(path)
        if text is None:
            continue
        for module in sorted(set(python_imports(rel, text))):
            imports.setdefault(module, [])
            if rel not in imports[module]:
                imports[module].append(rel)
            if module.split(".")[0] in internal_roots:
                internal_edges.append([rel, module])
    for module in imports:
        imports[module].sort()
    internal_edges.sort()
    return {"manifests": manifests, "imports": imports,
            "internal_edges": internal_edges}


__all__ = [
    "tree", "read_file", "search_text", "outline", "dependencies",
    "iter_workspace_files", "load_ignore_patterns", "is_ignored",
    "delimit_untrusted", "symbols_for_text", "python_imports",
    "js_imports", "ALWAYS_SKIP", "MAX_FILE_BYTES",
]
