"""File management, import/export, and artifact delivery.

Projects live under ``<data_dir>/files/projects/<id>/`` and are jailed with
the same :class:`~nova.coding.workspace.CodingWorkspace` resolver the coding
tools use, so traversal, absolute paths, and symlink escapes are rejected
identically everywhere.  Exports land in ``<data_dir>/files/exports/`` and are
written atomically (temp file + rename) so a partial ZIP is never delivered.

Every operation is appended to ``audit.jsonl``.  Nothing here executes
imported code, and secrets/caches/virtualenvs are excluded from exports and
search by default.
"""

from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import os
import re
import shutil
import stat
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from nova.coding.workspace import CodingError, CodingWorkspace

MAX_FILE_BYTES = 10 * 1024 * 1024          # single write/read
MAX_UPLOAD_BYTES = 25 * 1024 * 1024        # single upload / ZIP import
MAX_PROJECT_BYTES = 200 * 1024 * 1024      # per-project storage cap
MAX_ZIP_ENTRIES = 2000
MAX_ZIP_UNCOMPRESSED = 100 * 1024 * 1024
MAX_ZIP_RATIO = 100                        # uncompressed:compressed per entry
MAX_SEARCH_RESULTS = 200
MAX_TREE_ENTRIES = 2000

_EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules",
                 ".mypy_cache", ".pytest_cache", ".tox", ".idea", ".nova",
                 ".nova-state", "dist", "build", ".eggs"}
_EXCLUDE_FILES = {".env", "secrets.json", "credentials.json", ".DS_Store",
                  "id_rsa", "id_ed25519", ".netrc"}
_EXCLUDE_SUFFIXES = (".pem", ".key", ".pyc", ".pyo", ".so", ".o", ".class")
_SECRET_NAME_RE = re.compile(
    r"(^|[._-])(secret|credential|password|passwd|token|api[_-]?key)s?($|[._-])",
    re.IGNORECASE)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,79}$")


class FileError(RuntimeError):
    """Structured file-operation failure (safe to show the user)."""


def _now() -> float:
    return time.time()


def _is_excluded(rel: PurePosixPath) -> bool:
    """Secret/cache exclusion, case-insensitive: ``.ENV``, ``.Env.local``
    and ``.GIT/hooks`` are the same files as ``.env`` / ``.git`` on
    case-insensitive filesystems and must not slip past by casing."""
    parts = [p.lower() for p in rel.parts]
    if any(p in _EXCLUDE_DIRS for p in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    if name in _EXCLUDE_DIRS or name in _EXCLUDE_FILES:
        return True
    if name.startswith(".env.") or name.endswith(_EXCLUDE_SUFFIXES):
        return True
    if _SECRET_NAME_RE.search(name):
        return True
    if name.endswith(".tmp") or ".tmp-" in name:
        return True
    return False


def _validate_name(name: Any, what: str = "name") -> str:
    text = str(name or "").strip()
    if not _NAME_RE.match(text) or text in (".", ".."):
        raise FileError(
            f"invalid {what}: use 1-80 letters, digits, spaces, '.', '_' or '-'")
    return text


def _validate_rel_path(path: Any) -> str:
    text = str(path or "").strip().replace("\\", "/")
    if not text or text in (".", "/"):
        raise FileError("path must name a file or folder inside the project")
    if "\x00" in text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise FileError(f"unsafe path: {path!r}")
    parts = PurePosixPath(text).parts
    if any(p in ("..", "") for p in parts):
        raise FileError(f"unsafe path: {path!r}")
    if len(text) > 512:
        raise FileError("path too long")
    return PurePosixPath(text).as_posix()


def _read_zip_entry_bounded(archive: zipfile.ZipFile, info: zipfile.ZipInfo,
                           remaining: int) -> bytes:
    """Decompress one ZIP entry without trusting the header size alone.

    ``ZipFile.read`` can honour a lying ``file_size``, but a crafted
    archive may still expand past the declared size on some runtimes.
    Read in chunks, count actual bytes, and refuse anything past the
    remaining uncompressed budget or a suspicious compression ratio.
    """
    if remaining < 0 or (remaining == 0 and info.file_size > 0):
        raise FileError("archive uncompressed size exceeds limit "
                        f"({MAX_ZIP_UNCOMPRESSED} bytes)")
    chunks: list[bytes] = []
    got = 0
    with archive.open(info, "r") as fh:
        while True:
            chunk = fh.read(64 * 1024)
            if not chunk:
                break
            got += len(chunk)
            if got > remaining:
                raise FileError("archive uncompressed size exceeds limit "
                                f"({MAX_ZIP_UNCOMPRESSED} bytes)")
            chunks.append(chunk)
    payload = b"".join(chunks)
    if info.file_size and len(payload) != info.file_size:
        raise FileError("entry size mismatch")
    compressed = max(info.compress_size, 1)
    if (info.compress_size and len(payload) / compressed > MAX_ZIP_RATIO
            and len(payload) > 1024 * 1024):
        raise FileError(
            f"suspicious compression ratio (archive bomb?): {info.filename}")
    return payload


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex[:10]}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class FileManager:
    """Project workspaces + import/export + artifacts, jailed and audited."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.projects_dir = self.root / "projects"
        self.exports_dir = self.root / "exports"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.root / "registry.json"
        self._audit_path = self.root / "audit.jsonl"
        self._lock = threading.RLock()
        self._registry = self._load_registry()

    # -- registry / audit ----------------------------------------------------
    def _load_registry(self) -> dict:
        try:
            data = json.loads(self._registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("projects"), dict):
                data.setdefault("active", None)
                data.setdefault("artifacts", [])
                return data
        except (OSError, ValueError):
            pass
        return {"projects": {}, "active": None, "artifacts": []}

    def _save_registry(self) -> None:
        _atomic_write(self._registry_path,
                      json.dumps(self._registry, indent=2).encode("utf-8"))

    def _audit(self, op: str, detail: dict) -> None:
        entry = {"ts": _now(), "op": op, **detail}
        try:
            with open(self._audit_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError:
            pass  # audit must never break the operation it records

    def audit_log(self, limit: int = 100) -> list[dict]:
        try:
            lines = self._audit_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    # -- projects --------------------------------------------------------------
    def _project(self, project_id: str) -> dict:
        proj = self._registry["projects"].get(str(project_id))
        if proj is None:
            raise FileError(f"unknown project: {project_id!r}")
        return proj

    def _workspace(self, project_id: str) -> CodingWorkspace:
        proj = self._project(project_id)
        root = (self.projects_dir / proj["id"]).resolve()
        if self.projects_dir.resolve() not in root.parents:
            raise FileError("project directory escapes the files root")
        root.mkdir(parents=True, exist_ok=True)
        return CodingWorkspace(root, state_dir=self.root / "state" / proj["id"])

    def _resolve(self, project_id: str, path: str,
                 must_exist: bool = False) -> Path:
        rel = _validate_rel_path(path)
        try:
            return self._workspace(project_id).resolve(rel, must_exist=must_exist)
        except CodingError as exc:  # JailError is a CodingError
            raise FileError(str(exc)) from exc

    def _check_not_excluded(self, project_id: str, rel: str,
                            target: Path, op: str) -> None:
        """Refuse secret/excluded paths by requested name AND by canonical
        (symlink-resolved) path: a public-looking symlink to ``.env``, or
        a symlinked directory into ``.git``, is still ``.env`` / ``.git``."""
        if _is_excluded(PurePosixPath(rel)):
            raise FileError(f"refusing to {op} secret/excluded file: {rel}")
        root = self._workspace(project_id).root.resolve()
        canonical = target.resolve()
        if canonical == root:
            return
        if root not in canonical.parents:
            raise FileError(f"path escapes the project: {rel}")
        canon_rel = canonical.relative_to(root).as_posix()
        if _is_excluded(PurePosixPath(canon_rel)):
            raise FileError(
                f"refusing to {op} secret/excluded file: {rel} "
                f"(resolves to {canon_rel})")

    def _resolve_checked(self, project_id: str, rel: str, op: str,
                         must_exist: bool = False) -> Path:
        if _is_excluded(PurePosixPath(rel)):
            raise FileError(f"refusing to {op} secret/excluded file: {rel}")
        target = self._resolve(project_id, rel, must_exist=must_exist)
        self._check_not_excluded(project_id, rel, target, op)
        return target

    def _recheck(self, project_id: str, rel: str, op: str,
                 must_exist: bool = False) -> Path:
        """Canonical recheck immediately before the effect, so a symlink
        swapped in after the first check cannot redirect the operation
        onto a secret/excluded target."""
        return self._resolve_checked(project_id, rel, op,
                                     must_exist=must_exist)

    def _project_size(self, project_id: str) -> int:
        root = self.projects_dir / project_id
        total = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not os.path.islink(
                os.path.join(dirpath, d))]
            for name in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, name))
                except OSError:
                    pass
        return total

    def _check_quota(self, project_id: str, adding: int) -> None:
        if self._project_size(project_id) + adding > MAX_PROJECT_BYTES:
            raise FileError(
                f"project storage limit ({MAX_PROJECT_BYTES // (1024*1024)} MiB) "
                "would be exceeded")

    def create_project(self, name: str) -> dict:
        name = _validate_name(name, "project name")
        with self._lock:
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "project"
            pid = f"{slug}-{uuid.uuid4().hex[:8]}"
            root = self.projects_dir / pid
            root.mkdir(parents=True, exist_ok=False)
            proj = {"id": pid, "name": name, "created_at": _now(),
                    "updated_at": _now()}
            self._registry["projects"][pid] = proj
            self._registry["active"] = pid
            self._save_registry()
            self._audit("create_project", {"project": pid, "name": name})
            return {**proj, "active": True, "size_bytes": 0, "file_count": 0}

    def list_projects(self) -> list[dict]:
        with self._lock:
            out = []
            for proj in sorted(self._registry["projects"].values(),
                               key=lambda p: p["created_at"]):
                root = self.projects_dir / proj["id"]
                count = sum(len(files) for _, _, files in os.walk(root)) \
                    if root.exists() else 0
                out.append({**proj,
                            "active": proj["id"] == self._registry["active"],
                            "size_bytes": self._project_size(proj["id"]),
                            "file_count": count})
            return out

    def rename_project(self, project_id: str, name: str) -> dict:
        name = _validate_name(name, "project name")
        with self._lock:
            proj = self._project(project_id)
            proj["name"] = name
            proj["updated_at"] = _now()
            self._save_registry()
            self._audit("rename_project", {"project": project_id, "name": name})
            return dict(proj)

    def delete_project(self, project_id: str, confirm: bool = False) -> dict:
        if not confirm:
            raise FileError("deleting a project requires confirmation")
        with self._lock:
            proj = self._project(project_id)
            root = (self.projects_dir / proj["id"]).resolve()
            if self.projects_dir.resolve() not in root.parents:
                raise FileError("refusing to delete outside the files root")
            shutil.rmtree(root, ignore_errors=True)
            del self._registry["projects"][project_id]
            if self._registry["active"] == project_id:
                remaining = list(self._registry["projects"])
                self._registry["active"] = remaining[-1] if remaining else None
            self._save_registry()
            self._audit("delete_project", {"project": project_id})
            return {"deleted": project_id, "name": proj["name"]}

    def set_active(self, project_id: str) -> dict:
        with self._lock:
            proj = self._project(project_id)
            self._registry["active"] = project_id
            self._save_registry()
            self._audit("set_active_project", {"project": project_id})
            return {**proj, "active": True}

    def active_project(self) -> dict | None:
        pid = self._registry.get("active")
        return dict(self._registry["projects"][pid]) if pid in \
            self._registry["projects"] else None

    # -- file operations ---------------------------------------------------------
    def _file_info(self, project_id: str, rel: str, path: Path) -> dict:
        st = path.stat()
        return {"project": project_id, "path": rel, "name": path.name,
                "type": mimetypes.guess_type(path.name)[0] or
                "application/octet-stream",
                "size_bytes": st.st_size, "modified_at": st.st_mtime,
                "status": "created"}

    def create_directory(self, project_id: str, path: str) -> dict:
        rel = _validate_rel_path(path)
        target = self._resolve_checked(project_id, rel, "create directory in")
        if target.exists() and not target.is_dir():
            raise FileError(f"{rel} exists and is not a directory")
        target = self._recheck(project_id, rel, "create directory in")
        target.mkdir(parents=True, exist_ok=True)
        self._audit("create_directory", {"project": project_id, "path": rel})
        return {"project": project_id, "path": rel, "status": "created"}

    def write_file(self, project_id: str, path: str, content: str,
                   overwrite: bool = False) -> dict:
        rel = _validate_rel_path(path)
        data = str(content).encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise FileError(f"file too large (limit {MAX_FILE_BYTES} bytes)")
        target = self._resolve_checked(project_id, rel, "write")
        existed = target.exists()
        if existed and not overwrite:
            raise FileError(f"{rel} already exists; pass overwrite=true to replace")
        if target.is_dir():
            raise FileError(f"{rel} is a directory")
        self._check_quota(project_id, len(data))
        target = self._recheck(project_id, rel, "write")
        _atomic_write(target, data)
        # Verify on disk before claiming success.
        if not target.is_file() or target.stat().st_size != len(data):
            raise FileError(f"write verification failed for {rel}")
        info = self._file_info(project_id, rel, target)
        info["status"] = "updated" if existed else "created"
        info["sha256"] = hashlib.sha256(data).hexdigest()
        self._audit("write_file", {"project": project_id, "path": rel,
                                   "bytes": len(data)})
        self._record_artifact("file", info)
        return info

    def read_file(self, project_id: str, path: str) -> dict:
        rel = _validate_rel_path(path)
        target = self._resolve_checked(project_id, rel, "read",
                                       must_exist=True)
        target = self._recheck(project_id, rel, "read", must_exist=True)
        if not target.is_file():
            raise FileError(f"{rel} is not a file")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise FileError(f"file too large to read (limit {MAX_FILE_BYTES})")
        data = target.read_bytes()
        try:
            content = data.decode("utf-8")
            binary = False
        except UnicodeDecodeError:
            content, binary = "", True
        info = self._file_info(project_id, rel, target)
        info.update({"content": content, "binary": binary,
                     "sha256": hashlib.sha256(data).hexdigest()})
        return info

    def edit_file(self, project_id: str, path: str, old_text: str,
                  new_text: str) -> dict:
        current = self.read_file(project_id, path)
        if current["binary"]:
            raise FileError("cannot edit a binary file as text")
        if current["content"].count(old_text) != 1:
            raise FileError(
                "old_text must occur exactly once "
                f"(found {current['content'].count(old_text)})")
        return self.write_file(project_id, path,
                               current["content"].replace(old_text, new_text, 1),
                               overwrite=True)

    def delete_file(self, project_id: str, path: str,
                    confirm: bool = False) -> dict:
        if not confirm:
            raise FileError("deleting a file requires confirmation")
        rel = _validate_rel_path(path)
        target = self._resolve_checked(project_id, rel, "delete",
                                       must_exist=True)
        target = self._recheck(project_id, rel, "delete", must_exist=True)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        self._audit("delete_file", {"project": project_id, "path": rel})
        return {"project": project_id, "path": rel, "status": "deleted"}

    def move_file(self, project_id: str, source: str, destination: str,
                  overwrite: bool = False) -> dict:
        src_rel, dst_rel = _validate_rel_path(source), _validate_rel_path(destination)
        # Both ends: moving .env to a public name exfiltrates it, moving
        # a public file onto .env overwrites the secret store.
        src = self._resolve_checked(project_id, src_rel, "move",
                                    must_exist=True)
        dst = self._resolve_checked(project_id, dst_rel, "move onto")
        if dst.exists() and not overwrite:
            raise FileError(f"{dst_rel} already exists")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = self._recheck(project_id, src_rel, "move", must_exist=True)
        dst = self._recheck(project_id, dst_rel, "move onto")
        os.replace(src, dst)
        self._audit("move_file", {"project": project_id, "from": src_rel,
                                  "to": dst_rel})
        return {"project": project_id, "from": src_rel, "path": dst_rel,
                "status": "moved"}

    def rename_file(self, project_id: str, path: str, new_name: str) -> dict:
        new_name = _validate_name(new_name, "file name")
        rel = _validate_rel_path(path)
        parent = PurePosixPath(rel).parent.as_posix()
        dest = new_name if parent == "." else f"{parent}/{new_name}"
        return self.move_file(project_id, rel, dest)

    def list_files(self, project_id: str, path: str = ".") -> dict:
        ws = self._workspace(project_id)
        if path in (".", ""):
            base, base_rel = ws.root, "."
        else:
            base_rel = _validate_rel_path(path)
            base = self._resolve_checked(project_id, base_rel, "list",
                                         must_exist=True)
        if not base.is_dir():
            raise FileError(f"{path} is not a directory")
        entries, truncated = [], False
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames
                                 if not os.path.islink(os.path.join(dirpath, d)))
            for name in sorted(dirnames + filenames):
                full = Path(dirpath) / name
                rel = full.relative_to(ws.root).as_posix()
                if _is_excluded(PurePosixPath(rel)):
                    continue
                # A symlink entry pointing at a secret (or out of the
                # project) is not listed under its public name.
                canonical = full.resolve()
                if ws.root.resolve() not in canonical.parents and \
                        canonical != ws.root.resolve():
                    continue
                canon_rel = canonical.relative_to(
                    ws.root.resolve()).as_posix() \
                    if canonical != ws.root.resolve() else "."
                if canon_rel != "." and _is_excluded(PurePosixPath(canon_rel)):
                    continue
                entries.append({
                    "path": rel, "name": name,
                    "kind": "directory" if full.is_dir() else "file",
                    "size_bytes": full.stat().st_size if full.is_file() else None,
                    "type": mimetypes.guess_type(name)[0] if full.is_file()
                    else None})
                if len(entries) >= MAX_TREE_ENTRIES:
                    truncated = True
                    break
            if truncated:
                break
        return {"project": project_id, "path": base_rel, "entries": entries,
                "truncated": truncated}

    def search_files(self, project_id: str, query: str) -> dict:
        needle = str(query or "").strip()
        if not needle:
            raise FileError("search query must not be empty")
        ws = self._workspace(project_id)
        results = []
        for dirpath, dirnames, filenames in os.walk(ws.root):
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in _EXCLUDE_DIRS
                           and not os.path.islink(os.path.join(dirpath, d))]
            for name in sorted(filenames):
                full = Path(dirpath) / name
                rel = full.relative_to(ws.root).as_posix()
                if _is_excluded(PurePosixPath(rel)):
                    continue
                canonical = full.resolve()
                if ws.root.resolve() not in canonical.parents:
                    continue  # symlink out of the project: never searched
                if _is_excluded(PurePosixPath(
                        canonical.relative_to(ws.root.resolve()).as_posix())):
                    continue  # symlink to a secret under a public name
                hit = {"path": rel, "name_match": needle.lower() in name.lower(),
                       "matches": []}
                if full.stat().st_size <= MAX_FILE_BYTES:
                    try:
                        text = full.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        text = ""
                    for i, line in enumerate(text.splitlines(), 1):
                        if needle.lower() in line.lower():
                            hit["matches"].append(
                                {"line": i, "text": line.strip()[:200]})
                            if len(hit["matches"]) >= 20:
                                break
                if hit["name_match"] or hit["matches"]:
                    results.append(hit)
                    if len(results) >= MAX_SEARCH_RESULTS:
                        return {"project": project_id, "query": needle,
                                "results": results, "truncated": True}
        return {"project": project_id, "query": needle, "results": results,
                "truncated": False}

    # -- project generation -------------------------------------------------------
    def generate_project(self, name: str, files: dict[str, str]) -> dict:
        """Create a project and write *files*, verifying each on disk."""
        proj = self.create_project(name)
        written, failed = [], []
        for rel, content in files.items():
            try:
                written.append(self.write_file(proj["id"], rel, content))
            except Exception as exc:  # report, never claim
                failed.append({"path": rel, "error": str(exc)})
        verified = []
        for info in written:
            target = self._resolve(proj["id"], info["path"], must_exist=True)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            verified.append({**info, "verified": digest == info["sha256"]})
        result = {"project": proj, "files": verified, "failed": failed,
                  "complete": not failed and all(v["verified"] for v in verified)}
        self._audit("generate_project", {"project": proj["id"],
                                         "files": len(verified),
                                         "failed": len(failed)})
        return result

    def generate_fastapi_project(self, name: str) -> dict:
        slug = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "app"
        files = {
            "README.md": f"# {name}\n\nFastAPI service generated by NOVA.\n\n"
                         "## Run\n\n```bash\npip install -r requirements.txt\n"
                         "uvicorn app.main:app --reload\n```\n\n"
                         "## Test\n\n```bash\npytest -q\n```\n",
            "requirements.txt": "fastapi>=0.115,<1\nuvicorn>=0.30,<1\n",
            "requirements-dev.txt": "-r requirements.txt\npytest>=8,<9\nhttpx>=0.27,<1\n",
            "pyproject.toml": f'[project]\nname = "{slug}"\nversion = "0.1.0"\n'
                              'requires-python = ">=3.10"\n',
            "app/__init__.py": "",
            "app/main.py": (
                '"""FastAPI application."""\n\nfrom fastapi import FastAPI\n\n'
                f'app = FastAPI(title="{name}")\n\n\n'
                '@app.get("/health")\nasync def health() -> dict:\n'
                '    return {"status": "ok"}\n\n\n'
                '@app.get("/items/{item_id}")\n'
                'async def read_item(item_id: int) -> dict:\n'
                '    return {"item_id": item_id}\n'),
            "tests/test_main.py": (
                "from fastapi.testclient import TestClient\n\n"
                "from app.main import app\n\nclient = TestClient(app)\n\n\n"
                "def test_health():\n"
                '    r = client.get("/health")\n'
                "    assert r.status_code == 200\n"
                '    assert r.json() == {"status": "ok"}\n\n\n'
                "def test_item():\n"
                '    assert client.get("/items/7").json() == {"item_id": 7}\n'),
            ".gitignore": "__pycache__/\n.venv/\n.env\n",
        }
        return self.generate_project(name, files)

    # -- import ---------------------------------------------------------------------
    def import_file(self, project_id: str, filename: str, data: bytes,
                    dest_dir: str = ".") -> dict:
        name = Path(str(filename or "")).name
        if not name or name in (".", ".."):
            raise FileError("invalid upload filename")
        if len(data) > MAX_UPLOAD_BYTES:
            raise FileError(f"upload too large (limit {MAX_UPLOAD_BYTES} bytes)")
        # The whole destination is checked, not just the filename:
        # importing into .git/hooks (or a symlinked dir resolving there)
        # would plant an executable git hook.
        rel = name if dest_dir in (".", "") else \
            f"{_validate_rel_path(dest_dir)}/{name}"
        target = self._resolve_checked(project_id, rel, "import")
        if target.exists():
            stem, suffix = Path(name).stem, Path(name).suffix
            for n in range(1, 1000):
                candidate = f"{stem}-{n}{suffix}"
                rel = candidate if dest_dir in (".", "") else \
                    f"{_validate_rel_path(dest_dir)}/{candidate}"
                target = self._resolve_checked(project_id, rel, "import")
                if not target.exists():
                    break
        self._check_quota(project_id, len(data))
        target = self._recheck(project_id, rel, "import")
        _atomic_write(target, data)
        info = self._file_info(project_id, rel, target)
        info["status"] = "imported"
        self._audit("import_file", {"project": project_id, "path": rel,
                                    "bytes": len(data)})
        self._record_artifact("file", info)
        return info

    def import_zip(self, data: bytes, name: str | None = None) -> dict:
        if len(data) > MAX_UPLOAD_BYTES:
            raise FileError(f"archive too large (limit {MAX_UPLOAD_BYTES} bytes)")
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as exc:
            raise FileError("not a valid ZIP archive") from exc
        infos = archive.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise FileError(f"archive has too many entries (limit {MAX_ZIP_ENTRIES})")
        total = sum(max(0, i.file_size) for i in infos)
        if total > MAX_ZIP_UNCOMPRESSED:
            raise FileError("archive uncompressed size exceeds limit "
                            f"({MAX_ZIP_UNCOMPRESSED} bytes)")
        # Validate every entry before extracting anything.
        plan: list[tuple[zipfile.ZipInfo, str]] = []
        for info in infos:
            raw = info.filename.replace("\\", "/")
            if not raw or raw.endswith("/"):
                continue
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise FileError(f"archive contains a symbolic link: {raw}")
            if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
                raise FileError(f"archive contains an absolute path: {raw}")
            parts = PurePosixPath(raw).parts
            if any(p == ".." for p in parts):
                raise FileError(f"archive contains path traversal: {raw}")
            rel = PurePosixPath(*[p for p in parts if p not in ("", ".")]).as_posix()
            if _is_excluded(PurePosixPath(rel)):
                continue  # secrets/caches in archives are dropped, not imported
            if info.compress_size and \
                    info.file_size / max(info.compress_size, 1) > MAX_ZIP_RATIO \
                    and info.file_size > 1024 * 1024:
                raise FileError(f"suspicious compression ratio (archive bomb?): {raw}")
            plan.append((info, rel))
        # Strip a single common top-level folder, as GitHub archives have.
        tops = {PurePosixPath(rel).parts[0] for _, rel in plan
                if len(PurePosixPath(rel).parts) > 1}
        if len(tops) == 1 and all(len(PurePosixPath(r).parts) > 1
                                  for _, r in plan):
            plan = [(i, PurePosixPath(*PurePosixPath(r).parts[1:]).as_posix())
                    for i, r in plan]
        proj = self.create_project(name or "Imported project")
        written, failed = [], []
        extracted = 0
        for info, rel in plan:
            try:
                remaining = MAX_ZIP_UNCOMPRESSED - extracted
                payload = _read_zip_entry_bounded(archive, info, remaining)
                extracted += len(payload)
                target = self._resolve_checked(proj["id"], rel, "import")
                _atomic_write(target, payload)
                written.append(rel)
            except FileError as exc:
                if "uncompressed size exceeds" in str(exc) \
                        or "archive bomb" in str(exc):
                    raise
                failed.append({"path": rel, "error": str(exc)})
            except Exception as exc:
                failed.append({"path": rel, "error": str(exc)})
        self._audit("import_zip", {"project": proj["id"],
                                   "files": len(written), "failed": len(failed)})
        return {"project": proj, "files": written, "failed": failed,
                "complete": not failed,
                "note": "imported code is never executed automatically"}

    # -- export / artifacts -----------------------------------------------------------
    def _record_artifact(self, kind: str, info: dict) -> dict:
        artifact = {"id": uuid.uuid4().hex[:16], "kind": kind,
                    "created_at": _now(), **info}
        with self._lock:
            self._registry["artifacts"] = \
                (self._registry["artifacts"] + [artifact])[-100:]
            self._save_registry()
        return artifact

    def list_artifacts(self, limit: int = 50) -> list[dict]:
        return list(reversed(self._registry["artifacts"][-limit:]))

    def export_zip(self, project_id: str, path: str = ".") -> dict:
        proj = self._project(project_id)
        ws = self._workspace(project_id)
        if path in (".", ""):
            base, label = ws.root, proj["name"]
        else:
            rel = _validate_rel_path(path)
            # Exporting .git itself (or a symlink resolving to it / to
            # .env) is refused, not silently included file by file.
            base = self._resolve_checked(project_id, rel, "export",
                                         must_exist=True)
            label = f"{proj['name']}-{Path(rel).name}"
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-") or "export"
        filename = f"{safe}-{stamp}-{uuid.uuid4().hex[:6]}.zip"
        final = self.exports_dir / filename
        tmp = self.exports_dir / f".{filename}.tmp-{uuid.uuid4().hex[:8]}"
        count = 0
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                if base.is_file():
                    zf.write(base, base.name)
                    count = 1
                else:
                    for dirpath, dirnames, filenames in os.walk(base):
                        dirnames[:] = [d for d in dirnames
                                       if d.lower() not in _EXCLUDE_DIRS
                                       and not os.path.islink(
                                           os.path.join(dirpath, d))]
                        for fname in sorted(filenames):
                            full = Path(dirpath) / fname
                            if full.is_symlink():
                                continue
                            arc = full.relative_to(base).as_posix()
                            if _is_excluded(PurePosixPath(arc)):
                                continue
                            # Canonical path relative to the project:
                            # catches excluded ancestors the arc name
                            # (relative to the export base) would hide.
                            canonical = full.resolve()
                            if ws.root.resolve() not in canonical.parents:
                                continue
                            if _is_excluded(PurePosixPath(
                                    canonical.relative_to(
                                        ws.root.resolve()).as_posix())):
                                continue
                            zf.write(full, arc)
                            count += 1
            if count == 0:
                raise FileError("nothing to export (empty or all excluded)")
            os.replace(tmp, final)  # atomic: no partial exports
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        info = {"project": project_id, "path": path, "name": filename,
                "type": "application/zip", "size_bytes": final.stat().st_size,
                "file_count": count, "status": "exported",
                "export_file": filename}
        artifact = self._record_artifact("zip", info)
        self._audit("export_zip", {"project": project_id, "path": path,
                                   "files": count, "bytes": info["size_bytes"]})
        return {**info, "artifact_id": artifact["id"],
                "download_url": f"/api/files/artifacts/{artifact['id']}/download"}

    def artifact_path(self, artifact_id: str) -> tuple[Path, str]:
        for artifact in self._registry["artifacts"]:
            if artifact["id"] == artifact_id:
                if artifact["kind"] == "zip":
                    path = (self.exports_dir / artifact["export_file"]).resolve()
                    if self.exports_dir.resolve() not in path.parents \
                            or not path.is_file():
                        raise FileError("export no longer available")
                    return path, artifact["name"]
                target = self._resolve_checked(
                    artifact["project"], artifact["path"], "download",
                    must_exist=True)
                return target, artifact["name"]
        raise FileError(f"unknown artifact: {artifact_id!r}")

    def download_path(self, project_id: str, path: str) -> tuple[Path, str]:
        rel = _validate_rel_path(path)
        target = self._resolve_checked(project_id, rel, "download",
                                       must_exist=True)
        target = self._recheck(project_id, rel, "download", must_exist=True)
        if not target.is_file():
            raise FileError(f"{rel} is not a file; export it as ZIP instead")
        self._audit("download_file", {"project": project_id, "path": rel})
        return target, target.name


# -- agent tools -------------------------------------------------------------------

def register_file_tools(registry, manager: FileManager) -> list[str]:
    """Register the file tools on the existing ToolRegistry boundary."""
    from nova.core.tools import ToolSpec

    def schema(props: dict, required: list[str]) -> dict:
        return {"type": "object", "properties": props, "required": required,
                "additionalProperties": False}

    s = {"type": "string"}
    specs = [
        ("list_projects", "List project workspaces and their ids "
         "(call before file tools to find project_id).",
         lambda: {"projects": manager.list_projects(),
                  "active": manager.active_project()},
         "low", schema({}, [])),
        ("create_project", "Create an isolated project workspace (optionally "
         "generate a FastAPI starter with template='fastapi').",
         lambda name, template=None: manager.generate_fastapi_project(name)
         if template == "fastapi" else manager.create_project(name),
         "medium", schema({"name": s, "template": {"type": "string",
                          "enum": ["fastapi"]}}, ["name"])),
        ("create_directory", "Create a directory inside a project.",
         manager.create_directory, "medium",
         schema({"project_id": s, "path": s}, ["project_id", "path"])),
        ("write_file", "Write a real file into a project (atomic, verified).",
         manager.write_file, "medium",
         schema({"project_id": s, "path": s, "content": s,
                 "overwrite": {"type": "boolean"}},
                ["project_id", "path", "content"])),
        ("read_file", "Read a file from a project.",
         manager.read_file, "low",
         schema({"project_id": s, "path": s}, ["project_id", "path"])),
        ("edit_file", "Replace one exact occurrence of old_text in a file.",
         manager.edit_file, "medium",
         schema({"project_id": s, "path": s, "old_text": s, "new_text": s},
                ["project_id", "path", "old_text", "new_text"])),
        ("delete_file", "Delete a file/folder in a project (approval-gated).",
         lambda project_id, path: manager.delete_file(project_id, path,
                                                      confirm=True),
         "sensitive", schema({"project_id": s, "path": s},
                             ["project_id", "path"])),
        ("move_file", "Move a file within a project.",
         manager.move_file, "medium",
         schema({"project_id": s, "source": s, "destination": s,
                 "overwrite": {"type": "boolean"}},
                ["project_id", "source", "destination"])),
        ("rename_file", "Rename a file within its folder.",
         manager.rename_file, "medium",
         schema({"project_id": s, "path": s, "new_name": s},
                ["project_id", "path", "new_name"])),
        ("list_files", "List project files/folders.",
         manager.list_files, "low",
         schema({"project_id": s, "path": s}, ["project_id"])),
        ("search_files", "Search file names and text content in a project.",
         manager.search_files, "low",
         schema({"project_id": s, "query": s}, ["project_id", "query"])),
        ("export_project", "Export a project/folder as a downloadable ZIP "
         "artifact (secrets/caches excluded).",
         manager.export_zip, "medium",
         schema({"project_id": s, "path": s}, ["project_id"])),
    ]
    names = []
    for name, desc, handler, risk, sch in specs:
        registry.register(ToolSpec(name=name, description=desc, handler=handler,
                                   risk_class=risk, input_schema=sch))
        # Seed enabled only when no permission row exists (explicit user
        # disable survives restarts); approval gating still applies.
        row = registry.db.query_one(
            "SELECT allowed FROM tool_permissions WHERE tool_name = ?", (name,))
        if row is None:
            registry.set_permission(name, True)
        names.append(name)
    return names
