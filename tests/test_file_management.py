"""File management / import / export / artifacts (feat/file-management)."""

import io
import os
import zipfile

import pytest

from nova.files import FileError, FileManager, register_file_tools


@pytest.fixture()
def mgr(tmp_path):
    return FileManager(tmp_path / "files")


@pytest.fixture()
def proj(mgr):
    return mgr.create_project("Demo")


def make_zip(entries: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


# -- projects & persistence ---------------------------------------------------

def test_project_crud_and_persistence(mgr, tmp_path):
    p = mgr.create_project("Alpha")
    mgr.write_file(p["id"], "a.txt", "hello")
    mgr.rename_project(p["id"], "Alpha Renamed")
    again = FileManager(tmp_path / "files")  # restart
    projects = again.list_projects()
    assert [x["name"] for x in projects] == ["Alpha Renamed"]
    assert again.read_file(p["id"], "a.txt")["content"] == "hello"
    assert again.active_project()["id"] == p["id"]
    with pytest.raises(FileError):
        again.delete_project(p["id"])  # confirmation required
    again.delete_project(p["id"], confirm=True)
    assert again.list_projects() == []


def test_switch_active(mgr):
    a = mgr.create_project("A")
    b = mgr.create_project("B")
    assert mgr.active_project()["id"] == b["id"]
    mgr.set_active(a["id"])
    assert mgr.active_project()["id"] == a["id"]


# -- file operations ------------------------------------------------------------

def test_file_ops_nested(mgr, proj):
    pid = proj["id"]
    mgr.create_directory(pid, "src/pkg")
    info = mgr.write_file(pid, "src/pkg/mod.py", "x = 1\n")
    assert info["status"] == "created" and info["size_bytes"] == 6
    with pytest.raises(FileError):
        mgr.write_file(pid, "src/pkg/mod.py", "y = 2\n")  # collision
    mgr.edit_file(pid, "src/pkg/mod.py", "x = 1", "x = 42")
    assert mgr.read_file(pid, "src/pkg/mod.py")["content"] == "x = 42\n"
    mgr.rename_file(pid, "src/pkg/mod.py", "renamed.py")
    mgr.move_file(pid, "src/pkg/renamed.py", "src/moved.py")
    tree = mgr.list_files(pid)
    paths = {e["path"] for e in tree["entries"]}
    assert "src/moved.py" in paths and "src/pkg" in paths
    found = mgr.search_files(pid, "42")
    assert found["results"][0]["path"] == "src/moved.py"
    with pytest.raises(FileError):
        mgr.delete_file(pid, "src/moved.py")  # confirmation required
    mgr.delete_file(pid, "src/moved.py", confirm=True)
    assert not (mgr.projects_dir / pid / "src/moved.py").exists()


@pytest.mark.parametrize("bad", ["../escape.txt", "/abs.txt", "a/../../b.txt",
                                 "C:\\win.txt", "..\\escape.txt"])
def test_traversal_rejected(mgr, proj, bad):
    with pytest.raises(FileError):
        mgr.write_file(proj["id"], bad, "x")
    with pytest.raises(FileError):
        mgr.read_file(proj["id"], bad)


def test_symlink_escape_rejected(mgr, proj, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    link = mgr.projects_dir / proj["id"] / "link.txt"
    os.symlink(outside, link)
    with pytest.raises(FileError):
        mgr.read_file(proj["id"], "link.txt")


def test_secret_files_refused(mgr, proj):
    for name in (".env", "secrets.json", "key.pem", "api_key.txt"):
        with pytest.raises(FileError):
            mgr.write_file(proj["id"], name, "x")


def test_size_limit(mgr, proj, monkeypatch):
    import nova.files as files_mod
    monkeypatch.setattr(files_mod, "MAX_FILE_BYTES", 10)
    with pytest.raises(FileError):
        mgr.write_file(proj["id"], "big.txt", "x" * 11)


def test_atomic_write_no_temp_left(mgr, proj):
    mgr.write_file(proj["id"], "a.txt", "data")
    leftovers = [p.name for p in (mgr.projects_dir / proj["id"]).iterdir()
                 if ".tmp-" in p.name]
    assert leftovers == []


# -- import -----------------------------------------------------------------------

def test_import_file_collision_renamed(mgr, proj):
    a = mgr.import_file(proj["id"], "note.txt", b"one")
    b = mgr.import_file(proj["id"], "note.txt", b"two")
    assert a["path"] == "note.txt" and b["path"] == "note-1.txt"
    with pytest.raises(FileError):
        mgr.import_file(proj["id"], ".env", b"SECRET=1")


def test_import_zip_strips_top_folder_and_secrets(mgr):
    data = make_zip({"myproj/app.py": "print(1)\n", "myproj/.env": "S=1",
                     "myproj/README.md": "# hi\n"})
    result = mgr.import_zip(data, name="Imported")
    assert result["complete"]
    assert sorted(result["files"]) == ["README.md", "app.py"]
    pid = result["project"]["id"]
    assert mgr.read_file(pid, "app.py")["content"] == "print(1)\n"


@pytest.mark.parametrize("evil", ["../evil.py", "/abs.py", "a/../../evil.py"])
def test_malicious_zip_traversal_rejected(mgr, evil):
    with pytest.raises(FileError):
        mgr.import_zip(make_zip({evil: "x", "ok.py": "y"}))
    assert mgr.list_projects() == []  # nothing extracted


def test_malicious_zip_symlink_rejected(mgr):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("link")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(FileError):
        mgr.import_zip(buf.getvalue())


def test_zip_bomb_ratio_rejected(mgr):
    data = make_zip({"bomb.bin": b"\x00" * (2 * 1024 * 1024)})
    with pytest.raises(FileError):
        mgr.import_zip(data)


def test_import_invalid_zip(mgr):
    with pytest.raises(FileError):
        mgr.import_zip(b"not a zip")


# -- export -------------------------------------------------------------------------

def test_export_zip_excludes_secrets_and_caches(mgr, proj):
    pid = proj["id"]
    mgr.write_file(pid, "main.py", "print('hi')\n")
    root = mgr.projects_dir / pid
    (root / ".env").write_text("SECRET=1")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "main.pyc").write_bytes(b"\x00")
    (root / ".venv").mkdir()
    (root / ".venv" / "pyvenv.cfg").write_text("x")
    export = mgr.export_zip(pid)
    assert export["file_count"] == 1
    path, name = mgr.artifact_path(export["artifact_id"])
    with zipfile.ZipFile(path) as zf:
        assert zf.namelist() == ["main.py"]
    assert name.endswith(".zip")


def test_export_unique_names_and_folder(mgr, proj):
    pid = proj["id"]
    mgr.write_file(pid, "docs/readme.md", "# hi")
    a = mgr.export_zip(pid, "docs")
    b = mgr.export_zip(pid, "docs")
    assert a["name"] != b["name"]
    path, _ = mgr.artifact_path(a["artifact_id"])
    with zipfile.ZipFile(path) as zf:
        assert zf.namelist() == ["readme.md"]


def test_download_path_jail(mgr, proj):
    mgr.write_file(proj["id"], "a.txt", "hi")
    path, name = mgr.download_path(proj["id"], "a.txt")
    assert name == "a.txt" and path.read_text() == "hi"
    with pytest.raises(FileError):
        mgr.download_path(proj["id"], "../registry.json")


def test_audit_log(mgr, proj):
    mgr.write_file(proj["id"], "a.txt", "hi")
    ops = [e["op"] for e in mgr.audit_log()]
    assert "create_project" in ops and "write_file" in ops


# -- generation + tools ---------------------------------------------------------------

def test_generate_fastapi_project_verified(mgr):
    result = mgr.generate_fastapi_project("My API")
    assert result["complete"] and not result["failed"]
    paths = {f["path"] for f in result["files"]}
    assert {"app/main.py", "tests/test_main.py", "README.md",
            "requirements.txt"} <= paths
    assert all(f["verified"] for f in result["files"])
    root = mgr.projects_dir / result["project"]["id"]
    assert "FastAPI" in (root / "app/main.py").read_text()


def test_tools_registered_and_executable(mgr, tmp_path):
    from nova.config import AgentConfig
    from nova.core.tools import ToolRegistry
    from nova.db import Database
    db = Database(str(tmp_path / "t.db"))
    registry = ToolRegistry(AgentConfig(), db)
    names = register_file_tools(registry, mgr)
    for expected in ("create_project", "create_directory", "write_file",
                     "read_file", "edit_file", "delete_file", "move_file",
                     "rename_file", "list_files", "search_files"):
        assert expected in names
    proj = mgr.create_project("ToolProj")
    import asyncio
    out = asyncio.run(registry.execute(
        "user", "write_file", {"project_id": proj["id"], "path": "x.py",
                       "content": "x=1"}))
    assert out["state"] == "done" and out["result"]["status"] == "created"


# -- dashboard API ----------------------------------------------------------------------

@pytest.fixture()
def client(tmp_ws, monkeypatch):
    from fastapi.testclient import TestClient
    import nova.dashboard as dash
    from nova.credentials import SecretStore
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        "test-token", data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dash, "_STATE", dash.AgentState())
    monkeypatch.delenv("NOVA_REQUIRE_LOGIN", raising=False)
    monkeypatch.delenv("NOVA_BIND_HOST", raising=False)
    with TestClient(dash.create_app(), client=("127.0.0.1", 54321),
                    raise_server_exceptions=False) as c:
        yield c


def test_dashboard_file_flow_and_auth(client):
    # localhost auto-session: no sign-in needed
    r = client.post("/api/files/projects", json={"name": "WebProj"})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    r = client.put(f"/api/files/projects/{pid}/file",
                   json={"path": "hello.txt", "content": "hello world"})
    assert r.status_code == 200, r.text
    r = client.get(f"/api/files/projects/{pid}/download",
                   params={"path": "hello.txt"})
    assert r.status_code == 200 and r.content == b"hello world"
    r = client.post(f"/api/files/projects/{pid}/export", json={"path": "."})
    assert r.status_code == 200, r.text
    url = r.json()["download_url"]
    r = client.get(url)
    assert r.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        assert zf.read("hello.txt") == b"hello world"
    # upload + import-zip raw body
    r = client.post(f"/api/files/projects/{pid}/upload",
                    params={"filename": "up.txt"}, content=b"uploaded")
    assert r.status_code == 200, r.text
    r = client.post("/api/files/import-zip", params={"name": "Zipped"},
                    content=make_zip({"a.py": "x=1"}))
    assert r.status_code == 200, r.text
    # destructive delete: loopback auto-session needs no step-up popup
    # (Kai-directed; non-loopback/REQUIRE_LOGIN still step-up, see
    # tests/test_stepup_loopback.py)
    r = client.delete(f"/api/files/projects/{pid}")
    assert r.status_code == 200


def test_dashboard_traversal_blocked(client):
    r = client.post("/api/files/projects", json={"name": "Safe"})
    pid = r.json()["id"]
    r = client.get(f"/api/files/projects/{pid}/download",
                   params={"path": "../../config/secrets.json"})
    assert r.status_code == 400
