"""Governing-spec regression tests (external-review P0 batch).

1 notes round-trip/case collision · 2 pending-review UI · 3 eager lifespan
4 emergency-stop rechecks · 5 schema ReDoS · 6 files secret exclusion
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.config import AgentConfig
from nova.core.consolidation import Consolidator
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.core.schema_validation import SchemaError, validate_schema
from nova.core.tools import BuiltinTools
from nova.dashboard import AgentState, create_app
from nova.db import Database
from nova.files import FileError, FileManager

# -- 1. notes ---------------------------------------------------------------

def test_note_hashed_name_round_trips_through_list(tmp_path):
    notes = BuiltinTools(tmp_path / "notes")
    notes.note_write("a!", "first")
    listed = notes.note_list()
    assert len(listed) == 1 and "~" in listed[0]  # hashed address form
    # The listed name must be readable as-is (round-trip).
    assert notes.note_read(listed[0])["content"] == "first"
    # ...and writable as-is (updates the same note, no second file).
    notes.note_write(listed[0], "updated")
    assert notes.note_read("a!")["content"] == "updated"
    assert notes.note_list() == listed


def test_note_case_variants_distinct_on_case_insensitive_fs(tmp_path):
    notes = BuiltinTools(tmp_path / "notes")
    notes.note_write("Title", "upper")
    notes.note_write("title", "lower")
    assert notes.note_read("Title")["content"] == "upper"
    assert notes.note_read("title")["content"] == "lower"
    names = [p.name for p in (tmp_path / "notes").glob("*.md")]
    assert len(names) == 2
    # Distinct even where the filesystem folds case (Windows/macOS).
    assert len({n.casefold() for n in names}) == 2
    for listed in notes.note_list():
        assert notes.note_read(listed)["content"] in {"upper", "lower"}


# -- 2. pending-review UI -----------------------------------------------------

def test_pending_review_ui_section_wired_textcontent_only():
    html = (Path(__file__).parent.parent / "nova" / "static"
            / "index.html").read_text(encoding="utf-8")
    assert 'id="pending-review-list"' in html
    assert 'id="pending-review-refresh"' in html
    assert "Pending review" in html
    assert 'api("/api/memories/pending-review")' in html
    assert '"/api/memories/pending-review/"' in html
    assert '"/approve"' in html and '"/reject"' in html
    assert "loadPendingReview" in html
    # Wired into app start + refresh button, like contradictions.
    assert html.count("loadPendingReview") >= 3
    assert "innerHTML" not in html  # textContent-only rendering (existing rule)


# -- 3. lifespan eager core ---------------------------------------------------

def test_lifespan_starts_core_eagerly_and_shuts_down_cleanly(
        tmp_ws, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as client:
        # Eager: core exists before any request initializes it lazily.
        assert dashboard_module._STATE.core is not None
        resp = client.get("/api/health")
        assert resp.status_code == 200
        # Unauthenticated health still leaks nothing.
        assert set(resp.json()) == {"status", "version"}
    # Clean shutdown on lifespan exit.
    assert dashboard_module._STATE.core is None
    assert dashboard_module._STATE.auth is None


def test_lifespan_startup_failure_cleans_up(tmp_ws, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    shutdowns = []

    class FailingCore:
        async def startup(self):
            raise RuntimeError("boom")

        async def shutdown(self):
            shutdowns.append(True)

    monkeypatch.setattr(dashboard_module, "AgentCore", FailingCore)
    with pytest.raises(RuntimeError, match="boom"):
        with TestClient(create_app()):
            pass
    assert dashboard_module._STATE.core is None
    assert shutdowns == [True]  # partially-started core was shut down


# -- 4. emergency-stop rechecks ------------------------------------------------

def _engine(db, model):
    memory = MemoryStore(db)
    return ConversationEngine(db, AgentConfig(), Personality(db), memory,
                              Retriever(db, memory), model)


class _Model:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        return self.fn(self.calls)


def _seed_conversation(db):
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026')")
    db.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at)"
        " VALUES('c1','user','my sister Mara lives in Oslo','2026')")
    return "c1"


_CANDIDATE = json.dumps([{
    "kind": "fact", "origin": "agent_observation",
    "content": "sister Mara lives in Oslo", "importance": 0.8,
    "evidence": "msg:0"}])


@pytest.mark.asyncio
async def test_consolidation_emergency_stop_pre_model(tmp_ws):
    db = Database()
    cid = _seed_conversation(db)
    db.set_setting("emergency_stop", "1")
    model = _Model(lambda n: {"content": _CANDIDATE})
    conv = Consolidator(MemoryStore(db), model, _engine(db, model))
    assert await conv.consolidate(cid) == []
    assert model.calls == 0  # no model spend under emergency stop
    db.close()


@pytest.mark.asyncio
async def test_consolidation_emergency_stop_post_model(tmp_ws):
    db = Database()
    cid = _seed_conversation(db)

    def reply(_n):
        db.set_setting("emergency_stop", "1")  # engaged during model call
        return {"content": _CANDIDATE}

    model = _Model(reply)
    conv = Consolidator(MemoryStore(db), model, _engine(db, model))
    assert await conv.consolidate(cid) == []
    assert db.query("SELECT * FROM memories") == []  # nothing stored
    # Watermark not advanced: batch can run once the stop is cleared.
    assert db.query("SELECT * FROM consolidation_state") == []
    db.close()


@pytest.mark.asyncio
async def test_conversation_recheck_after_model_before_persist(tmp_ws):
    db = Database()

    def reply(_n):
        db.set_setting("emergency_stop", "1")
        return {"content": "hello", "tool_calls": [], "model": "fake"}

    conv = _engine(db, _Model(reply))
    with pytest.raises(PermissionError, match="emergency stop"):
        await conv.handle_user_message("hi")
    roles = [r["role"] for r in db.query("SELECT role FROM messages ORDER BY id")]
    assert roles == ["user"]  # assistant reply not persisted
    db.close()


@pytest.mark.asyncio
async def test_conversation_recheck_after_tool_before_next_tool(tmp_ws):
    db = Database()
    executed = []

    class Registry:
        def list_tools(self):
            return [{"name": "note_list", "description": "list",
                     "allowed": True,
                     "input_schema": {"type": "object", "properties": {},
                                      "additionalProperties": False}}]

        async def execute(self, actor, name, args, source=None):
            executed.append(name)
            db.set_setting("emergency_stop", "1")  # engaged during tool
            return {"result": []}

    def reply(_n):
        call = {"id": "1", "function": {"name": "note_list",
                                        "arguments": "{}"}}
        call2 = {"id": "2", "function": {"name": "note_list",
                                         "arguments": "{}"}}
        return {"content": "", "tool_calls": [call, call2], "model": "fake"}

    conv = _engine(db, _Model(reply))
    conv.tool_registry = Registry()
    with pytest.raises(PermissionError, match="emergency stop"):
        await conv.handle_user_message("list my notes")
    assert executed == ["note_list"]  # second tool never ran
    roles = [r["role"] for r in db.query("SELECT role FROM messages ORDER BY id")]
    assert roles == ["user"]
    db.close()


# -- 5. schema ReDoS ------------------------------------------------------------

@pytest.mark.parametrize("pattern", [
    "a*a*a*a*a*b",
    "a+a+a+$",
    r"\d+\d+\d+$",
    "[a-z]*[a-z]*[a-z]*$",
    ".*.*.*x",
    "a{2,}a{2,}b",
    "(?:a*)(?:a*)b",
    r"\w+\w+$",
])
def test_schema_rejects_adjacent_overlapping_quantifiers(pattern):
    with pytest.raises(SchemaError):
        validate_schema({"type": "string", "pattern": pattern})


@pytest.mark.parametrize("pattern", [
    "^[A-Za-z0-9][A-Za-z0-9._-]*$",
    r"^\d{4}-\d{2}-\d{2}$",
    "^[a-z]+$",
    "a*b*",
    r"^\w+@\w+\.\w+$",
    "^https?://example\\.com/.*$",
    "^(foo|bar)$",
    r"^[A-Z][a-z]+( [A-Z][a-z]+)*$".replace(")*", ")"),  # unquantified group
    "^[0-9a-f]{8}-[0-9a-f]{4}$",
    "colou?r",
])
def test_schema_allows_legitimate_patterns(pattern):
    validate_schema({"type": "string", "pattern": pattern})


# -- 6. files secret exclusion --------------------------------------------------

@pytest.fixture()
def project(tmp_path):
    fm = FileManager(tmp_path / "files")
    pid = fm.create_project("Proj")["id"]
    root = fm.projects_dir / pid
    (root / ".env").write_text("SECRET=1", encoding="utf-8")
    (root / ".git" / "hooks").mkdir(parents=True)
    (root / ".git" / "config").write_text("gitconfig", encoding="utf-8")
    (root / "public.txt").write_text("hello", encoding="utf-8")
    return fm, pid, root


def test_symlink_to_env_read_write_delete_blocked(project):
    fm, pid, root = project
    (root / "link.txt").symlink_to(root / ".env")
    with pytest.raises(FileError):
        fm.read_file(pid, "link.txt")
    with pytest.raises(FileError):
        fm.write_file(pid, "link.txt", "x", overwrite=True)
    with pytest.raises(FileError):
        fm.delete_file(pid, "link.txt", confirm=True)
    with pytest.raises(FileError):
        fm.download_path(pid, "link.txt")
    assert (root / ".env").read_text(encoding="utf-8") == "SECRET=1"
    # Search/list must not leak it either.
    assert fm.search_files(pid, "SECRET")["results"] == []
    assert "link.txt" not in [e["path"] for e in fm.list_files(pid)["entries"]]


def test_env_case_variants_blocked(project):
    fm, pid, root = project
    (root / ".ENV").write_text("SECRET=2", encoding="utf-8")
    (root / ".Env.local").write_text("SECRET=3", encoding="utf-8")
    for path in (".ENV", ".Env.local", ".eNv"):
        with pytest.raises(FileError):
            fm.read_file(pid, path)
        with pytest.raises(FileError):
            fm.write_file(pid, path, "x", overwrite=True)
    with pytest.raises(FileError):
        fm.move_file(pid, "public.txt", ".ENV", overwrite=True)


def test_write_through_symlinked_dir_into_git_blocked(project):
    fm, pid, root = project
    (root / "linkdir").symlink_to(root / ".git", target_is_directory=True)
    with pytest.raises(FileError):
        fm.write_file(pid, "linkdir/evil", "x")
    with pytest.raises(FileError):
        fm.read_file(pid, "linkdir/config")
    with pytest.raises(FileError):
        fm.create_directory(pid, "linkdir/newdir")
    assert not (root / ".git" / "evil").exists()


def test_move_env_both_directions_blocked(project):
    fm, pid, root = project
    with pytest.raises(FileError):
        fm.move_file(pid, ".env", "public2.txt")
    with pytest.raises(FileError):
        fm.move_file(pid, "public.txt", ".env", overwrite=True)
    with pytest.raises(FileError):
        fm.rename_file(pid, ".env", "public2.txt")
    assert (root / ".env").exists() and (root / "public.txt").exists()


def test_export_git_excluded(project):
    fm, pid, root = project
    info = fm.export_zip(pid)
    with zipfile.ZipFile(fm.exports_dir / info["export_file"]) as zf:
        names = zf.namelist()
    assert "public.txt" in names
    assert not any(n.startswith(".git") or n == ".env" for n in names)
    with pytest.raises(FileError):
        fm.export_zip(pid, ".git")
    (root / "linkdir").symlink_to(root / ".git", target_is_directory=True)
    with pytest.raises(FileError):
        fm.export_zip(pid, "linkdir")
    (root / "link.txt").symlink_to(root / ".env")
    with pytest.raises(FileError):
        fm.export_zip(pid, "link.txt")


def test_import_into_git_hooks_rejected(project):
    fm, pid, root = project
    with pytest.raises(FileError):
        fm.import_file(pid, "pre-commit", b"#!/bin/sh\n", dest_dir=".git/hooks")
    assert not (root / ".git" / "hooks" / "pre-commit").exists()
    (root / "linkdir").symlink_to(root / ".git", target_is_directory=True)
    with pytest.raises(FileError):
        fm.import_file(pid, "pre-commit", b"x", dest_dir="linkdir/hooks")
    assert not (root / ".git" / "hooks" / "pre-commit").exists()


def test_mkdir_under_git_blocked(project):
    fm, pid, root = project
    with pytest.raises(FileError):
        fm.create_directory(pid, ".git/newdir")
    with pytest.raises(FileError):
        fm.create_directory(pid, ".GIT/newdir")
    assert not (root / ".git" / "newdir").exists()
