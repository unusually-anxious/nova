"""Regressions for the external review fixes."""
from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import sqlite3
import threading
import time
import zipfile
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import uvicorn

from nova.config import AgentConfig
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.core.tools import ToolRegistry
from nova.credentials import SecretStore
from nova.db import Database
from nova.files import FileError, FileManager, register_file_tools
import nova.files as files_mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class SlowStreamModel:
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, **kwargs):
        return {"content": "fallback", "tool_calls": [], "model": "stub",
                "usage": {}}

    async def stream_chat(self, messages, **kwargs):
        self.calls += 1
        for delta in ("Hel", "lo ", "stream"):
            await asyncio.sleep(0.12)
            yield {"delta": delta}
        yield {"finish": "stop", "model": "GLM-5.3-Flash",
               "usage": {"prompt_tokens": 3, "completion_tokens": 3,
                         "total_tokens": 6}}


class ToolStreamModel:
    def __init__(self, tool_name="create_project", tool_args=None):
        self.tool_name = tool_name
        self.tool_args = tool_args or {"name": "My API"}
        self.seen_stream_tools = None
        self.chat_calls = 0

    async def stream_chat(self, messages, **kwargs):
        self.seen_stream_tools = kwargs.get("tools")
        yield {
            "finish": "tool_calls",
            "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": self.tool_name,
                             "arguments": json.dumps(self.tool_args)},
            }],
            "model": "GLM-5.3-Flash",
            "usage": {"prompt_tokens": 11, "completion_tokens": 4,
                      "total_tokens": 15},
        }

    async def chat(self, messages, **kwargs):
        self.chat_calls += 1
        return {"content": "Created the project.", "tool_calls": [],
                "model": "GLM-5.3-Flash",
                "usage": {"prompt_tokens": 20, "completion_tokens": 5,
                          "total_tokens": 25}}


class PlainStreamModel:
    def __init__(self):
        self.seen_stream_tools = None

    async def stream_chat(self, messages, **kwargs):
        self.seen_stream_tools = kwargs.get("tools")
        for delta in ("Hel", "lo"):
            yield {"delta": delta}
        yield {"finish": "stop", "model": "DeepSeek-V4.1-Flash",
               "usage": {"prompt_tokens": 2, "completion_tokens": 1,
                         "total_tokens": 3}}

    async def chat(self, messages, **kwargs):
        return {"content": "Hello", "tool_calls": [],
                "model": "DeepSeek-V4.1-Flash", "usage": {}}


@pytest_asyncio.fixture()
async def tool_engine(tmp_path, tmp_ws):
    db = Database()
    memory = MemoryStore(db)
    config = AgentConfig()
    model = ToolStreamModel()
    conv = ConversationEngine(db, config, Personality(db), memory,
                              Retriever(db, memory), model)
    registry = ToolRegistry(config, db)
    registry.register_builtins()
    files = FileManager(tmp_path / "files")
    register_file_tools(registry, files)
    conv.tool_registry = registry
    conv.file_manager = files
    yield conv, model, files
    db.close()


def test_uvicorn_chat_stream_completes(tmp_path, monkeypatch):
    """Real Uvicorn must finish SSE; TestClient hid the disconnect bug."""
    monkeypatch.setenv("NOVA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()

    import nova.dashboard as dashboard_module
    from nova.dashboard import AgentState, create_app

    dashboard_module._STATE = AgentState()
    app = create_app()
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not server.started:
            time.sleep(0.05)
        assert server.started
        while time.monotonic() < deadline and dashboard_module._STATE.core is None:
            time.sleep(0.05)
        core = dashboard_module._STATE.core
        assert core is not None
        stub = SlowStreamModel()
        core.conversation.model.stream_chat = stub.stream_chat
        core.conversation.model.chat = stub.chat
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            health = client.get(f"http://127.0.0.1:{port}/api/health")
            assert health.status_code == 200
            with client.stream(
                    "POST", f"http://127.0.0.1:{port}/api/chat/stream",
                    json={"message": "hello there"}) as resp:
                assert resp.status_code == 200
                body = "".join(resp.iter_text())
        assert "Hello stream" in body
        assert '"type": "done"' in body or '"type":"done"' in body
        assert stub.calls == 1
    finally:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_stream_offers_tools_for_natural_build_request(tool_engine):
    conv, model, files = tool_engine
    events = [e async for e in conv.stream_user_message(
        "build a FastAPI app")]
    assert model.seen_stream_tools, "streamed chat must receive tool definitions"
    names = [t["function"]["name"] for t in model.seen_stream_tools]
    assert "create_project" in names
    done = [e for e in events if e["type"] == "done"][0]
    assert done["reply"] == "Created the project."
    assert done["tool_events"][0]["tool"] == "create_project"
    assert files.list_projects()


@pytest.mark.asyncio
async def test_stream_ordinary_chat_still_streams_with_tools(tool_engine):
    conv, model, _ = tool_engine
    model.stream_chat = PlainStreamModel().stream_chat
    plain = PlainStreamModel()
    conv.model = plain
    events = [e async for e in conv.stream_user_message("hello there")]
    deltas = [e["delta"] for e in events if e["type"] == "delta"]
    assert deltas == ["Hel", "lo"]
    assert plain.seen_stream_tools
    done = [e for e in events if e["type"] == "done"][0]
    assert done["reply"] == "Hello"
    assert done["telemetry"]["prompt_tokens"] == 2
    assert done["telemetry"]["model"] == "DeepSeek-V4.1-Flash"


@pytest.mark.asyncio
async def test_stream_telemetry_uses_fallback_model_and_usage(tmp_ws):
    db = Database()
    memory = MemoryStore(db)
    model = SlowStreamModel()
    conv = ConversationEngine(db, AgentConfig(), Personality(db), memory,
                              Retriever(db, memory), model)
    events = [e async for e in conv.stream_user_message("hello")]
    done = [e for e in events if e["type"] == "done"][0]
    assert done["telemetry"]["model"] == "GLM-5.3-Flash"
    assert done["telemetry"]["model_role"] == "fallback"
    assert done["telemetry"]["total_tokens"] == 6
    db.close()


@pytest.mark.asyncio
async def test_stream_rechecks_emergency_stop(tmp_ws):
    db = Database()
    memory = MemoryStore(db)

    class StoppingModel:
        async def stream_chat(self, messages, **kwargs):
            yield {"delta": "Hel"}
            db.set_setting("emergency_stop", "1")
            yield {"delta": "lo"}
            yield {"finish": "stop"}

        async def chat(self, messages, **kwargs):
            raise AssertionError("stream should not fall back after stop")

    conv = ConversationEngine(db, AgentConfig(), Personality(db), memory,
                              Retriever(db, memory), StoppingModel())
    events = [e async for e in conv.stream_user_message("hello")]
    assert any(e["type"] == "error" and "emergency stop" in e["error"]
               for e in events)
    assert not any(e["type"] == "done" for e in events)
    rows = db.query("SELECT role FROM messages")
    assert [r["role"] for r in rows] == ["user"]
    db.close()


def test_messages_fts_updates_on_edit(tmp_path):
    db = Database(tmp_path / "t.db")
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
    db.execute(
        "INSERT INTO messages(id, conversation_id, role, content, created_at) "
        "VALUES(1,'c1','user','old uniquephrase','2026-01-01')")
    db.execute("UPDATE messages SET content = 'new otherphrase' WHERE id = 1")
    assert db.query(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'uniquephrase'") == []
    assert db.query(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'otherphrase'")
    db.close()


def test_v4_database_rebuilds_stale_message_fts(tmp_path):
    path = tmp_path / "old.db"
    db = Database(path)
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
    db.execute(
        "INSERT INTO messages(id, conversation_id, role, content, created_at) "
        "VALUES(1,'c1','user','fresh tokenxyz','2026-01-01')")
    db.close()
    conn = sqlite3.connect(str(path))
    conn.execute("DROP TRIGGER IF EXISTS messages_au")
    conn.execute("UPDATE messages SET content = 'edited newphrase' WHERE id = 1")
    conn.execute("UPDATE meta SET value = '4' WHERE key = 'schema_version'")
    conn.commit()
    # Pre-v5 index still matches the original text after the content edit.
    stale = conn.execute(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'tokenxyz'"
    ).fetchall()
    conn.close()
    assert stale
    upgraded = Database(path)
    assert upgraded.schema_version() == 5
    assert upgraded.query(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'tokenxyz'") == []
    assert upgraded.query(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'newphrase'")
    upgraded.close()


def test_zip_import_counts_actual_decompressed_bytes(mgr_tmp, monkeypatch):
    mgr = mgr_tmp
    payload = b"A" * 5000
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", payload)
    raw = bytearray(buf.getvalue())
    raw[22:26] = (100).to_bytes(4, "little")
    cd = raw.find(b"PK\x01\x02")
    raw[cd + 24:cd + 28] = (100).to_bytes(4, "little")

    real_open = zipfile.ZipFile.open

    def lying_open(self, name, mode="r", pwd=None, *, force_zip64=False):
        fh = real_open(self, name, mode, pwd, force_zip64=force_zip64)
        data = payload

        class Reader:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fh.close()
                return False

            def read(self, n=-1):
                nonlocal data
                if n is None or n < 0:
                    out, data = data, b""
                    return out
                out, data = data[:n], data[n:]
                return out

            def close(self):
                fh.close()

        return Reader()

    monkeypatch.setattr(zipfile.ZipFile, "open", lying_open)
    monkeypatch.setattr(files_mod, "MAX_ZIP_UNCOMPRESSED", 1000)
    with pytest.raises(FileError, match="uncompressed size exceeds"):
        mgr.import_zip(bytes(raw))


@pytest.fixture()
def mgr_tmp(tmp_path):
    return FileManager(tmp_path / "files")


def test_stale_lock_inode_reuse_does_not_delete_fresh_lock(tmp_path, monkeypatch):
    store = SecretStore(tmp_path / "config" / "secrets.json")
    store.secrets_path.parent.mkdir(parents=True)
    lock = store.secrets_path.with_name("secrets.json.lock")
    lock.write_text("stale")
    old = time.time() - 60
    os.utime(lock, (old, old))
    real_rename = os.rename
    raced = {"done": False}

    def racing_rename(src, dst):
        if not raced["done"]:
            raced["done"] = True
            Path(src).unlink()
            Path(src).write_text("fresh-lock")
            store.secrets_path.write_text(json.dumps(
                {"dashboard_token_hash": "ab" * 32,
                 "dashboard_token_salt": "00" * 16}))
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", racing_rename)
    with pytest.raises(RuntimeError, match="already exists"):
        store.ensure_dashboard_token()
    assert lock.read_text() == "fresh-lock"


def test_command_classifier_url_split_uses_keyword_maxsplit():
    from nova.command_classifier import classify_declared
    result = classify_declared(["curl", "https://example.com/path?x=1"])
    assert result.violation is None
    source = Path("nova/command_classifier.py").read_text(encoding="utf-8")
    assert "maxsplit=1" in source
