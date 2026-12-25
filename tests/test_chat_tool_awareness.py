"""Chat tool awareness: model receives real tool definitions, tool calls
execute through the registry, results/artifacts return to chat."""
from __future__ import annotations

import json

import pytest
import pytest_asyncio

from nova.config import AgentConfig
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelError
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.core.tools import ToolRegistry
from nova.db import Database
from nova.files import FileManager, register_file_tools


def call(cid, name, args):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedModel:
    def __init__(self, script):
        self.script = script
        self.seen_tools = []
        self.seen_messages = []
        self.i = 0

    async def chat(self, messages, **kwargs):
        self.seen_tools.append(kwargs.get("tools"))
        self.seen_messages.append(messages)
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        if isinstance(step, Exception):
            raise step
        return {"content": step.get("content", ""),
                "tool_calls": step.get("tool_calls", []),
                "finish": "tool_calls" if step.get("tool_calls") else "stop",
                "usage": {}, "model": "stub-tools"}


@pytest_asyncio.fixture()
async def engine(tmp_path, tmp_ws):
    db = Database()
    config = AgentConfig()
    model_holder = {}

    def build(script):
        model = ScriptedModel(script)
        conv = ConversationEngine(db, config, Personality(db),
                                  MemoryStore(db), Retriever(db, MemoryStore(db)),
                                  model)
        registry = ToolRegistry(config, db)
        registry.register_builtins()
        files = FileManager(tmp_path / "files")
        register_file_tools(registry, files)
        conv.tool_registry = registry
        conv.file_manager = files
        model_holder["model"] = model
        return conv, model, files

    yield build
    db.close()


@pytest.mark.asyncio
async def test_capability_prompt_and_tool_definitions(engine):
    conv, model, _ = engine([{"content": "Yes — I can create files."}])
    out = await conv.handle_user_message("Can you create a file?")
    assert out["reply"].startswith("Yes")
    tools = model.seen_tools[0]
    names = [t["function"]["name"] for t in tools]
    for expected in ("create_project", "write_file", "read_file",
                     "list_files", "list_projects", "export_project"):
        assert expected in names
    system = model.seen_messages[0][0]["content"]
    assert "You DO have tool access" in system
    assert "Never claim you have no tools" in system


@pytest.mark.asyncio
async def test_create_hello_txt_via_tool_loop(engine):
    # Model needs project_id: script reads it from tool result by using a
    # placeholder replaced at runtime is complex; instead create project
    # in step 1, then the stub cannot know id. Use list/create then a
    # second turn where id is known from files registry.
    conv, model, files = engine([
        {"tool_calls": [call("c1", "create_project", {"name": "Chat Files"})]},
        {"content": "Project created."},
    ])
    out = await conv.handle_user_message("Create a project called Chat Files")
    assert out["tool_events"][0]["ok"] is True
    pid = files.list_projects()[0]["id"]
    model.script = [
        {"tool_calls": [call("c2", "write_file",
                             {"project_id": pid, "path": "hello.txt",
                              "content": "Hello from NOVA"})]},
        {"content": "Created hello.txt."},
    ]
    model.i = 0
    out = await conv.handle_user_message("Create hello.txt saying Hello from NOVA")
    assert out["reply"] == "Created hello.txt."
    assert files.read_file(pid, "hello.txt")["content"] == "Hello from NOVA"
    assert out["artifacts"][0]["name"] == "hello.txt"
    assert "download_url" in out["artifacts"][0]
    # Tool result was fed back to the model.
    roles = [m["role"] for m in model.seen_messages[-1]]
    assert "tool" in roles


@pytest.mark.asyncio
async def test_list_files_and_sensitive_approval(engine):
    conv, model, files = engine([{"content": "ok"}])
    proj = files.create_project("P")
    files.write_file(proj["id"], "a.txt", "x")
    model.script = [
        {"tool_calls": [call("c1", "list_files", {"project_id": proj["id"]})]},
        {"tool_calls": [call("c2", "delete_file",
                             {"project_id": proj["id"], "path": "a.txt"})]},
        {"content": "Deletion needs your approval in Approvals."},
    ]
    model.i = 0
    out = await conv.handle_user_message("List files then delete a.txt")
    assert out["tool_events"][0]["ok"] is True
    assert out["tool_events"][1]["approval_required"]
    # File still exists: sensitive tool did not execute without approval.
    assert files.read_file(proj["id"], "a.txt")["content"] == "x"


@pytest.mark.asyncio
async def test_provider_rejects_tools_structured_fallback(engine):
    conv, model, files = engine([
        ModelError("model x HTTP 400 (not retryable)"),
        {"content": "Sure."},
    ])
    out = await conv.handle_user_message(
        "create file hello.txt with content: fallback works")
    assert "routed this directly" in out["reply"]
    pid = files.list_projects()[0]["id"]
    assert files.read_file(pid, "hello.txt")["content"] == "fallback works"
    assert out["artifacts"][0]["name"] == "hello.txt"


@pytest.mark.asyncio
async def test_unknown_tool_rejected_gracefully(engine):
    conv, model, _ = engine([
        {"tool_calls": [call("c1", "shell_exec", {"cmd": "rm -rf /"})]},
        {"content": "That tool is not available in chat."},
    ])
    out = await conv.handle_user_message("run a shell command")
    assert out["tool_events"][0]["ok"] is False
