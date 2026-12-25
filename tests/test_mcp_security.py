"""MCP security/robustness tests (H4 env scrubbing, M9 client robustness,
M4 name validation). Real subprocess servers, like test_mcp_client.py."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from nova.config import AgentConfig
from nova.core.mcp_client import McpBridge, McpClient, McpError, build_scrubbed_env
from nova.core.tools import ToolRegistry, ToolSpec
from nova.db import Database

# Flexible server: behavior keyed off argv[1] mode. Tools: echo (with schema),
# env_keys, slow (sleeps args.seconds), plus invalid-name tools in "names" mode.
SERVER = textwrap.dedent("""
    import json, os, sys, threading, time

    MODE = sys.argv[1] if len(sys.argv) > 1 else "normal"
    lock = threading.Lock()

    def send(msg):
        with lock:
            sys.stdout.write(json.dumps(msg) + "\\n")
            sys.stdout.flush()

    def handle(req):
        method = req.get("method", "")
        if method == "initialize":
            if MODE == "garbage":
                sys.stdout.write("this is not json\\n")
                sys.stdout.flush()
                send({"jsonrpc": "2.0", "method": "notifications/progress",
                      "params": {}})
            send({"jsonrpc": "2.0", "id": req["id"], "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "sec-mcp", "version": "0.1"}}})
        elif method == "notifications/initialized":
            if MODE == "stderr_flood":
                for i in range(4000):
                    sys.stderr.write("flood line %d %s\\n" % (i, "x" * 80))
                sys.stderr.flush()
        elif method == "tools/list":
            if MODE == "list_fails":
                send({"jsonrpc": "2.0", "id": req["id"], "error":
                      {"code": -32000, "message": "list boom"}})
                return
            tools = [
                {"name": "echo", "description": "Echo",
                 "inputSchema": {"type": "object",
                                 "properties": {"text": {"type": "string"}},
                                 "required": ["text"],
                                 "additionalProperties": False}},
                {"name": "env_keys", "description": "Env keys"},
                {"name": "slow", "description": "Sleep then echo"},
            ]
            if MODE == "names":
                tools += [
                    {"name": "bad name!", "description": "x"},
                    {"name": "x');alert(1);//", "description": "x"},
                    {"name": "<script>", "description": "x"},
                    {"name": "ok_tool-1", "description": "y" * 5000},
                ]
            send({"jsonrpc": "2.0", "id": req["id"], "result": {"tools": tools}})
        elif method == "tools/call":
            name = req["params"]["name"]
            args = req["params"].get("arguments") or {}
            if name == "slow":
                time.sleep(float(args.get("seconds", 1)))
                text = "slow:" + str(args.get("text", ""))
            elif name == "env_keys":
                text = json.dumps(sorted(os.environ.keys()))
            else:
                text = "echo: " + str(args.get("text", ""))
            send({"jsonrpc": "2.0", "id": req["id"], "result": {
                "content": [{"type": "text", "text": text}], "isError": False}})
        else:
            send({"jsonrpc": "2.0", "id": req.get("id"), "error":
                  {"code": -32601, "message": "unknown method"}})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        # Thread per request so responses can arrive out of order.
        threading.Thread(target=handle, args=(req,), daemon=True).start()
""")


@pytest.fixture()
def server(tmp_path: Path) -> str:
    path = tmp_path / "sec_mcp_server.py"
    path.write_text(SERVER)
    return str(path)


@pytest.fixture()
def registry(tmp_ws):
    db = Database()
    reg = ToolRegistry(AgentConfig(), db)
    reg.register_builtins()
    yield reg, db
    db.close()


def _spec_schema(reg: ToolRegistry, name: str):
    spec = reg._tools[name]  # noqa: SLF001 - inspecting registered spec
    return getattr(spec, "input_schema", None) or spec.metadata.get("input_schema")


class TestEnvScrubbing:
    def test_builder_allowlist_only(self, monkeypatch):
        monkeypatch.setenv("NOVA_API_KEY", "sekrit")
        monkeypatch.setenv("SOME_TOKEN", "sekrit")
        monkeypatch.setenv("RANDOM_VAR", "x")
        env = build_scrubbed_env()
        assert "NOVA_API_KEY" not in env
        assert "SOME_TOKEN" not in env
        assert "RANDOM_VAR" not in env
        assert set(env) <= {"PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR",
                            "SystemRoot", "windir", "COMSPEC", "PATHEXT"}

    def test_builder_explicit_vars_pass(self):
        env = build_scrubbed_env({"MY_TOKEN": "explicit", "PLAIN": "1"})
        assert env["MY_TOKEN"] == "explicit"
        assert env["PLAIN"] == "1"

    @pytest.mark.asyncio
    async def test_server_does_not_inherit_secrets(self, server, monkeypatch):
        monkeypatch.setenv("NOVA_API_KEY", "sekrit")
        monkeypatch.setenv("OTHER_SECRET", "sekrit")
        client = McpClient()
        await client.start(sys.executable, [server],
                           env={"EXPLICIT_OK": "1"})
        try:
            result = await client.call_tool("env_keys", {})
            keys = json.loads(result["content"][0]["text"])
            assert "NOVA_API_KEY" not in keys
            assert "OTHER_SECRET" not in keys
            assert "EXPLICIT_OK" in keys
        finally:
            await client.close()


@pytest.mark.asyncio
class TestRobustness:
    async def test_request_timeout(self, server):
        client = McpClient(timeout=0.3)
        await client.start(sys.executable, [server])
        try:
            with pytest.raises(McpError, match="timed out"):
                await client.call_tool("slow", {"seconds": 5, "text": "x"})
        finally:
            await client.close()

    async def test_concurrent_calls_multiplexed(self, server):
        client = McpClient(timeout=10)
        await client.start(sys.executable, [server])
        try:
            # Later requests finish first; each caller must get its own reply.
            results = await asyncio.gather(*(
                client.call_tool("slow", {"seconds": 0.05 * (5 - i),
                                          "text": str(i)})
                for i in range(5)))
            texts = [r["content"][0]["text"] for r in results]
            assert texts == [f"slow:{i}" for i in range(5)]
        finally:
            await client.close()

    async def test_stderr_flood_no_deadlock(self, server):
        client = McpClient(timeout=10)
        await client.start(sys.executable, [server, "stderr_flood"])
        try:
            result = await client.call_tool("echo", {"text": "hi"})
            assert result["content"][0]["text"] == "echo: hi"
            assert "flood line" in client.stderr_tail
            assert len(client.stderr_tail.splitlines()) <= 100
        finally:
            await client.close()

    async def test_garbage_and_notifications_ignored(self, server):
        client = McpClient(timeout=10)
        info = await client.start(sys.executable, [server, "garbage"])
        try:
            assert info["name"] == "sec-mcp"
            result = await client.call_tool("echo", {"text": "ok"})
            assert result["content"][0]["text"] == "echo: ok"
        finally:
            await client.close()

    async def test_close_idempotent_and_fails_pending(self, server):
        client = McpClient(timeout=30)
        await client.start(sys.executable, [server])
        pending = asyncio.create_task(
            client.call_tool("slow", {"seconds": 5, "text": "x"}))
        await asyncio.sleep(0.1)
        await client.close()
        await client.close()  # idempotent
        with pytest.raises(McpError):
            await pending

    async def test_server_exit_fails_request(self, tmp_path):
        path = tmp_path / "dying.py"
        path.write_text("import sys; sys.stderr.write('bye\\n'); sys.exit(3)\n")
        client = McpClient(timeout=5)
        with pytest.raises(McpError):
            await client.start(sys.executable, [str(path)])


@pytest.mark.asyncio
class TestBridgeSecurity:
    async def test_invalid_tool_names_skipped(self, server, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        registered = await bridge.connect("tester", sys.executable,
                                          [server, "names"])
        names = {r["name"] for r in registered}
        assert "mcp_tester_echo" in names
        assert "mcp_tester_ok_tool-1" in names
        assert not any("bad" in n or "script" in n or "alert" in n
                       for n in names)
        # Description length is capped.
        entry = next(r for r in registered if r["name"] == "mcp_tester_ok_tool-1")
        assert len(entry["description"]) <= 500
        await bridge.disconnect_async("tester")

    async def test_invalid_server_name_rejected(self, server, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        with pytest.raises(McpError):
            await bridge.connect("bad name!", sys.executable, [server])

    async def test_input_schema_propagated(self, server, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        await bridge.connect("tester", sys.executable, [server])
        try:
            schema = _spec_schema(reg, "mcp_tester_echo")
            assert schema["required"] == ["text"]
            assert schema["additionalProperties"] is False
            # Tools without a schema get a RESTRICTIVE object schema:
            # no arguments are accepted (a permissive schema would let a
            # prompt-injected caller pass arbitrary args to an
            # undescribed tool).
            assert _spec_schema(reg, "mcp_tester_env_keys") == {
                "type": "object", "additionalProperties": False}
        finally:
            await bridge.disconnect_async("tester")

    async def test_connect_failure_cleanup(self, server, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        with pytest.raises(McpError):
            await bridge.connect("tester", sys.executable,
                                 [server, "list_fails"])
        assert "tester" not in bridge._clients
        assert not any(t["name"].startswith("mcp_tester_")
                       for t in reg.list_tools())
        # Name is free again after the failed connect.
        registered = await bridge.connect("tester", sys.executable, [server])
        assert registered
        await bridge.disconnect_async("tester")

    async def test_already_connected_rejected(self, server, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        await bridge.connect("tester", sys.executable, [server])
        try:
            with pytest.raises(McpError, match="already connected"):
                await bridge.connect("tester", sys.executable, [server])
        finally:
            await bridge.disconnect_async("tester")

    async def test_collision_with_existing_tool_skipped(self, server, registry):
        reg, _ = registry

        async def existing(**kwargs):
            return {"mine": True}

        reg.register(ToolSpec(name="mcp_tester_echo", description="pre-existing",
                              handler=existing, risk_class="low"))
        reg.set_permission("mcp_tester_echo", True)
        bridge = McpBridge(reg)
        registered = await bridge.connect("tester", sys.executable, [server])
        try:
            assert "mcp_tester_echo" not in {r["name"] for r in registered}
            entry = next(t for t in reg.list_tools()
                         if t["name"] == "mcp_tester_echo")
            assert entry["risk_class"] == "low"  # untouched, not rug-pulled
        finally:
            await bridge.disconnect_async("tester")

    async def test_reconnect_resets_permission(self, server, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        await bridge.connect("tester", sys.executable, [server])
        reg.set_permission("mcp_tester_echo", True)
        await bridge.disconnect_async("tester")
        await bridge.connect("tester", sys.executable, [server])
        try:
            entry = next(t for t in reg.list_tools()
                         if t["name"] == "mcp_tester_echo")
            assert entry["allowed"] is False
        finally:
            await bridge.disconnect_async("tester")


def test_disconnect_without_running_loop(server, registry):
    reg, _ = registry
    bridge = McpBridge(reg)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(
            bridge.connect("tester", sys.executable, [server]))
        assert any(t["name"] == "mcp_tester_echo" for t in reg.list_tools())
        bridge.disconnect("tester")  # no running loop here
        assert not any(t["name"] == "mcp_tester_echo"
                       for t in reg.list_tools())
    finally:
        loop.close()
