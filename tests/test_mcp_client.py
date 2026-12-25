"""End-to-end MCP test over a real subprocess speaking the stdio protocol."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path

import pytest

from nova.config import AgentConfig
from nova.core.mcp_client import McpBridge, McpClient, McpError
from nova.core.tools import ApprovalRequired
from nova.core.tools import ToolRegistry
from nova.db import Database

SERVER_SCRIPT = textwrap.dedent("""
import json, sys

def send(msg):
    sys.stdout.write(json.dumps(msg) + "\\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method", "")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req["id"], "result": {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "test-mcp", "version": "0.1.0"}}})
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{
            "name": "echo",
            "description": "Echo the input text",
            "inputSchema": {"type": "object",
                            "properties": {"text": {"type": "string"}}}}]}})
    elif method == "tools/call":
        args = req["params"]["arguments"]
        send({"jsonrpc": "2.0", "id": req["id"], "result": {
            "content": [{"type": "text", "text": "echo: " + args.get("text", "")}],
            "isError": False}})
    else:
        send({"jsonrpc": "2.0", "id": req.get("id"), "error":
              {"code": -32601, "message": "unknown method"}})
""")


@pytest.fixture()
def server_script(tmp_path: Path) -> str:
    path = tmp_path / "mcp_server.py"
    path.write_text(SERVER_SCRIPT)
    return str(path)


@pytest.fixture()
def registry(tmp_ws):
    db = Database()
    reg = ToolRegistry(AgentConfig(), db)
    reg.register_builtins()
    yield reg, db
    db.close()


@pytest.mark.asyncio
class TestMcpClient:
    async def test_initialize_handshake(self, server_script):
        client = McpClient()
        info = await client.start(sys.executable, [server_script])
        assert info["name"] == "test-mcp"
        await client.close()

    async def test_list_and_call_tool(self, server_script):
        client = McpClient()
        await client.start(sys.executable, [server_script])
        tools = await client.list_tools()
        assert tools[0]["name"] == "echo"
        result = await client.call_tool("echo", {"text": "hello"})
        assert result["content"][0]["text"] == "echo: hello"
        await client.close()

    async def test_unknown_method_raises(self, server_script):
        client = McpClient()
        await client.start(sys.executable, [server_script])
        with pytest.raises(McpError):
            await client._request("no/such/method", {})
        await client.close()


@pytest.mark.asyncio
class TestMcpBridge:
    async def test_remote_tools_registered_locked(self, server_script, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        registered = await bridge.connect("tester", sys.executable, [server_script])
        assert registered[0]["name"] == "mcp_tester_echo"
        assert registered[0]["description"] == "Echo the input text"
        listing = reg.list_tools()
        entry = next(t for t in listing if t["name"] == "mcp_tester_echo")
        assert entry["risk_class"] == "sensitive"
        assert entry["allowed"] is False
        assert entry["source"] == "mcp:tester"
        bridge.disconnect("tester")
        await asyncio.sleep(0.3)  # let the scheduled close finish

    async def test_call_through_boundary(self, server_script, registry):
        reg, _ = registry
        bridge = McpBridge(reg)
        await bridge.connect("tester", sys.executable, [server_script])
        reg.set_permission("mcp_tester_echo", True)
        # Sensitive-class tools require approval even for a direct user call.
        with pytest.raises(ApprovalRequired) as err:
            await reg.execute("user", "mcp_tester_echo", {"text": "nova"})
        result = await reg.approve_operation(err.value.op_id)
        assert result["state"] == "done"
        assert result["result"]["content"][0]["text"] == "echo: nova"
        bridge.disconnect("tester")
        await asyncio.sleep(0.3)  # let the scheduled close finish

    async def test_revoke_removes_tools(self, server_script, registry):
        reg, db = registry
        bridge = McpBridge(reg)
        await bridge.connect("tester", sys.executable, [server_script])
        assert any(t["name"] == "mcp_tester_echo" for t in reg.list_tools())
        bridge.disconnect("tester")
        await asyncio.sleep(0.3)  # let the scheduled close finish
        assert not any(t["name"] == "mcp_tester_echo" for t in reg.list_tools())
        assert db.query_one(
            "SELECT * FROM tool_permissions WHERE tool_name = 'mcp_tester_echo'"
        ) is None
