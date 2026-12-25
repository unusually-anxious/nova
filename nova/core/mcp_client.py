"""Minimal MCP stdio client and registry bridge.

Speaks JSON-RPC 2.0 over a spawned server process (stdin/stdout), performs the
MCP initialize handshake, lists tools and forwards calls. Remote tools are
registered into the tool registry as non-idempotent, sensitive-by-default
entries, and revoking removes them — all execution still passes the boundary.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from nova.core.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2024-11-05"


class McpError(RuntimeError):
    pass


class McpClient:
    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._server_info: dict | None = None

    async def start(self, command: str, args: list[str] | None = None,
                    env: dict[str, str] | None = None) -> dict:
        self._proc = await asyncio.create_subprocess_exec(
            command, *(args or []),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        result = await self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "nova", "version": "1.0.0"},
        })
        self._server_info = result.get("serverInfo")
        await self._notify("notifications/initialized", {})
        return self._server_info or {}

    async def close(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None

    async def list_tools(self) -> list[dict]:
        result = await self._request("tools/list", {})
        return [dict(t) for t in result.get("tools", [])]

    async def call_tool(self, name: str, arguments: dict) -> Any:
        result = await self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            content = result.get("content") or []
            text = content[0].get("text") if content else "MCP tool error"
            raise McpError(str(text))
        return result

    # -- framing ---------------------------------------------------------------

    async def _request(self, method: str, params: dict) -> dict:
        self._next_id += 1
        request_id = self._next_id
        await self._send({"jsonrpc": "2.0", "id": request_id, "method": method,
                          "params": params})
        while True:
            message = await self._read_message()
            if message.get("id") == request_id:
                if "error" in message:
                    raise McpError(f"{method} failed: {message['error']}")
                return message.get("result", {})

    async def _notify(self, method: str, params: dict) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _send(self, message: dict) -> None:
        if not self._proc or self._proc.stdin is None:
            raise McpError("MCP server process is not running")
        data = json.dumps(message) + "\n"
        self._proc.stdin.write(data.encode("utf-8"))
        await self._proc.stdin.drain()

    async def _read_message(self) -> dict:
        if not self._proc or self._proc.stdout is None:
            raise McpError("MCP server process is not running")
        line = await self._proc.stdout.readline()
        if not line:
            stderr = b""
            if self._proc.stderr is not None:
                stderr = self._proc.stderr._buffer  # type: ignore[attr-defined]
            raise McpError(f"MCP server closed the connection {stderr!r}")
        try:
            return json.loads(line.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise McpError(f"invalid JSON from MCP server: {exc}") from exc


class McpBridge:
    """Connects MCP servers to the tool registry; remote tools are revocable."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._clients: dict[str, McpClient] = {}

    async def connect(self, server_name: str, command: str,
                      args: list[str] | None = None) -> list[dict]:
        client = McpClient()
        await client.start(command, args)
        self._clients[server_name] = client
        registered = []
        for tool in await client.list_tools():
            name = f"mcp_{server_name}_{tool['name']}"
            spec = ToolSpec(
                name=name,
                description=str(tool.get("description", "")),
                handler=self._make_handler(server_name, tool["name"]),
                risk_class="sensitive",      # remote tools start locked down
                idempotent=False,
                metadata={"source": f"mcp:{server_name}"},
            )
            self.registry.register(spec)
            registered.append({"name": name, "description": spec.description})
        return registered

    def disconnect(self, server_name: str) -> None:
        client = self._clients.pop(server_name, None)
        if client is None:
            raise McpError(f"server {server_name!r} is not connected")
        self._drop_server_tools(server_name)

        async def _close():
            await client.close()
        asyncio.get_running_loop().create_task(_close())
        self.registry._audit("user", "mcp_disconnected", server_name)

    def _drop_server_tools(self, server_name: str) -> None:
        registry = self.registry
        for name in [t["name"] for t in registry.list_tools()
                     if t["source"] == f"mcp:{server_name}"]:
            registry._tools.pop(name, None)
            registry.db.execute("DELETE FROM tool_permissions WHERE tool_name = ?", (name,))

    def _make_handler(self, server_name: str, remote_name: str):
        async def handler(**kwargs) -> Any:
            client = self._clients.get(server_name)
            if client is None:
                raise McpError(f"server {server_name!r} disconnected")
            result = await client.call_tool(remote_name, kwargs)
            content = result.get("content") or []
            return {"content": content, "isError": False}
        return handler
