"""Minimal MCP stdio client and registry bridge.

Speaks JSON-RPC 2.0 over a spawned server process (stdin/stdout), performs the
MCP initialize handshake, lists tools and forwards calls. Remote tools are
registered into the tool registry as non-idempotent, sensitive-by-default
entries with their declared input schema, and revoking removes them — all
execution still passes the boundary.

Trust model: an MCP server is fully trusted local code running as the OS user
(it can read files the user can read). The mitigations here are about not
handing it secrets it was never given: the child environment is built from a
small allowlist plus variables explicitly configured for that server, never
inherited wholesale, so e.g. ``NOVA_API_KEY`` does not leak into servers.
Only connect servers you would run yourself.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

from nova.core.schema_validation import SchemaError, validate_schema
from nova.core.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2024-11-05"
DEFAULT_TIMEOUT = 30.0
MAX_DESCRIPTION_CHARS = 500
MAX_SCHEMA_BYTES = 16_384
MAX_LINE_BYTES = 8 * 1024 * 1024  # hard cap per JSON-RPC line (B5)
MAX_TOOLS = 1000
MAX_TOOL_PAGES = 20
MAX_SERVER_REQUEST_TASKS = 16
SEND_TIMEOUT = 10.0
_STDERR_TAIL_LINES = 100

# Tool/server names end up in the dashboard DOM and in registry keys; keep them
# to a charset that is inert in HTML/JS/SQL contexts (stored-XSS defense).
NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Environment variables a child server may inherit. Everything else — notably
# NOVA_API_KEY and any *_KEY / *_TOKEN / *_SECRET — is withheld unless the
# operator explicitly passes it for that server via the ``env`` parameter.
_ENV_ALLOWLIST = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR")
_ENV_ALLOWLIST_WINDOWS = ("SystemRoot", "windir", "COMSPEC", "PATHEXT")
_SECRET_ENV_RE = re.compile(r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?$")


class McpError(RuntimeError):
    pass


def build_scrubbed_env(explicit: dict[str, str] | None = None) -> dict[str, str]:
    """Child environment: allowlisted parent vars + explicitly configured vars.

    Explicit vars are the operator's deliberate choice for this server and are
    passed through even if their names look secret-shaped; inherited vars are
    limited to the allowlist and secret-shaped names are stripped regardless.
    """
    env: dict[str, str] = {}
    allowlist = _ENV_ALLOWLIST + (_ENV_ALLOWLIST_WINDOWS if os.name == "nt" else ())
    for key in allowlist:
        value = os.environ.get(key)
        if value is not None and not _SECRET_ENV_RE.search(key.upper()):
            env[key] = value
    for key, value in (explicit or {}).items():
        if not isinstance(key, str) or not key or "=" in key or "\x00" in key:
            raise McpError(f"invalid environment variable name: {key!r}")
        env[key] = str(value)
    return env


def _valid_name(name: Any) -> bool:
    return isinstance(name, str) and bool(NAME_RE.match(name)) and len(name) <= 128


class McpClient:
    """One MCP server subprocess with multiplexed, time-bounded requests."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._server_info: dict | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._write_lock = asyncio.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._closed = False
        self._server_tasks: set[asyncio.Task] = set()
        self._stdout_buffer = bytearray()
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self, command: str, args: list[str] | None = None,
                    env: dict[str, str] | None = None,
                    timeout: float | None = None,
                    cwd: str | Path | None = None) -> dict:
        """Spawn the server and run the initialize handshake.

        ``env`` is merged over a scrubbed allowlist environment (see
        :func:`build_scrubbed_env`); the parent environment is never inherited
        wholesale. ``cwd`` defaults to the current directory — the server is
        trusted local code either way, so point it at a dedicated directory if
        the server should not wander the project tree. ``timeout`` bounds the
        handshake and becomes the default per-request timeout.
        """
        if self._proc is not None:
            raise McpError("MCP client already started")
        if not isinstance(command, str) or not command:
            raise McpError("MCP command must be a non-empty string")
        argv = [str(a) for a in (args or [])]
        if cwd is not None and not Path(cwd).is_dir():
            raise McpError(f"MCP cwd is not a directory: {cwd}")
        if timeout is not None:
            self.timeout = timeout
        self._loop = asyncio.get_running_loop()
        self._closed = False
        try:
            self._proc = await asyncio.create_subprocess_exec(
                command, *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=build_scrubbed_env(env), limit=MAX_LINE_BYTES,
                cwd=str(cwd) if cwd is not None else None,
            )
        except OSError as exc:
            raise McpError(f"failed to start MCP server {command!r}: {exc}") from exc
        self._reader_task = asyncio.create_task(self._reader())
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        try:
            result = await self._request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "nova", "version": "1.1.0"},
            }, timeout=self.timeout)
            self._server_info = result.get("serverInfo")
            await self._notify("notifications/initialized", {})
        except BaseException:
            await self.close()
            raise
        return self._server_info or {}

    async def close(self) -> None:
        """Idempotent shutdown: fail pending requests, terminate, then kill."""
        if self._closed:
            return
        self._closed = True
        proc, self._proc = self._proc, None
        self._fail_all_pending(McpError("MCP client closed"))
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:  # noqa: BLE001 - best-effort shutdown
                    pass
            if proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except Exception:  # noqa: BLE001 - timeout or foreign/closed loop
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5)
                    except Exception:  # noqa: BLE001
                        pass
        for task in list(self._server_tasks):
            task.cancel()
        self._server_tasks.clear()
        running = self._running_loop()
        current = asyncio.current_task() if running is not None else None
        # Let reader/stderr see EOF and close their pipes naturally first;
        # cancelling immediately leaves the subprocess transport to be
        # garbage-collected against a possibly-closed loop (unraisable
        # 'Event loop is closed' warnings).
        drain = [t for t in (self._reader_task, self._stderr_task)
                 if t is not None and t is not current
                 and t.get_loop() is running]
        if drain:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*drain, return_exceptions=True), timeout=2)
            except Exception:  # noqa: BLE001 - fall through to cancellation
                pass
        for task in (self._reader_task, self._stderr_task):
            if task is None or task is current:
                continue
            if task.get_loop() is not running:
                # Bound to another (possibly closed) loop; cannot await it here.
                loop = task.get_loop()
                if not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(task.cancel)
                    except RuntimeError:
                        pass  # loop closed between check and call
                continue
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._reader_task = None
        self._stderr_task = None

    def _running_loop(self) -> asyncio.AbstractEventLoop | None:
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            return None

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_tail)

    async def list_tools(self, timeout: float | None = None) -> list[dict]:
        """Follow tools/list pagination, capped at MAX_TOOLS (documented)."""
        tools: list[dict] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(MAX_TOOL_PAGES):
            params = {"cursor": cursor} if cursor else {}
            result = await self._request("tools/list", params, timeout=timeout)
            page = result.get("tools", [])
            if not isinstance(page, list):
                raise McpError("MCP tools/list returned a non-list 'tools'")
            tools.extend(dict(t) for t in page if isinstance(t, dict))
            if len(tools) >= MAX_TOOLS:
                logger.warning("MCP tools/list capped at %d tools", MAX_TOOLS)
                return tools[:MAX_TOOLS]
            cursor = result.get("nextCursor")
            if not cursor:
                return tools
            if not isinstance(cursor, str) or len(cursor) > 500 \
                    or cursor in seen_cursors:
                raise McpError("MCP tools/list returned an invalid cursor")
            seen_cursors.add(cursor)
        logger.warning("MCP tools/list pagination capped at %d pages",
                       MAX_TOOL_PAGES)
        return tools[:MAX_TOOLS]

    async def call_tool(self, name: str, arguments: dict,
                        timeout: float | None = None,
                        cancellation_token: Any = None) -> Any:
        result = await self._request(
            "tools/call", {"name": name, "arguments": arguments},
            timeout=timeout, cancellation_token=cancellation_token)
        if result.get("isError"):
            content = result.get("content") or []
            text = content[0].get("text") if content and isinstance(content[0], dict) \
                else "MCP tool error"
            raise McpError(str(text)[:1000])
        return result

    # -- framing ---------------------------------------------------------------

    async def _request(self, method: str, params: dict,
                       timeout: float | None = None,
                       cancellation_token: Any = None) -> dict:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if self._closed or self._proc is None:
            raise McpError("MCP server process is not running")
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id,
                              "method": method, "params": params})
            deadline = asyncio.get_running_loop().time() + (
                self.timeout if timeout is None else timeout)
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise McpError(
                        f"MCP request {method} timed out"
                        + (f"; server stderr tail: {self.stderr_tail[-500:]}"
                           if self._stderr_tail else ""))
                # Poll in slices so cooperative cancellation is observed even
                # while the server never replies.
                slice_timeout = min(remaining, 0.05) \
                    if cancellation_token is not None else remaining
                try:
                    return await asyncio.wait_for(
                        asyncio.shield(future), timeout=slice_timeout)
                except asyncio.TimeoutError:
                    if cancellation_token is not None:
                        cancellation_token.raise_if_cancelled()
                    continue
        finally:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()

    async def _notify(self, method: str, params: dict) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _send(self, message: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise McpError("MCP server process is not running")
        data = (json.dumps(message) + "\n").encode("utf-8")
        try:
            await asyncio.wait_for(self._write_lock.acquire(),
                                   timeout=SEND_TIMEOUT)
        except asyncio.TimeoutError as exc:
            raise McpError("MCP send timed out waiting for write lock") from exc
        try:
            proc.stdin.write(data)
            await asyncio.wait_for(proc.stdin.drain(), timeout=SEND_TIMEOUT)
        except asyncio.TimeoutError as exc:
            # A wedged pipe must not hold the lock/connection forever.
            self._fail_all_pending(McpError("MCP send timed out"))
            raise McpError("MCP send timed out") from exc
        except (ConnectionError, BrokenPipeError, RuntimeError) as exc:
            raise McpError(f"MCP server connection lost: {exc}") from exc
        finally:
            self._write_lock.release()

    async def _readline_chunked(self, stream) -> bytes:
        """Read one line in chunks up to MAX_LINE_BYTES (no 64KiB limit)."""
        while True:
            idx = self._stdout_buffer.find(b"\n")
            if idx >= 0:
                line = bytes(self._stdout_buffer[:idx + 1])
                del self._stdout_buffer[:idx + 1]
                return line
            if len(self._stdout_buffer) > MAX_LINE_BYTES:
                raise McpError(
                    f"MCP message exceeds {MAX_LINE_BYTES} bytes; closing")
            chunk = await stream.read(65_536)
            if not chunk:
                line = bytes(self._stdout_buffer)
                self._stdout_buffer.clear()
                return line
            self._stdout_buffer.extend(chunk)

    async def _reader(self) -> None:
        """Route responses to pending futures by id; ignore notifications."""
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            while True:
                line = await self._readline_chunked(proc.stdout)
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    # A stray banner/garbage line must not kill in-flight calls.
                    logger.warning("ignoring non-JSON line from MCP server: %r",
                                   line[:200])
                    continue
                if not isinstance(message, dict):
                    logger.warning("ignoring non-object MCP message: %r", message)
                    continue
                if "method" in message and "id" in message:
                    # Server-initiated request: we support none of them.
                    if len(self._server_tasks) >= MAX_SERVER_REQUEST_TASKS:
                        logger.warning("dropping excess MCP server request")
                        continue
                    task = asyncio.create_task(self._send({
                        "jsonrpc": "2.0", "id": message["id"],
                        "error": {"code": -32601,
                                  "message": "method not supported by client"}}))
                    self._server_tasks.add(task)
                    task.add_done_callback(self._server_tasks.discard)
                    continue
                if "id" not in message:
                    logger.debug("MCP notification: %s", message.get("method"))
                    continue
                future = self._pending.pop(message["id"], None)
                if future is None or future.done():
                    logger.debug("MCP response for unknown id %r", message["id"])
                    continue
                if "error" in message:
                    future.set_exception(McpError(
                        f"MCP request failed: {str(message['error'])[:500]}"))
                else:
                    result = message.get("result", {})
                    future.set_result(result if isinstance(result, dict) else {})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reader must fail pending, not hang
            logger.warning("MCP reader failed: %s", exc)
        finally:
            tail = self.stderr_tail[-500:]
            self._fail_all_pending(McpError(
                "MCP server closed the connection"
                + (f"; stderr tail: {tail}" if tail else "")))

    async def _drain_stderr(self) -> None:
        """Continuously drain stderr into a bounded tail (no pipe deadlock)."""
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            buffer = bytearray()
            while True:
                chunk = await proc.stderr.read(8192)
                if not chunk:
                    return
                buffer.extend(chunk)
                if len(buffer) > 65_536:  # discard flood without newline
                    del buffer[:-1024]
                while b"\n" in buffer:
                    idx = buffer.find(b"\n")
                    line = bytes(buffer[:idx + 1]); del buffer[:idx + 1]
                    self._stderr_tail.append(
                        line.decode("utf-8", errors="replace").rstrip()[:500])
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - draining is best-effort
            return

    def _fail_all_pending(self, error: McpError) -> None:
        pending, self._pending = self._pending, {}
        for future in pending.values():
            if future.done():
                continue
            loop = future.get_loop()
            if loop is self._running_loop():
                future.set_exception(error)
            elif not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(
                        lambda f=future: None if f.done()
                        else f.set_exception(error))
                except RuntimeError:
                    pass  # loop closed between check and call


_RESTRICTIVE_SCHEMA = {"type": "object", "additionalProperties": False}


def _sanitize_schema(tool: dict) -> dict:
    """Fail closed: missing/oversized/invalid schema -> no-arg-only schema.

    Never permissive: a tool whose declared schema cannot be trusted may
    only be called with {} until the server declares a valid schema.
    """
    schema = tool.get("inputSchema")
    if not isinstance(schema, dict):
        logger.warning("MCP tool %r has no inputSchema; restricting to {}",
                       tool.get("name"))
        return dict(_RESTRICTIVE_SCHEMA)
    try:
        if len(json.dumps(schema)) > MAX_SCHEMA_BYTES:
            logger.warning("MCP tool %r inputSchema too large; restricting",
                           tool.get("name"))
            return dict(_RESTRICTIVE_SCHEMA)
        validate_schema(schema)
    except (TypeError, ValueError, SchemaError) as exc:
        logger.warning("MCP tool %r inputSchema invalid (%s); restricting",
                       tool.get("name"), exc)
        return dict(_RESTRICTIVE_SCHEMA)
    return copy.deepcopy(schema)


def _make_spec(**kwargs: Any) -> ToolSpec:
    """Build a ToolSpec, passing input_schema when the field exists."""
    schema = kwargs.pop("input_schema", None)
    field_names = {f.name for f in dataclasses.fields(ToolSpec)}
    if "input_schema" in field_names:
        kwargs["input_schema"] = schema
    elif schema is not None:
        kwargs.setdefault("metadata", {})["input_schema"] = schema
    return ToolSpec(**kwargs)


class McpBridge:
    """Connects MCP servers to the tool registry; remote tools are revocable."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._clients: dict[str, McpClient] = {}
        self._connecting: set[str] = set()

    async def connect(self, server_name: str, command: str,
                      args: list[str] | None = None,
                      env: dict[str, str] | None = None,
                      timeout: float = DEFAULT_TIMEOUT,
                      cwd: str | Path | None = None) -> list[dict]:
        """Connect transactionally: any failure leaves nothing registered.

        Server and tool names must match ``^[A-Za-z0-9_-]+$`` (invalid remote
        tools are skipped and logged, never registered). A name colliding with
        an already-registered tool is skipped, so a server cannot shadow a
        builtin or another server's tool and inherit its permission. Every
        newly registered MCP tool's permission is reset to denied, so
        reconnecting a changed server never inherits a prior grant.
        """
        if not _valid_name(server_name):
            raise McpError(f"invalid MCP server name: {server_name!r}")
        if server_name in self._clients or server_name in self._connecting:
            raise McpError(f"MCP server {server_name!r} is already connected; "
                           "disconnect it first")
        self._connecting.add(server_name)
        client = McpClient(timeout=timeout)
        registered: list[str] = []
        try:
            await client.start(command, args, env=env, timeout=timeout, cwd=cwd)
            tools = await client.list_tools()
            self._clients[server_name] = client
            existing = {t["name"] for t in self.registry.list_tools()}
            seen: set[str] = set()
            result: list[dict] = []
            for tool in tools:
                remote_name = tool.get("name")
                if not _valid_name(remote_name):
                    logger.warning("skipping MCP tool with invalid name %r "
                                   "from server %r", remote_name, server_name)
                    continue
                name = f"mcp_{server_name}_{remote_name}"
                if name in seen:
                    logger.warning("skipping duplicate MCP tool %r", name)
                    continue
                seen.add(name)
                if name in existing:
                    logger.warning("skipping MCP tool %r: name already "
                                   "registered (collision)", name)
                    continue
                description = " ".join(
                    re.sub(r"[\x00-\x1f\x7f]+", " ",
                           str(tool.get("description", ""))).split()
                )[:MAX_DESCRIPTION_CHARS]
                try:
                    spec = _make_spec(
                        name=name,
                        description=description,
                        handler=self._make_handler(server_name, remote_name),
                        risk_class="sensitive",      # remote tools start locked down
                        idempotent=False,
                        metadata={"source": f"mcp:{server_name}"},
                        input_schema=_sanitize_schema(tool),
                    )
                    self.registry.register(spec)
                    registered.append(name)
                    # Reset to denied explicitly: a reconnected/changed server must
                    # not inherit a permission granted to a previous incarnation.
                    self.registry.set_permission(name, False)
                    result.append({"name": name, "description": description})
                except Exception as exc:  # per-tool isolation (B5)
                    logger.warning('skipping MCP tool %r: %s', name, exc)
                    if name in registered:
                        registered.remove(name); self._unregister(name)
                    continue
            return result
        except BaseException:
            self._clients.pop(server_name, None)
            for name in registered:
                self._unregister(name)
            await client.close()
            raise
        finally:
            self._connecting.discard(server_name)

    def connected_servers(self) -> list[str]:
        return sorted(self._clients.keys())

    def disconnect(self, server_name: str) -> None:
        """Remove the server's tools and close it; works with or without a
        running event loop."""
        client = self._clients.pop(server_name, None)
        if client is None:
            raise McpError(f"server {server_name!r} is not connected")
        self._drop_server_tools(server_name)
        audit = getattr(self.registry, "_audit", None)
        if callable(audit):
            try:
                audit("user", "mcp_disconnected", server_name)
            except Exception:  # noqa: BLE001 - audit must not block disconnect
                logger.warning("failed to audit MCP disconnect", exc_info=True)
        self._close_client(client)

    async def disconnect_async(self, server_name: str) -> None:
        client = self._clients.pop(server_name, None)
        if client is None:
            raise McpError(f"server {server_name!r} is not connected")
        self._drop_server_tools(server_name)
        await client.close()

    def _close_client(self, client: McpClient) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        client_loop = client._loop
        if running is not None:
            if client_loop is None or client_loop is running:
                running.create_task(client.close())
            elif not client_loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(
                        client.close(), client_loop)
                except RuntimeError:
                    # Loop closed between check and call; close inline
                    # on this loop instead of leaking the client.
                    running.create_task(client.close())
            else:
                running.create_task(client.close())
        elif client_loop is not None and not client_loop.is_closed():
            # The loop that owns the subprocess exists but isn't running:
            # drive the close on it so the transport is reaped properly.
            client_loop.run_until_complete(client.close())
        else:
            asyncio.run(client.close())

    def _unregister(self, name: str) -> None:
        unregister = getattr(self.registry, "unregister", None)
        if callable(unregister):
            unregister(name)
            return
        # Fallback until ToolRegistry.unregister lands.
        self.registry._tools.pop(name, None)  # noqa: SLF001
        self.registry.db.execute(
            "DELETE FROM tool_permissions WHERE tool_name = ?", (name,))

    def _drop_server_tools(self, server_name: str) -> None:
        for entry in list(self.registry.list_tools()):
            if entry.get("source") == f"mcp:{server_name}":
                self._unregister(entry["name"])

    def _make_handler(self, server_name: str, remote_name: str):
        async def handler(cancellation_token: Any = None, **kwargs: Any) -> Any:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            client = self._clients.get(server_name)
            if client is None:
                raise McpError(f"server {server_name!r} disconnected")
            # Args were already schema-validated by the registry boundary.
            result = await client.call_tool(
                remote_name, kwargs, cancellation_token=cancellation_token)
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            content = result.get("content") or []
            return {"content": content, "isError": False}
        return handler
