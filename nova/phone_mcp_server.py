"""MCP stdio server exposing the phone_* tools to external clients.

Run: ``python -m nova.phone_mcp_server --base-dir <NOVA home>``
(``--db-path`` overrides the audit DB, default ``<base-dir>/data/nova.db``;
``--base-dir`` defaults to ``$NOVA_HOME`` or the current directory).

Same gates as in-NOVA use, no bypass: the Settings toggle, an
unexpired session, the blocklist and the password/OTP refusal all
apply through :class:`nova.phone_control.PhoneControlManager`.  In
particular ``phone_session`` over MCP is always refused -- a session
is granted only through NOVA's approval queue / dashboard, so an
external client can act only inside a session Kai already approved,
and sensitive-target actions (send/pay/delete/install/settings-class)
are refused over MCP outright: per-action approval exists only in
NOVA's approval queue, so those must go through NOVA chat.

Auth: if a bridge token is configured, the server refuses to start
unless ``NOVA_PHONE_MCP_TOKEN`` in its environment equals that token
(constant-time compare).  The token is never printed.  With no token
configured the server starts but every tool call refuses at the
manager (pairing incomplete) -- set the token for real use.

Protocol: JSON-RPC 2.0, one message per line, MCP ``initialize`` /
``notifications/initialized`` / ``ping`` / ``tools/list`` /
``tools/call``; protocolVersion negotiated against the client's,
defaulting to 2024-11-05 (matching nova.core.mcp_client).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, TextIO

from nova.phone_control import (PhoneControlError, PhoneControlManager,
                                classify, phone_tool_specs)

PROTOCOL_VERSION = "2024-11-05"
_SUPPORTED_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
SERVER_INFO = {"name": "nova-phone", "version": "1.0.0"}
TOKEN_ENV = "NOVA_PHONE_MCP_TOKEN"


class PhoneMcpServer:
    def __init__(self, manager: PhoneControlManager) -> None:
        self.manager = manager
        self._specs = {s["name"]: s
                       for s in phone_tool_specs(manager, via_mcp=True)}

    # -- JSON-RPC plumbing ---------------------------------------------------

    @staticmethod
    def _result(request_id: Any, result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": code, "message": message}}

    def handle_message(self, message: Any) -> dict | None:
        """One parsed JSON-RPC message -> response dict or None
        (notifications get no response)."""
        if not isinstance(message, dict):
            return self._error(None, -32600, "invalid request")
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return self._error(request_id, -32602, "params must be an object")
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = (requested if requested in _SUPPORTED_VERSIONS
                       else PROTOCOL_VERSION)
            return self._result(request_id, {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": dict(SERVER_INFO),
            })
        if isinstance(method, str) and method.startswith("notifications/"):
            return None
        if method == "ping":
            return self._result(request_id, {})
        if method == "tools/list":
            return self._result(request_id, {"tools": [
                {"name": spec["name"],
                 "description": spec["description"],
                 "inputSchema": spec["input_schema"]}
                for spec in self._specs.values()]})
        if method == "tools/call":
            return self._tools_call(request_id, params)
        return self._error(request_id, -32601,
                           f"method not found: {method}")

    def _tools_call(self, request_id: Any, params: dict) -> dict:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        spec = self._specs.get(name) if isinstance(name, str) else None
        if spec is None:
            return self._error(request_id, -32602,
                               f"unknown tool: {name}")
        if not isinstance(arguments, dict):
            return self._error(request_id, -32602,
                               "arguments must be an object")
        # Minimal arg hygiene: only declared properties reach handlers
        # (the manager gates remain the real boundary).
        allowed = set((spec["input_schema"].get("properties") or {}))
        arguments = {k: v for k, v in arguments.items() if k in allowed}
        if classify(name.removeprefix("phone_"), arguments) == "sensitive":
            return self._result(request_id, {
                "content": [{"type": "text", "text": (
                    "sensitive phone actions need Kai's explicit "
                    "per-action approval in NOVA and cannot run over "
                    "MCP; ask Kai to do this step in NOVA chat")}],
                "isError": True})
        try:
            result = spec["handler"](**arguments)
        except PhoneControlError as exc:
            return self._result(request_id, {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True})
        except TypeError as exc:
            return self._result(request_id, {
                "content": [{"type": "text",
                             "text": f"invalid arguments: {exc}"}],
                "isError": True})
        return self._result(request_id, {
            "content": [{"type": "text",
                         "text": json.dumps(result, default=str)}],
            "structuredContent": result if isinstance(result, dict) else {},
            "isError": False})

    def serve(self, stdin: TextIO, stdout: TextIO) -> int:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                response = self._error(None, -32700, "parse error")
            else:
                response = self.handle_message(message)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()
        return 0


def build_manager(base_dir: str | Path,
                  db_path: str | Path | None = None) -> PhoneControlManager:
    from nova.db import Database

    base = Path(base_dir)
    db = Database(str(db_path) if db_path else str(base / "data" / "nova.db"))
    return PhoneControlManager(base, db)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nova.phone_mcp_server",
        description="MCP stdio server for NOVA phone control tools")
    parser.add_argument(
        "--base-dir", default=os.environ.get("NOVA_HOME") or ".",
        help="NOVA home (config/phone_control.json lives under it); "
             "default $NOVA_HOME or current directory")
    parser.add_argument("--db-path", default=None,
                        help="audit DB path (default <base-dir>/data/nova.db)")
    args = parser.parse_args(argv)
    manager = build_manager(args.base_dir, args.db_path)
    if manager.status()["token_configured"] and not manager.token_matches(
            os.environ.get(TOKEN_ENV)):
        print(f"nova-phone MCP: {TOKEN_ENV} missing or does not match "
              "the configured bridge token; refusing to start",
              file=sys.stderr)
        return 2
    return PhoneMcpServer(manager).serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
