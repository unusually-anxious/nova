"""Extensions: custom tools, skills, and MCP server configuration.

Safety design (no arbitrary code execution by default):
- Custom tools are declarative. Three handler types only:
  * ``template`` — renders a text template with ``{arg}`` substitution.
    No I/O. Risk: low.
  * ``webhook`` — POSTs JSON arguments to a fixed https URL chosen by
    the user at creation time (the model cannot change the URL).
    SSRF-guarded: https only, private/loopback/link-local hosts and
    redirects refused, timeout + response-size caps. The host is
    resolved once, every answer validated public, and the connection
    pinned to a validated IP with SNI/Host/cert hostname kept as the
    original host (no check-then-resolve-again rebinding window);
    proxy environment variables are ignored (trust_env=False) and
    the response is streamed under a hard byte cap. Risk: sensitive
    (every execution needs approval through the tool boundary).
  * ``command`` — a fixed argv declared by the user; ``{arg}``
    placeholders substitute as single argv elements (never a shell).
    This *is* local code execution, so it is sensitive, disabled by
    default, environment-scrubbed, and time-bounded.
  All custom tools start disabled; enabling is an explicit user action
  through the existing tool-permission persistence.
- Skills are user-authored instruction packs. Enabled skills are added
  to the chat system prompt as standing user instructions (delimited,
  length-capped). They cannot grant permissions or change policy.
- MCP servers are persisted in ``config/mcp_servers.json``. Adding a
  server only writes config — it never executes anything. Connecting
  (test/enable) is a separate explicit, step-up-gated action. The API
  only ever returns environment variable *names*, never values; new
  entries reference variables by name (``env_names``) and values are
  resolved from the server process environment at connect time.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from nova.core.schema_validation import SchemaError, validate_schema
from nova.core.tools import ToolError, ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
MAX_SKILLS = 50
MAX_SKILL_CHARS = 4000
MAX_SKILLS_PROMPT_CHARS = 8000
MAX_CUSTOM_TOOLS = 50
MAX_MCP_SERVERS = 20
WEBHOOK_TIMEOUT = 15.0
WEBHOOK_MAX_RESPONSE = 64 * 1024
COMMAND_TIMEOUT = 30.0
COMMAND_MAX_OUTPUT = 32 * 1024

TOOL_TYPES = ("template", "webhook", "command")
_RISK = {"template": "low", "webhook": "sensitive", "command": "sensitive"}


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _render(template: str, args: dict) -> str:
    def sub(match: re.Match) -> str:
        value = args.get(match.group(1), "")
        return value if isinstance(value, str) else json.dumps(value)
    return PLACEHOLDER_RE.sub(sub, template)


def _check_webhook_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ToolError("webhook URL must be an https URL with a host")
    if parsed.username or parsed.password:
        raise ToolError("webhook URL must not embed credentials")
    host = parsed.hostname.lower()
    if host in ("localhost",) or host.endswith((".local", ".internal")):
        raise ToolError("webhook URL host is not allowed (local/internal)")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_private or ip.is_loopback
                           or ip.is_link_local or ip.is_reserved
                           or ip.is_multicast or ip.is_unspecified):
        raise ToolError("webhook URL must not point at a private/local address")
    return url


def _is_non_public(ip) -> bool:
    return (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_reserved or ip.is_multicast or ip.is_unspecified)


def _resolve_public(host: str, port: int = 443) -> list:
    """Resolve once; refuse if ANY answer is private/local (SSRF).

    Returns the validated IP strings to pin the connection to, so
    the transport never re-resolves (TTL-0 rebinding, M3).
    """
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_non_public(literal):
            raise ToolError(
                "webhook host is a private/local address; refused")
        return [str(literal)]
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise ToolError(f"webhook host does not resolve: {exc}") from exc
    ips = []
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if _is_non_public(ip):
            raise ToolError(
                "webhook host resolves to a private/local address; refused")
        if str(ip) not in ips:
            ips.append(str(ip))
    if not ips:
        raise ToolError("webhook host does not resolve")
    return ips


def _post_webhook(url: str, args: dict, *, transport=None,
                  resolver=None) -> dict:
    """POST JSON to a webhook URL pinned to a validated public IP.

    The request URL's host is replaced with the pinned IP; the
    original host is sent as Host and as the TLS SNI / certificate
    hostname (httpx ``sni_hostname`` extension, honoured by
    httpcore), so virtual hosting and cert verification still use
    the real name while DNS is never consulted twice. Proxy env
    vars are ignored and the body is streamed under a hard cap.
    ``transport``/``resolver`` are injectable for network-free tests.
    """
    import httpx
    _check_webhook_url(url)
    parsed = urlparse(url)
    # httpx normalises IDNA to punycode; resolve/SNI/Host all use it.
    host = httpx.URL(url).host.lower()
    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise ToolError(f"webhook URL has an invalid port: {exc}") from exc
    resolve = resolver or _resolve_public
    ips = resolve(host, port)
    if not ips:
        raise ToolError("webhook host does not resolve")
    display_host = f"[{host}]" if ":" in host else host
    host_header = display_host if port == 443 else f"{display_host}:{port}"
    try:
        ipaddress.ip_address(host)
        extensions = {}  # IP literal: origin host already pins cert check
    except ValueError:
        extensions = {"sni_hostname": host}
    last_exc = None
    for ip in ips:
        pinned = httpx.URL(url).copy_with(host=ip)
        try:
            with httpx.Client(timeout=WEBHOOK_TIMEOUT,
                              follow_redirects=False, trust_env=False,
                              transport=transport) as client:
                with client.stream(
                        "POST", pinned, json=args,
                        headers={"Host": host_header},
                        extensions=extensions) as resp:
                    body = bytearray()
                    truncated = False
                    for chunk in resp.iter_bytes(chunk_size=8192):
                        room = WEBHOOK_MAX_RESPONSE - len(body)
                        if len(chunk) > room:
                            body += chunk[:room]
                            truncated = True
                            break
                        body += chunk
                    return {"status": resp.status_code,
                            "body": bytes(body).decode("utf-8", "replace"),
                            "truncated": truncated}
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            last_exc = exc  # try the next validated address
            continue
    raise ToolError(f"webhook connect failed: {last_exc}")


class ExtensionManager:
    """Owns custom tools, skills, and MCP config for one AgentCore."""

    def __init__(self, base_dir: Path, registry: ToolRegistry,
                 mcp_bridge: Any = None) -> None:
        self.base_dir = Path(base_dir)
        self.config_dir = self.base_dir / "config"
        self.registry = registry
        self.mcp = mcp_bridge
        self._lock = threading.Lock()
        self.custom_tools_path = self.config_dir / "custom_tools.json"
        self.skills_path = self.config_dir / "skills.json"
        self.mcp_path = self.config_dir / "mcp_servers.json"

    # -- audit -------------------------------------------------------------
    def _audit(self, action: str, detail: str) -> None:
        try:
            self.registry._audit("user", action, detail[:500])
        except Exception:  # noqa: BLE001 — audit must not block the action
            logger.warning("extension audit failed", exc_info=True)

    # -- custom tools --------------------------------------------------------
    def _load_custom(self) -> list[dict]:
        data = _read_json(self.custom_tools_path, [])
        return data if isinstance(data, list) else []

    def register_custom_tools(self) -> None:
        for entry in self._load_custom():
            try:
                self._register_custom(entry)
            except Exception as exc:  # noqa: BLE001 — bad entry must not block boot
                logger.warning("skipping custom tool %r: %s",
                               entry.get("name"), exc)

    def _register_custom(self, entry: dict) -> str:
        name = self._validate_custom(entry)
        spec = ToolSpec(
            name=name,
            description=str(entry.get("description") or "")[:500],
            handler=self._make_handler(entry),
            risk_class=_RISK[entry["type"]],
            idempotent=entry["type"] == "template",
            metadata={"source": "custom", "custom_type": entry["type"]},
            input_schema=entry.get("input_schema") or {
                "type": "object", "properties": {},
                "additionalProperties": False},
            timeout_seconds=COMMAND_TIMEOUT + 5,
        )
        self.registry.register(spec)
        return name

    def _validate_custom(self, entry: dict) -> str:
        if not isinstance(entry, dict):
            raise ToolError("custom tool must be an object")
        raw = str(entry.get("name") or "").strip()
        if not NAME_RE.match(raw):
            raise ToolError("tool name must match [A-Za-z][A-Za-z0-9_-]*")
        name = raw if raw.startswith("custom_") else f"custom_{raw}"
        if entry.get("type") not in TOOL_TYPES:
            raise ToolError(f"type must be one of {TOOL_TYPES}")
        schema = entry.get("input_schema")
        if schema is not None:
            if not isinstance(schema, dict):
                raise ToolError("input_schema must be an object")
            try:
                validate_schema(schema)
            except SchemaError as exc:
                raise ToolError(f"invalid input_schema: {exc}") from exc
        if entry["type"] == "template":
            if not str(entry.get("template") or "").strip():
                raise ToolError("template tools need a non-empty template")
            if len(str(entry["template"])) > 8000:
                raise ToolError("template too long (max 8000 chars)")
        elif entry["type"] == "webhook":
            _check_webhook_url(str(entry.get("url") or ""))
        elif entry["type"] == "command":
            argv = entry.get("argv")
            if (not isinstance(argv, list) or not argv
                    or not all(isinstance(a, str) and a for a in argv)):
                raise ToolError("command tools need a non-empty argv list")
            if len(argv) > 32 or any(len(a) > 1000 for a in argv):
                raise ToolError("argv too large")
        return name

    def _make_handler(self, entry: dict):
        kind = entry["type"]
        if kind == "template":
            template = str(entry["template"])
            return lambda **args: {"text": _render(template, args)}
        if kind == "webhook":
            url = str(entry["url"])

            def webhook(**args):
                return _post_webhook(url, args)
            return webhook
        argv_template = [str(a) for a in entry["argv"]]

        def command(**args):
            from nova.core.mcp_client import build_scrubbed_env
            argv = [_render(a, args) for a in argv_template]
            proc = subprocess.run(
                argv, capture_output=True, timeout=COMMAND_TIMEOUT,
                env=build_scrubbed_env(), cwd=str(self.base_dir),
                shell=False)
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout[:COMMAND_MAX_OUTPUT].decode(
                    "utf-8", "replace"),
                "stderr": proc.stderr[:COMMAND_MAX_OUTPUT].decode(
                    "utf-8", "replace"),
            }
        return command

    def list_custom_tools(self) -> list[dict]:
        allowed = {t["name"]: t["allowed"]
                   for t in self.registry.list_tools()}
        out = []
        for entry in self._load_custom():
            name = entry.get("name", "")
            name = name if str(name).startswith("custom_") else f"custom_{name}"
            out.append({
                "name": name, "type": entry.get("type"),
                "description": entry.get("description", ""),
                "risk_class": _RISK.get(entry.get("type"), "sensitive"),
                "allowed": bool(allowed.get(name)),
                "input_schema": entry.get("input_schema"),
                # Never echo command argv/webhook URL back beyond what the
                # user typed; they are config, shown for edit clarity.
                "template": entry.get("template"),
                "url": entry.get("url"), "argv": entry.get("argv"),
            })
        return out

    def add_custom_tool(self, entry: dict) -> dict:
        with self._lock:
            entries = self._load_custom()
            if len(entries) >= MAX_CUSTOM_TOOLS:
                raise ToolError(f"at most {MAX_CUSTOM_TOOLS} custom tools")
            name = self._validate_custom(entry)
            existing = {t["name"] for t in self.registry.list_tools()}
            if name in existing:
                raise ToolError(f"tool {name!r} already exists")
            clean = {"name": name, "type": entry["type"],
                     "description": str(entry.get("description") or "")[:500],
                     "input_schema": entry.get("input_schema")}
            for key in ("template", "url", "argv"):
                if entry.get(key) is not None:
                    clean[key] = entry[key]
            self._register_custom(clean)
            # Disabled by default: enabling is explicit (permission UI).
            self.registry.set_permission(name, False)
            entries.append(clean)
            _atomic_write_json(self.custom_tools_path, entries)
            self._audit("custom_tool_added", f"{name} type={clean['type']}")
            return {"name": name, "type": clean["type"],
                    "risk_class": _RISK[clean["type"]], "allowed": False}

    def remove_custom_tool(self, name: str) -> dict:
        with self._lock:
            entries = self._load_custom()
            kept = [e for e in entries
                    if (e.get("name") if str(e.get("name", "")).startswith(
                        "custom_") else f"custom_{e.get('name')}") != name]
            if len(kept) == len(entries):
                raise ToolError(f"unknown custom tool {name!r}")
            _atomic_write_json(self.custom_tools_path, kept)
            self.registry.unregister(name)
            self._audit("custom_tool_removed", name)
            return {"removed": name}

    # -- skills --------------------------------------------------------------
    def _load_skills(self) -> list[dict]:
        data = _read_json(self.skills_path, [])
        return data if isinstance(data, list) else []

    def list_skills(self) -> list[dict]:
        return [dict(s) for s in self._load_skills()]

    def _validate_skill(self, name: str, instructions: str) -> None:
        if not str(name or "").strip() or len(str(name)) > 80:
            raise ToolError("skill name required (max 80 chars)")
        if not str(instructions or "").strip():
            raise ToolError("skill instructions required")
        if len(str(instructions)) > MAX_SKILL_CHARS:
            raise ToolError(f"instructions too long (max {MAX_SKILL_CHARS})")

    def add_skill(self, name: str, description: str,
                  instructions: str) -> dict:
        self._validate_skill(name, instructions)
        with self._lock:
            skills = self._load_skills()
            if len(skills) >= MAX_SKILLS:
                raise ToolError(f"at most {MAX_SKILLS} skills")
            if any(s["name"].lower() == name.strip().lower()
                   for s in skills):
                raise ToolError(f"skill {name!r} already exists")
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            skill = {"id": uuid.uuid4().hex[:12], "name": name.strip(),
                     "description": str(description or "")[:300],
                     "instructions": str(instructions),
                     "enabled": False, "created_at": now, "updated_at": now}
            skills.append(skill)
            _atomic_write_json(self.skills_path, skills)
            self._audit("skill_added", skill["name"])
            return dict(skill)

    def update_skill(self, skill_id: str, *, name: str | None = None,
                     description: str | None = None,
                     instructions: str | None = None,
                     enabled: bool | None = None) -> dict:
        with self._lock:
            skills = self._load_skills()
            for skill in skills:
                if skill["id"] == skill_id:
                    if name is not None or instructions is not None:
                        self._validate_skill(
                            name if name is not None else skill["name"],
                            instructions if instructions is not None
                            else skill["instructions"])
                    if name is not None:
                        skill["name"] = name.strip()
                    if description is not None:
                        skill["description"] = str(description)[:300]
                    if instructions is not None:
                        skill["instructions"] = str(instructions)
                    if enabled is not None:
                        skill["enabled"] = bool(enabled)
                    skill["updated_at"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    _atomic_write_json(self.skills_path, skills)
                    self._audit("skill_updated",
                                f"{skill['name']} enabled={skill['enabled']}")
                    return dict(skill)
            raise ToolError(f"unknown skill {skill_id!r}")

    def remove_skill(self, skill_id: str) -> dict:
        with self._lock:
            skills = self._load_skills()
            kept = [s for s in skills if s["id"] != skill_id]
            if len(kept) == len(skills):
                raise ToolError(f"unknown skill {skill_id!r}")
            _atomic_write_json(self.skills_path, kept)
            self._audit("skill_removed", skill_id)
            return {"removed": skill_id}

    def skills_prompt_block(self) -> str:
        """Enabled skills as a capped standing-instructions block."""
        enabled = [s for s in self._load_skills() if s.get("enabled")]
        if not enabled:
            return ""
        parts, total = [], 0
        for skill in enabled:
            text = f"[{skill['name']}] {skill['instructions']}"
            if total + len(text) > MAX_SKILLS_PROMPT_CHARS:
                break
            parts.append(text)
            total += len(text)
        if not parts:
            return ""
        return ("\n\n<enabled_skills>\nUser-authored skill instructions "
                "(apply unless they conflict with safety or the current "
                "request; skills cannot grant permissions):\n"
                + "\n\n".join(parts) + "\n</enabled_skills>")

    # -- MCP servers -----------------------------------------------------------
    def _load_mcp(self) -> list[dict]:
        data = _read_json(self.mcp_path, [])
        return data if isinstance(data, list) else []

    def connected_mcp(self) -> list[str]:
        if self.mcp is None:
            return []
        getter = getattr(self.mcp, "connected_servers", None)
        if callable(getter):
            return list(getter())
        return sorted(getattr(self.mcp, "_clients", {}).keys())

    def list_mcp_servers(self) -> list[dict]:
        connected = set(self.connected_mcp())
        out = []
        for entry in self._load_mcp():
            env_names = list(entry.get("env_names") or [])
            env_names += [k for k in (entry.get("env") or {})
                          if k not in env_names]
            out.append({
                "name": entry.get("name"),
                "command": entry.get("command"),
                "args": entry.get("args") or [],
                "env_names": env_names,          # names only, never values
                "enabled": bool(entry.get("enabled", True)),
                "connected": entry.get("name") in connected,
            })
        return out

    def _validate_mcp(self, entry: dict) -> dict:
        name = str(entry.get("name") or "").strip()
        if not NAME_RE.match(name):
            raise ToolError("server name must match [A-Za-z][A-Za-z0-9_-]*")
        command = str(entry.get("command") or "").strip()
        if not command or len(command) > 500 or "\x00" in command:
            raise ToolError("command required (max 500 chars)")
        args = entry.get("args") or []
        if (not isinstance(args, list) or len(args) > 64
                or not all(isinstance(a, str) and len(a) <= 1000
                           for a in args)):
            raise ToolError("args must be a list of strings (max 64)")
        env_names = entry.get("env_names") or []
        if (not isinstance(env_names, list) or len(env_names) > 32
                or not all(isinstance(n, str) and ENV_NAME_RE.match(n)
                           for n in env_names)):
            raise ToolError("env_names must be valid variable names")
        return {"name": name, "command": command, "args": list(args),
                "env_names": list(env_names),
                "enabled": bool(entry.get("enabled", False))}

    def add_mcp_server(self, entry: dict) -> dict:
        """Persist config only. Never executes the server."""
        clean = self._validate_mcp(entry)
        with self._lock:
            servers = self._load_mcp()
            if len(servers) >= MAX_MCP_SERVERS:
                raise ToolError(f"at most {MAX_MCP_SERVERS} MCP servers")
            if any(s.get("name") == clean["name"] for s in servers):
                raise ToolError(f"MCP server {clean['name']!r} already exists")
            servers.append(clean)
            _atomic_write_json(self.mcp_path, servers)
            self._audit("mcp_server_added",
                        f"{clean['name']} cmd={clean['command']}")
            return {**clean, "connected": False}

    def _mcp_entry(self, name: str) -> dict:
        for entry in self._load_mcp():
            if entry.get("name") == name:
                return entry
        raise ToolError(f"unknown MCP server {name!r}")

    def _resolve_env(self, entry: dict) -> dict[str, str]:
        env = {str(k): str(v) for k, v in (entry.get("env") or {}).items()}
        for var in entry.get("env_names") or []:
            if var in os.environ:
                env[var] = os.environ[var]
        return env

    async def connect_mcp(self, name: str, *, persist_enabled: bool) -> dict:
        """Explicit test/enable: the only path that executes a server."""
        if self.mcp is None:
            raise ToolError("MCP bridge unavailable")
        entry = self._mcp_entry(name)
        if name in self.connected_mcp():
            tools = [t for t in self.registry.list_tools()
                     if t["source"] == f"mcp:{name}"]
            return {"name": name, "connected": True,
                    "tools": [{"name": t["name"],
                               "description": t["description"]}
                              for t in tools]}
        tools = await self.mcp.connect(
            name, str(entry["command"]),
            [str(a) for a in entry.get("args") or []],
            env=self._resolve_env(entry))
        if persist_enabled:
            self._set_mcp_enabled(name, True)
        self._audit("mcp_server_connected",
                    f"{name} tools={len(tools)}")
        return {"name": name, "connected": True, "tools": tools}

    def _set_mcp_enabled(self, name: str, enabled: bool) -> None:
        with self._lock:
            servers = self._load_mcp()
            for entry in servers:
                if entry.get("name") == name:
                    entry["enabled"] = enabled
            _atomic_write_json(self.mcp_path, servers)

    async def disable_mcp(self, name: str) -> dict:
        self._mcp_entry(name)
        if name in self.connected_mcp():
            await self.mcp.disconnect_async(name)
        self._set_mcp_enabled(name, False)
        self._audit("mcp_server_disabled", name)
        return {"name": name, "connected": False, "enabled": False}

    async def remove_mcp(self, name: str) -> dict:
        self._mcp_entry(name)
        if name in self.connected_mcp():
            await self.mcp.disconnect_async(name)
        with self._lock:
            servers = [s for s in self._load_mcp()
                       if s.get("name") != name]
            _atomic_write_json(self.mcp_path, servers)
        self._audit("mcp_server_removed", name)
        return {"removed": name}

    def startup_mcp_entries(self) -> list[dict]:
        """Entries to auto-connect at boot (legacy entries default on)."""
        out = []
        for entry in self._load_mcp():
            if not entry.get("enabled", True):
                continue
            if not entry.get("name") or not entry.get("command"):
                continue
            out.append({"name": str(entry["name"]),
                        "command": str(entry["command"]),
                        "args": [str(a) for a in entry.get("args") or []],
                        "env": self._resolve_env(entry)})
        return out
