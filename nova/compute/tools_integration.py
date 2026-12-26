"""Register Linux Compute Backend tools through the existing ToolRegistry.

Blueprint 11.2: v1.2 adds tools *through* the v1.1 boundary, never
around it.  Handlers here are plain callables; actor checks, schema
validation, autonomy/approval gating, idempotency records, timeouts,
emergency stop and audit all stay in ``ToolRegistry.execute``.  Nothing
in this module calls a handler directly or grants approval.

Risk mapping (registry classes low|medium|sensitive):
  compute_health     low        read-only liveness/capabilities
  compute_fs_read    low        read inside the compute workspace jail
  compute_fs_write   medium     mutating
  compute_fs_delete  sensitive  destructive; always approval-gated
  compute_exec       medium     argv-only execution (no shell), classified
                                by the agent/Core policy, never free-form
  compute_shell      sensitive  free-form shell, only when explicitly
                                enabled (enable_shell=True), separately gated

The client is duck-typed: ``call(method, params, idempotency_key=None,
approval_token=None) -> dict``; it may be sync or async.  Method names
follow the blueprint Appendix C families (health.*, fs.*, proc.*); if
the concrete client uses different names, adjust ``METHODS`` -- that is
the single mapping point.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import uuid
from typing import Any, Optional

from nova.core.tools import ToolRegistry, ToolSpec

METHODS = {
    "compute_health": "health.ping",
    "compute_fs_read": "fs.read",
    "compute_fs_write": "fs.write",
    "compute_fs_delete": "fs.delete",
    "compute_exec": "proc.exec",
    "compute_shell": "shell.exec",
}

_MUTATING = {"compute_fs_write", "compute_fs_delete",
             "compute_exec", "compute_shell"}

_PATH = {"type": "string", "minLength": 1, "maxLength": 4096}
_TIMEOUT = {"type": "number", "minimum": 0.1, "maximum": 3600}

_SCHEMAS = {
    "compute_health": {
        "type": "object", "properties": {}, "additionalProperties": False},
    "compute_fs_read": {
        "type": "object",
        "properties": {"path": _PATH,
                       "max_bytes": {"type": "integer", "minimum": 1,
                                     "maximum": 10_000_000}},
        "required": ["path"], "additionalProperties": False},
    "compute_fs_write": {
        "type": "object",
        "properties": {"path": _PATH,
                       "content": {"type": "string", "maxLength": 5_000_000},
                       "append": {"type": "boolean"}},
        "required": ["path", "content"], "additionalProperties": False},
    "compute_fs_delete": {
        "type": "object",
        "properties": {"path": _PATH, "recursive": {"type": "boolean"}},
        "required": ["path"], "additionalProperties": False},
    "compute_exec": {
        "type": "object",
        "properties": {
            # argv list only -- a string command is rejected by schema
            # validation before approval or execution.
            "argv": {"type": "array", "minItems": 1, "maxItems": 256,
                     "items": {"type": "string", "maxLength": 8192}},
            "cwd": _PATH,
            "timeout_seconds": _TIMEOUT},
        "required": ["argv"], "additionalProperties": False},
    "compute_shell": {
        "type": "object",
        "properties": {"command": {"type": "string", "minLength": 1,
                                   "maxLength": 8192},
                       "cwd": _PATH,
                       "timeout_seconds": _TIMEOUT},
        "required": ["command"], "additionalProperties": False},
}

_DESCRIPTIONS = {
    "compute_health": "Check Linux compute backend health and capabilities.",
    "compute_fs_read": "Read a file inside the compute workspace.",
    "compute_fs_write": "Write a file inside the compute workspace.",
    "compute_fs_delete": "Delete a file/directory in the compute workspace (destructive).",
    "compute_exec": "Run a program in the compute backend, argv list only (no shell).",
    "compute_shell": "Run a free-form shell command in the compute backend (high risk).",
}

_RISK = {
    "compute_health": "low",
    "compute_fs_read": "low",
    "compute_fs_write": "medium",
    "compute_fs_delete": "sensitive",
    "compute_exec": "medium",
    "compute_shell": "sensitive",
}

_IDEMPOTENT = {
    "compute_health": True,
    "compute_fs_read": True,
    # Append mode is NOT idempotent; the spec flag cannot vary by args,
    # so claim the safe value (recovery must not auto-re-run an append).
    "compute_fs_write": False,
    "compute_fs_delete": True,   # deleting an absent path is a no-op outcome
    "compute_exec": False,
    "compute_shell": False,
}


def deterministic_idempotency_key(tool_name: str, params: dict) -> str:
    """Stable key from tool + canonical params (same args -> same key)."""
    blob = json.dumps({"tool": tool_name, "params": params},
                      sort_keys=True, separators=(",", ":"), default=str)
    return "compute-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _accepted_kwargs(fn: Any, wanted: dict) -> dict:
    """Filter ``wanted`` to what ``fn`` accepts (or all if **kwargs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(wanted)
    return {k: v for k, v in wanted.items() if k in params}


async def _call_client(client: Any, tool_name: str, params: dict) -> dict:
    method = METHODS[tool_name]
    clean = {k: v for k, v in params.items() if v is not None}
    wanted: dict = {}
    if tool_name in _MUTATING:
        # Deterministic keys only where replaying the identical call is
        # a no-op (overwrite write, delete).  exec/shell/append are
        # effects: a second identical intent must RE-RUN, so each call
        # gets a fresh key -- a deterministic key returned the cached
        # first result forever (stale replay).  Same-intent dedupe is
        # the registry's job (intent-scoped key), not this layer's.
        if tool_name == "compute_fs_delete" or (
                tool_name == "compute_fs_write" and not clean.get("append")):
            wanted["idempotency_key"] = deterministic_idempotency_key(
                tool_name, clean)
        else:
            wanted["idempotency_key"] = "compute-" + uuid.uuid4().hex
    timeout = clean.get("timeout_seconds")
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) \
            and timeout > 0:
        # Translate to the envelope deadline the agent enforces; the
        # param itself stays (approval tokens bind exact params, and
        # the agent also honours timeout_seconds directly).
        wanted["deadline_ms"] = int(timeout * 1000)
    # approval_token is intentionally not supplied here: approval is the
    # registry's decision, and no token reaches a plain handler.  If a
    # future Core flow mints scoped tokens, pass it through this point.
    kwargs = _accepted_kwargs(client.call, wanted)
    result = client.call(method, clean, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    if isinstance(result, dict):
        return result
    return {"result": result}


def _make_handlers(client: Any) -> dict:
    """Plain callables whose parameter names match the input schemas
    exactly (the registry binds handler(**args))."""

    async def compute_health():
        return await _call_client(client, "compute_health", {})

    async def compute_fs_read(path, max_bytes=None):
        return await _call_client(client, "compute_fs_read",
                                  {"path": path, "max_bytes": max_bytes})

    async def compute_fs_write(path, content, append=False):
        return await _call_client(client, "compute_fs_write",
                                  {"path": path, "content": content,
                                   "append": append})

    async def compute_fs_delete(path, recursive=False):
        return await _call_client(client, "compute_fs_delete",
                                  {"path": path, "recursive": recursive})

    async def compute_exec(argv, cwd=None, timeout_seconds=None):
        return await _call_client(client, "compute_exec",
                                  {"argv": list(argv), "cwd": cwd,
                                   "timeout_seconds": timeout_seconds})

    async def compute_shell(command, cwd=None, timeout_seconds=None):
        return await _call_client(client, "compute_shell",
                                  {"command": command, "cwd": cwd,
                                   "timeout_seconds": timeout_seconds})

    return {name: fn for name, fn in locals().items()
            if name in METHODS}


def register_compute_tools(registry: ToolRegistry, client: Any, *,
                           enable_shell: bool = False,
                           seed_permissions: bool = True) -> list:
    """Register compute tools on ``registry``; returns registered names.

    ``compute_shell`` is registered only with ``enable_shell=True``.
    Permissions are seeded enabled only when no permission row exists
    (mirroring register_builtins: an explicit user disable survives
    restarts); pass ``seed_permissions=False`` to register disabled.
    Seeding never bypasses approval: medium/sensitive tools still go
    through the registry autonomy gate on every execute().
    """
    if not callable(getattr(client, "call", None)):
        raise TypeError("client must provide a callable .call(method, params, ...)")
    handlers = _make_handlers(client)
    names = [name for name in METHODS
             if enable_shell or name != "compute_shell"]
    for name in names:
        registry.register(ToolSpec(
            name=name,
            description=_DESCRIPTIONS[name],
            handler=handlers[name],
            risk_class=_RISK[name],
            idempotent=_IDEMPOTENT[name],
            metadata={"source": "compute", "method": METHODS[name]},
            input_schema=_SCHEMAS[name],
            timeout_seconds=300.0 if name in ("compute_exec", "compute_shell")
            else 60.0,
        ))
        if seed_permissions:
            row = registry.db.query_one(
                "SELECT allowed FROM tool_permissions WHERE tool_name = ?",
                (name,))
            if row is None:
                registry.set_permission(name, True)
    # Remember the client so propagate_emergency_stop(registry) can reach
    # the backend as well as the registry gate.
    registry._compute_client = client  # type: ignore[attr-defined]
    return names


def propagate_emergency_stop(registry_or_client: Any,
                             client: Optional[Any] = None) -> dict:
    """Emergency-stop propagation: stop the registry gate (if given a
    registry) AND tell the compute backend to stop (client.emergency_stop
    if present).  Backend stop is best-effort and reported, never allowed
    to mask the registry stop.  Returns a status dict."""
    status = {"registry_stopped": False, "client_stopped": False,
              "client_present": False, "errors": []}
    target_client = client
    obj = registry_or_client
    if hasattr(obj, "register") and hasattr(obj, "execute"):
        # A ToolRegistry: its emergency_stop() is the Core gate.
        try:
            summary = obj.emergency_stop()
            status["registry_stopped"] = True
            if isinstance(summary, dict):
                status["registry_summary"] = summary
        except Exception as exc:  # noqa: BLE001
            status["errors"].append(f"registry: {type(exc).__name__}: {exc}")
        if target_client is None:
            target_client = getattr(obj, "_compute_client", None)
    elif target_client is None:
        target_client = obj
    if target_client is not None:
        status["client_present"] = True
        stop = getattr(target_client, "emergency_stop", None)
        if callable(stop):
            try:
                outcome = stop()
                if inspect.isawaitable(outcome):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        asyncio.run(outcome)
                    else:
                        # Scheduled is not stopped: reporting True here
                        # claimed success before propagation ran (and
                        # swallowed its failure).  Report honestly.
                        loop.create_task(outcome)
                        status["client_stop_scheduled"] = True
                        status["client_stopped"] = False
                        return status
                status["client_stopped"] = True
            except Exception as exc:  # noqa: BLE001
                status["errors"].append(f"client: {type(exc).__name__}: {exc}")
    return status


__all__ = [
    "METHODS", "register_compute_tools", "propagate_emergency_stop",
    "deterministic_idempotency_key",
]
