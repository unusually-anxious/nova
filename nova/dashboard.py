"""Localhost-only FastAPI dashboard.

Security model (v1.1, localhost auto-session added):
- On loopback only (server bound to loopback AND client connecting
  from loopback), requests without a session get an automatic local
  session: no sign-in on your own device. Set NOVA_REQUIRE_LOGIN=1 to
  re-enable token login everywhere; a non-loopback bind always
  requires token login. A request carrying proxy headers (Forwarded,
  X-Forwarded-*, Via, X-Real-IP) is treated as proxied, not direct
  loopback, and never gets an auto-session (or its step-up bypass):
  a loopback reverse proxy/tunnel would otherwise hand every remote
  visitor a signed-in session. Never proxy the dashboard without
  NOVA_REQUIRE_LOGIN=1. The only override is the explicit, dangerous
  NOVA_ALLOW_PROXIED_AUTO_SESSION=1, for a proxy only you can reach
  (or that authenticates upstream itself). Direct non-loopback binds
  can serve a configured hostname via NOVA_TRUSTED_HOSTS (comma-
  separated, no wildcards); login is still required there. Threat
  model, honestly: any other process or
  user account on the same device can reach a loopback dashboard, so
  auto-session trusts the device, not just you. Host/Origin/CSRF
  checks are retained (DNS-rebinding defense), and sensitive actions
  still require token-verified step-up confirmation.
- Login exchanges the dashboard token for a server-side session (30 min
  sliding, 12 h absolute cap). The session token is delivered ONLY via an
  HttpOnly SameSite=strict cookie — never in the JSON body (M3), so page
  script cannot read or persist it. Bearer headers are still accepted for
  API clients. Failed logins AND step-ups are rate-limited per source (M5),
  and token verification (PBKDF2) runs off the event loop under a
  concurrency cap.
- Every mutation routes through AuthorizationService.check(). Sensitive
  changes additionally require a step-up nonce bound to (session,
  method, resource, exact canonical params hash, workspace, ceiling)
  -- approval for one parameter set never authorises another (A7) --
  single-use, short-lived, capped per session, and cleared on logout /
  emergency stop (M1, M2).
- TrustedHost + Origin/Referer checks, security headers, a request body
  size cap, and no unauthenticated docs/OpenAPI (M7, M12). /api/health does
  not instantiate the core.
- Run with ``python -m nova.dashboard``; the launcher hard-binds 127.0.0.1.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime as _dt
import hashlib
import json
import ipaddress
import logging
import os
import re
import secrets
import sqlite3
import threading
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sse_starlette.sse import EventSourceResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from nova.approval_binding import (ApprovalBindingError,
                                   canonical_params_hash, validate_ceiling,
                                   validate_workspace_id)
from nova.config import AgentConfig
from nova.core.agent_core import AgentCore

# Core exception types, imported defensively so a core refactor that renames
# one degrades to the generic handlers below instead of breaking import.
try:
    from nova.core.tools import (
        ApprovalRequired,
        EmergencyStopped,
        PermissionDenied,
        ToolDisabled,
        ToolError,
        UnknownTool,
    )
except Exception:  # pragma: no cover
    class ToolError(RuntimeError):
        pass

    class UnknownTool(ToolError):
        pass

    class ToolDisabled(ToolError):
        pass

    class PermissionDenied(ToolError):
        pass

    class EmergencyStopped(ToolError):
        pass

    class ApprovalRequired(ToolError):
        def __init__(self, op_id: str = "", message: str = "") -> None:
            super().__init__(message or f"operation {op_id} requires user approval")
            self.op_id = op_id

try:
    from nova.core.memory import MemoryError as NovaMemoryError
except Exception:  # pragma: no cover
    class NovaMemoryError(ValueError):
        pass

try:
    from nova.core.model_manager import BudgetExceeded, ModelError
except Exception:  # pragma: no cover
    class ModelError(RuntimeError):
        pass

    class BudgetExceeded(ModelError):
        pass

try:
    from nova.credentials import MissingCredential as CredentialMissing
except Exception:  # pragma: no cover
    class CredentialMissing(RuntimeError):
        pass

logger = logging.getLogger(__name__)

from nova import __version__ as APP_VERSION
SESSION_TTL_S = 30 * 60
SESSION_ABSOLUTE_TTL_S = 12 * 60 * 60
STEPUP_TTL_S = 120
STEPUP_MAX_PER_SESSION = 3
LOGIN_WINDOW_S = 15 * 60
LOGIN_MAX_FAILS = 5
SSE_QUEUE_MAX = 100
SSE_RECHECK_S = 5.0
MAX_BODY_BYTES = 1_000_000
# Chat endpoints carry base64 attachments: photos are sent ORIGINAL
# and untouched (no browser resize), up to 5 x 20 MiB (nova.core.
# chat_extras MAX_ATTACHMENTS / MAX_IMAGE_BYTES; non-images stay
# 2 MiB), which base64-inflates to ~134 MiB on the wire. Chat gets a
# limit sized to exactly that advertised maximum (+ JSON overhead);
# every other endpoint keeps MAX_BODY_BYTES. This is a large but
# bounded buffer: the declared Content-Length is checked before
# reading, and chunks are joined once (no quadratic copying).
MAX_CHAT_BODY_BYTES = 140 * 1024 * 1024


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _allowed_hosts() -> list:
    """Trusted hosts. TestClient hosts are trusted only when
    NOVA_ALLOW_TEST_HOSTS=1 (set by tests/conftest.py); a production
    deployment must not accept Host: testserver/testclient.

    NOVA_TRUSTED_HOSTS adds exact hostnames/IPs (comma-separated) so a
    direct non-loopback bind can serve a browser at all; token login
    is still required for non-loopback clients/binds, so this never
    enables auto-session. Wildcards and malformed entries are ignored
    (fail closed): a "*" would defeat the DNS-rebinding defense."""
    hosts = ["localhost", "127.0.0.1", "[::1]", "::1"]
    if _env_flag("NOVA_ALLOW_TEST_HOSTS"):
        hosts += ["testserver", "testclient"]
    for entry in os.environ.get("NOVA_TRUSTED_HOSTS", "").split(","):
        host = entry.strip().lower()
        if not host or host in hosts:
            continue
        if "*" in host or "/" in host or any(c.isspace() for c in host):
            continue
        hosts.append(host)
    return hosts


ALLOWED_HOSTS = _allowed_hosts()

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _utcnow() -> float:
    return _dt.datetime.now(_dt.timezone.utc).timestamp()


def _utcnow_dt() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _utcnow_iso() -> str:
    return _utcnow_dt().isoformat(timespec="seconds")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _parse_ts(value: Any) -> _dt.datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed


def _mask_actor(actor: Any) -> str:
    """Never expose a full session hash in audit/activity output (L6)."""
    text = str(actor or "?")
    if _HEX64.match(text):
        return f"session:{text[:8]}"
    return text


def _normalize_resource(resource: str) -> str:
    """Canonical step-up resource: 'settings', 'memories/5/delete', ...

    Accepts '/api/settings', 'api/settings' or 'settings' interchangeably so
    the frontend can bind a nonce to the exact API path it is about to call.
    """
    text = str(resource or "").strip().split("?", 1)[0].strip("/")
    if text.startswith("api/"):
        text = text[4:]
    return text.strip("/")


class AuthorizationService:
    """The only path from an HTTP handler to protected state."""

    # Legacy abstract names, kept so classify() stays meaningful for callers
    # that use them; concrete resources are matched by pattern below.
    SENSITIVE = {
        ("PATCH", "settings"), ("PATCH", "personality"), ("PATCH", "tools"),
        ("POST", "emergency_stop"), ("POST", "emergency_stop_clear"),
        ("DELETE", "memories_bulk"), ("POST", "memories_export"),
        ("POST", "operations_approve"), ("POST", "operations_resolve"),
        ("POST", "operations_decline"), ("POST", "proposals_decide"),
        ("POST", "goals_approve"), ("POST", "goals_plan"),
        ("POST", "preferences_feedback_explicit"),
        ("POST", "curiosity_generate"), ("POST", "autonomy_cycle"),
        ("POST", "consolidate"), ("POST", "contradictions_resolve"),
        ("PATCH", "memory_correct"), ("DELETE", "memory_delete"),
        ("POST", "memory_supersede"),
    }

    def __init__(self, db) -> None:
        self.db = db
        # nonce -> {session_hash, method, resource, expires}
        self._stepup: dict[str, dict[str, Any]] = {}

    @staticmethod
    def classify(method: str, resource: str) -> str:
        method = method.upper()
        r = _normalize_resource(resource)
        if (method, r) in AuthorizationService.SENSITIVE:
            return "sensitive"
        parts = r.split("/") if r else []
        sensitive = False
        if method == "PATCH" and r in ("settings", "personality", "personality/traits"):
            sensitive = True
        elif r in ("settings/api-key", "settings/api-key/test",
                   "settings/api-key/clear",
                   "settings/phone-control",
                   "settings/phone-control/stop") \
                and method in ("PUT", "POST", "DELETE"):
            sensitive = True  # secret/endpoint + phone-control changes
        elif method == "PATCH" and parts[:1] == ["tools"]:
            sensitive = True
        elif method == "PATCH" and parts[:1] == ["memories"] and len(parts) == 2:
            sensitive = True  # memory correct
        elif method == "DELETE" and parts[:1] == ["memories"]:
            sensitive = True  # single delete and bulk purge
        elif method == "POST" and r in (
            "security/emergency-stop", "security/emergency-stop/clear",
            "emergency-stop", "emergency-stop/clear", "memories/export",
            "autonomy/run-cycle", "consolidate", "curiosity/generate",
        ):
            sensitive = True
        elif method == "POST" and len(parts) == 3 and parts[0] == "operations" \
                and parts[2] in ("approve", "decline", "resolve"):
            sensitive = True
        elif method == "POST" and r in (
                "operations/approve-batch", "operations/session-approvals",
                "operations/session-approvals/revoke"):
            sensitive = True  # batch/session approval grants
        elif method == "POST" and len(parts) == 3 and parts[0] == "proposals" \
                and parts[2] == "decide":
            sensitive = True  # trait proposals change personality
        elif method == "POST" and len(parts) == 3 and parts[0] == "goals" \
                and parts[2] in ("approve", "approve-plan", "plan", "replan"):
            sensitive = True  # plan = model spend + task creation (B7)
        elif method == "POST" and len(parts) == 3 and parts[0] == "tasks" \
                and parts[2] == "retry":
            sensitive = True
        elif method == "POST" and len(parts) == 3 and parts[0] == "memories" \
                and parts[2] == "supersede":
            sensitive = True
        elif method == "POST" and len(parts) == 4 and parts[:2] == ["memories", "contradictions"] \
                and parts[3] == "resolve":
            sensitive = True
        if sensitive:
            return "sensitive"
        if method in ("POST", "PATCH", "PUT", "DELETE"):
            return "write"
        return "read"

    # -- step-up nonces (M1: bound, single-use, capped, revocable) -----------

    def _prune_stepups(self) -> None:
        now = _utcnow()
        expired = [n for n, rec in self._stepup.items() if rec["expires"] < now]
        for nonce in expired:
            del self._stepup[nonce]

    def grant_stepup(self, session_hash: str, method: str, resource: str,
                     params: dict | None = None,
                     workspace_id: str = "default",
                     ceiling: float | None = None) -> dict:
        """Mint a step-up nonce bound to exact params/workspace/ceiling.

        ``params`` is required ({} for bodyless actions): there is no
        unbound step-up (A7).
        """
        if not isinstance(params, dict):
            raise HTTPException(
                400, "step-up requires exact params ({} if bodyless); "
                     "unbound step-up is refused")
        try:
            params_hash = canonical_params_hash(params)
            workspace_id = validate_workspace_id(workspace_id)
            ceiling = validate_ceiling(ceiling)
        except ApprovalBindingError as exc:
            raise HTTPException(400, str(exc)) from None
        self._prune_stepups()
        mine = [n for n, rec in self._stepup.items()
                if rec["session_hash"] == session_hash]
        # Cap outstanding nonces per session; evict oldest first. Dicts keep
        # insertion order, so `mine` is oldest-first.
        while len(mine) >= STEPUP_MAX_PER_SESSION:
            del self._stepup[mine.pop(0)]
        nonce = secrets.token_urlsafe(24)
        self._stepup[nonce] = {
            "session_hash": session_hash,
            "method": method.upper(),
            "resource": _normalize_resource(resource),
            "params_hash": params_hash,
            "workspace_id": workspace_id,
            "ceiling": ceiling,
            "expires": _utcnow() + STEPUP_TTL_S,
        }
        return {"nonce": nonce, "expires_in_s": STEPUP_TTL_S,
                "method": method.upper(),
                "resource": _normalize_resource(resource),
                "params_hash": params_hash, "workspace_id": workspace_id,
                "ceiling": ceiling}

    def consume_stepup(self, nonce: str | None, session_hash: str,
                       method: str, resource: str,
                       params: dict | None = None,
                       workspace_id: str = "default",
                       ceiling_value: float | None = None) -> bool:
        """Single-use, bound to session/method/resource/params/
        workspace/ceiling.  Cross-parameter use is rejected."""
        if not nonce or not isinstance(params, dict):
            return False
        record = self._stepup.pop(nonce, None)  # single-use even if invalid
        if record is None or record["expires"] < _utcnow():
            return False
        try:
            params_hash = canonical_params_hash(params)
            workspace_id = validate_workspace_id(workspace_id)
        except ApprovalBindingError:
            return False
        if record.get("params_hash") != params_hash:
            return False
        if record.get("workspace_id") != workspace_id:
            return False
        ceiling = record.get("ceiling")
        if ceiling is not None:
            if ceiling_value is None:
                return False
            try:
                actual = validate_ceiling(ceiling_value, "ceiling_value")
            except ApprovalBindingError:
                return False
            if actual is None or actual > ceiling:
                return False
        return (
            record["session_hash"] == session_hash
            and record["method"] == method.upper()
            and record["resource"] == _normalize_resource(resource)
        )

    def clear_stepups(self, session_hash: str | None = None) -> None:
        if session_hash is None:
            self._stepup.clear()
        else:
            self._stepup = {
                n: rec for n, rec in self._stepup.items()
                if rec["session_hash"] != session_hash
            }

    def check(self, method: str, resource: str, actor: dict,
              stepup_nonce: str | None = None, *,
              force_sensitive: bool = False,
              params: dict | None = None,
              workspace_id: str = "default",
              ceiling_value: float | None = None) -> None:
        """Sensitive checks require ``params`` = the exact request
        parameters (body fields as sent, {} if bodyless).  A handler
        that forgets params fails closed, never silently unbound."""
        level = self.classify(method, resource)
        if force_sensitive and level != "read":
            level = "sensitive"
        if level == "read":
            return
        if level == "sensitive" and actor.get("auto_session"):
            # Loopback auto-session (Kai's own device): no token re-entry
            # popup. The action is still audited; CSRF/Origin checks and
            # the loopback-only auto-session boundary remain. Non-loopback,
            # proxied (proxy headers), and NOVA_REQUIRE_LOGIN=1 sessions
            # never carry auto_session, so they keep full step-up.
            self.audit(actor.get("session_hash", "?"),
                       f"{method.upper()} {_normalize_resource(resource)}",
                       "authorized_loopback_auto_session")
            return
        if level == "sensitive":
            if not self.consume_stepup(
                stepup_nonce, actor.get("session_hash", ""), method,
                resource, params=params, workspace_id=workspace_id,
                ceiling_value=ceiling_value
            ):
                raise HTTPException(
                    status_code=403,
                    detail="This change requires fresh authentication "
                           "bound to these exact parameters. Re-enter "
                           "your dashboard token first (step-up).",
                )
        self.audit(actor.get("session_hash", "?"),
                   f"{method.upper()} {_normalize_resource(resource)}", "authorized")

    def audit(self, actor: str, action: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) VALUES(?,?,?,?)",
            (_mask_actor(actor), action, detail, _utcnow_iso()),
        )


def _stepup(request: Request) -> str | None:
    return request.headers.get("x-nova-stepup")


def _params(body) -> dict:
    """Exact request parameters as sent (for step-up binding, A7).

    exclude_unset: fields the client omitted (defaults) are not part
    of the approved parameter set, matching what the UI binds.
    """
    if body is None:
        return {}
    return body.model_dump(exclude_unset=True)


def _source(request: Request) -> str:
    return request.client.host if request.client else "unknown"


class AgentState:
    """Process-singleton holding the core and per-process security state."""

    def __init__(self) -> None:
        self.core: AgentCore | None = None
        self.auth: AuthorizationService | None = None
        # Per-source auth failure buckets shared by login and step-up (M5):
        # one source locking itself out must not lock out the owner elsewhere,
        # and a success clears that source's bucket.
        self._auth_fails: dict[tuple[str, str], deque[float]] = {}
        self._auth_lock = threading.Lock()
        self._lifespan_refs = 0
        self._core_lock = asyncio.Lock()
        self._verify_sem: asyncio.Semaphore | None = None
        self._verify_loop: asyncio.AbstractEventLoop | None = None

    async def core_instance(self) -> AgentCore:
        async with self._core_lock:
            if self.core is None:
                core = AgentCore()
                try:
                    await core.startup()
                except BaseException:
                    # Never leak a partially-started core (background
                    # tasks / MCP subprocesses / open DB) on failure.
                    try:
                        await core.shutdown()
                    except Exception:  # noqa: BLE001
                        logger.exception(
                            "core shutdown after failed startup failed")
                    raise
                self.core = core
                self.auth = AuthorizationService(core.db)
            return self.core

    # -- rate limiting (B2: atomic reserve, separate buckets) --------------
    # Login and step-up have separate buckets so step-up failures cannot
    # lock out login. An attempt is RESERVED under a lock before PBKDF2
    # verification, so a parallel burst cannot exceed the cap. Attempts
    # made while limited are not recorded, so lockout is bounded by the
    # window from the last recorded failure (no indefinite extension).

    def _bucket_locked(self, kind: str, source: str) -> deque:
        now = _utcnow()
        bucket = self._auth_fails.setdefault((kind, source), deque())
        while bucket and now - bucket[0] > LOGIN_WINDOW_S:
            bucket.popleft()
        if len(self._auth_fails) > 1000:
            for key in [k for k, v in self._auth_fails.items() if not v]:
                del self._auth_fails[key]
        return bucket

    def try_reserve_auth_attempt(self, kind: str, source: str):
        """Atomically reserve one verification slot; None if limited."""
        with self._auth_lock:
            bucket = self._bucket_locked(kind, source)
            if len(bucket) >= LOGIN_MAX_FAILS:
                return None
            stamp = _utcnow()
            bucket.append(stamp)
            return stamp

    def auth_attempt_succeeded(self, kind: str, source: str, stamp) -> None:
        # A verified token proves the owner; clear that bucket's failures.
        with self._auth_lock:
            self._auth_fails.pop((kind, source), None)

    def rate_limited(self, source: str, kind: str = "login") -> bool:
        with self._auth_lock:
            return len(self._bucket_locked(kind, source)) >= LOGIN_MAX_FAILS

    def record_auth_fail(self, source: str, kind: str = "login") -> None:
        with self._auth_lock:
            self._bucket_locked(kind, source).append(_utcnow())

    def clear_auth_fails(self, source: str, kind: str = "login") -> None:
        with self._auth_lock:
            self._auth_fails.pop((kind, source), None)

    def login_rate_limited(self, source: str = "unknown") -> bool:
        return self.rate_limited(source, "login")

    def record_login_fail(self, source: str = "unknown") -> None:
        self.record_auth_fail(source, "login")

    # -- token verification off the event loop, concurrency-capped (M5) ------

    async def verify_token(self, token: str) -> bool:
        loop = asyncio.get_running_loop()
        if self._verify_sem is None or self._verify_loop is not loop:
            self._verify_sem = asyncio.Semaphore(2)
            self._verify_loop = loop
        async with self._verify_sem:
            verify = self.core.secrets.verify_dashboard_token
            return await asyncio.to_thread(verify, token)


_STATE = AgentState()


async def get_state() -> AgentState:
    await _STATE.core_instance()
    return _STATE


async def get_core(state: AgentState = Depends(get_state)) -> AgentCore:
    return state.core


async def get_auth(state: AgentState = Depends(get_state)) -> AuthorizationService:
    return state.auth


def _session_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:] or None
    return request.cookies.get("nova_session")


def _absolute_expiry(row: dict) -> _dt.datetime | None:
    absolute = _parse_ts(row.get("absolute_expires_at"))
    if absolute is not None:
        return absolute
    created = _parse_ts(row.get("created_at"))
    if created is not None:
        return created + _dt.timedelta(seconds=SESSION_ABSOLUTE_TTL_S)
    return None


def _session_valid(core: AgentCore, session_hash: str) -> bool:
    row = core.db.query_one(
        "SELECT * FROM sessions WHERE token_hash = ? AND revoked = 0",
        (session_hash,),
    )
    if not row:
        return False
    now = _utcnow_dt()
    expires = _parse_ts(row.get("expires_at"))
    absolute = _absolute_expiry(row)
    if expires is None or now >= expires:
        return False
    if absolute is not None and now >= absolute:
        return False
    return True


_AUTO_SESSION_TOKEN = secrets.token_urlsafe(32)


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    host = host.strip().strip("[]").lower().split("%", 1)[0]
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    # IPv4-mapped IPv6 (::ffff:127.0.0.1, seen from Android/Termux
    # browsers) is not is_loopback in ipaddress; unwrap it.
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_loopback


def _has_proxy_headers(request: Request) -> bool:
    """True if the request claims to arrive via a proxy/tunnel.

    Forwarded / X-Forwarded-* / Via / X-Real-IP are set by reverse
    proxies and tunnels (nginx, Caddy, Cloudflare Tunnel, ngrok...).
    A direct loopback browser never sends them. A client can spoof
    them, but that only denies itself auto-session (login still
    works) -- the check fails closed, never open.
    """
    for name in request.headers:
        lowered = name.lower()
        if lowered in ("forwarded", "via", "x-real-ip") \
                or lowered.startswith("x-forwarded-"):
            return True
    return False


def _auto_session_allowed(request: Request) -> bool:
    """Localhost auto-session: loopback bind + loopback client only.

    NOVA_REQUIRE_LOGIN=1 re-enables token login; a non-loopback bind
    (ASGI server address or NOVA_BIND_HOST) always requires it. Test
    clients (non-IP client host) never auto-authenticate.

    Proxied requests (proxy headers present) never auto-authenticate:
    behind a loopback reverse proxy both the ASGI server and the
    client look loopback, so without this every remote visitor would
    get a signed-in session plus the step-up bypass. The explicit
    NOVA_ALLOW_PROXIED_AUTO_SESSION=1 override exists only for a
    proxy that solely the owner can reach or that authenticates
    upstream; it never overrides NOVA_REQUIRE_LOGIN=1 or a
    non-loopback bind/client.
    """
    if _env_flag("NOVA_REQUIRE_LOGIN"):
        return False
    if _has_proxy_headers(request) \
            and not _env_flag("NOVA_ALLOW_PROXIED_AUTO_SESSION"):
        return False
    bind = os.environ.get("NOVA_BIND_HOST", "").strip()
    if bind and not _is_loopback_host(bind):
        return False
    server = request.scope.get("server") or (None, None)
    server_host = str(server[0]) if server and server[0] else None
    test_hosts = ("testserver", "testclient") if _env_flag(
        "NOVA_ALLOW_TEST_HOSTS") else ()
    if server_host and server_host not in test_hosts \
            and not _is_loopback_host(server_host):
        return False
    client_host = request.client.host if request.client else None
    return _is_loopback_host(client_host)


def _auto_actor(core: AgentCore) -> dict:
    """Per-process automatic local session (row kept for step-up binding)."""
    session_hash = _hash(_AUTO_SESSION_TOKEN)
    now = _utcnow_dt()
    expires = now + _dt.timedelta(seconds=SESSION_TTL_S)
    absolute = now + _dt.timedelta(seconds=SESSION_ABSOLUTE_TTL_S)
    try:
        core.db.execute(
            "INSERT INTO sessions(token_hash, created_at, expires_at,"
            " absolute_expires_at) VALUES(?,?,?,?)"
            " ON CONFLICT(token_hash) DO UPDATE SET revoked = 0,"
            " expires_at = excluded.expires_at",
            (session_hash, now.isoformat(timespec="seconds"),
             expires.isoformat(timespec="seconds"),
             absolute.isoformat(timespec="seconds")))
    except sqlite3.OperationalError:
        core.db.execute(
            "INSERT INTO sessions(token_hash, created_at, expires_at)"
            " VALUES(?,?,?) ON CONFLICT(token_hash) DO UPDATE"
            " SET revoked = 0, expires_at = excluded.expires_at",
            (session_hash, now.isoformat(timespec="seconds"),
             expires.isoformat(timespec="seconds")))
    return {"session_hash": session_hash, "auto_session": True,
            "created_at": now.isoformat(timespec="seconds"),
            "absolute_expires_at": absolute.isoformat(timespec="seconds")}


async def get_actor(request: Request, core: AgentCore = Depends(get_core)) -> dict:
    token = _session_token(request)
    if not token:
        if _auto_session_allowed(request):
            return _auto_actor(core)
        raise HTTPException(401, "sign in first")
    session_hash = _hash(token)
    row = core.db.query_one(
        "SELECT * FROM sessions WHERE token_hash = ? AND revoked = 0",
        (session_hash,),
    )
    if not row:
        # Stale/revoked cookie from an earlier sign-in must not block the
        # localhost auto-session (Kai's Termux browser kept landing on the
        # sign-in screen). Non-loopback still gets 401.
        if _auto_session_allowed(request):
            return _auto_actor(core)
        raise HTTPException(401, "invalid session")
    now = _utcnow_dt()
    expires = _parse_ts(row.get("expires_at"))
    absolute = _absolute_expiry(row)
    if expires is None or now >= expires or (absolute is not None and now >= absolute):
        core.db.execute(
            "UPDATE sessions SET revoked = 1 WHERE token_hash = ?", (session_hash,)
        )
        if _auto_session_allowed(request):
            return _auto_actor(core)
        raise HTTPException(401, "session expired")
    # Sliding renewal, never beyond the absolute cap (M6).
    new_expiry = now + _dt.timedelta(seconds=SESSION_TTL_S)
    if absolute is not None and new_expiry > absolute:
        new_expiry = absolute
    core.db.execute(
        "UPDATE sessions SET expires_at = ? WHERE token_hash = ?",
        (new_expiry.isoformat(timespec="seconds"), session_hash),
    )
    return {
        "session_hash": session_hash,
        "created_at": row.get("created_at"),
        "absolute_expires_at": absolute.isoformat(timespec="seconds") if absolute else None,
    }


# -- middleware (M7, M12) ---------------------------------------------------------
# Pure ASGI (not BaseHTTPMiddleware) so SSE streaming is not buffered.

def _csp_header() -> str:
    """CSP with the inline dashboard script pinned by hash (no unsafe-inline
    for scripts). style-src keeps unsafe-inline for style attributes only."""
    script_hashes = []
    try:
        html = (Path(__file__).parent / "static" / "index.html").read_text(
            encoding="utf-8")
        for match in re.finditer(r"<script>(.*?)</script>", html, re.S):
            digest = hashlib.sha256(match.group(1).encode("utf-8")).digest()
            script_hashes.append(
                "'sha256-" + base64.b64encode(digest).decode() + "'")
    except OSError:
        pass
    script_src = " ".join(["'self'"] + script_hashes)
    return (
        f"default-src 'self'; script-src {script_src}; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    )


_CSP = _csp_header()


class SecurityHeadersMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v) for k, v in message.get("headers", [])
                    if k.lower() not in (
                        b"content-security-policy", b"x-content-type-options",
                        b"referrer-policy", b"x-frame-options",
                    )
                ]
                headers += [
                    (b"content-security-policy", _CSP.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-frame-options", b"DENY"),
                    (b"permissions-policy", b"microphone=(self), camera=(), geolocation=()"),
                ]
                if path.startswith("/api"):
                    headers = [(k, v) for k, v in headers
                               if k.lower() != b"cache-control"]
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class OriginCheckMiddleware:
    """Mutations with an Origin/Referer must be same-host (CSRF / DNS rebinding)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope.get("method", "GET").upper() in (
            "POST", "PATCH", "PUT", "DELETE",
        ):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                       for k, v in scope.get("headers", [])}
            host = headers.get("host", "").lower()
            fetch_site = headers.get("sec-fetch-site", "").lower()
            if fetch_site and fetch_site not in ("same-origin", "none"):
                await JSONResponse(
                    {"detail": "cross-site mutation rejected"},
                    status_code=403)(scope, receive, send)
                return
            origin = headers.get("origin") or headers.get("referer")
            if origin:
                netloc = urlparse(origin).netloc.lower()
                if not netloc or netloc != host:
                    response = JSONResponse(
                        {"detail": "cross-origin mutation rejected"}, status_code=403
                    )
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class BodySizeLimitMiddleware:
    """Cap request bodies (M12); buffers at most the endpoint limit+1."""

    def __init__(self, app, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    def _limit_for(self, scope) -> int:
        # File upload / ZIP import get a larger, still-bounded cap.
        path = scope.get("path", "")
        if path.startswith("/api/files/") and (
                path.endswith("/upload") or path.endswith("/import-zip")):
            from nova.files import MAX_UPLOAD_BYTES
            return MAX_UPLOAD_BYTES
        if path in ("/api/chat", "/api/chat/stream"):
            return MAX_CHAT_BODY_BYTES
        return self.max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method", "GET").upper() in (
            "GET", "HEAD", "OPTIONS",
        ):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        declared = headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > self._limit_for(scope):
                    await JSONResponse(
                        {"detail": "request body too large"}, status_code=413
                    )(scope, receive, send)
                    return
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            chunks.append(chunk)
            total += len(chunk)
            if total > self._limit_for(scope):
                await JSONResponse(
                    {"detail": "request body too large"}, status_code=413
                )(scope, receive, send)
                return
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        chunks.clear()
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            # After the buffered body is replayed, later receive() calls
            # must see the real client (SSE disconnect watchers poll this).
            # Returning a synthetic http.disconnect here aborted streams
            # under Uvicorn as soon as the response started.
            return await receive()

        await self.app(scope, replay, send)


# -- request models --------------------------------------------------------------

class LoginBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=512)


class ChatBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=20_000)
    conversation_id: str | None = Field(default=None, max_length=200)
    incognito: bool = False
    ephemeral_history: list[dict] = Field(default_factory=list, max_length=100)
    attachments: list[dict] = Field(default_factory=list, max_length=5)
    model: str | None = Field(default=None, max_length=120)
    thinking: bool = False


class RenameBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=120)


class PinBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pinned: bool


class FeedbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rating: int = Field(ge=-1, le=1)
    note: str | None = Field(default=None, max_length=500)


class ForkBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    upto_message_id: int | None = None


class ConvFlagsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pinned: bool | None = None
    archived: bool | None = None


class EditMessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=20_000)


class CardAckBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = Field(default="acked", pattern="^(acked|dismissed)$")


class CustomInstructionsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    custom_instructions: str = Field(default="", max_length=4000)


class CustomToolBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    type: str = Field(max_length=16)
    description: str = Field(default="", max_length=500)
    input_schema: dict | None = None
    template: str | None = Field(default=None, max_length=8000)
    url: str | None = Field(default=None, max_length=1000)
    argv: list[str] | None = Field(default=None, max_length=32)


class SkillBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)
    instructions: str = Field(min_length=1, max_length=4000)


class SkillPatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, max_length=80)
    description: str | None = Field(default=None, max_length=300)
    instructions: str | None = Field(default=None, max_length=4000)
    enabled: bool | None = None


class McpServerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    command: str = Field(min_length=1, max_length=500)
    args: list[str] = Field(default_factory=list, max_length=64)
    env_names: list[str] = Field(default_factory=list, max_length=32)
    enabled: bool = False


class MemoryBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field(default="fact", max_length=64)
    origin: str = Field(default="user_fact", max_length=64)
    content: str = Field(min_length=1, max_length=20_000)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    evidence: str | None = Field(default=None, max_length=2_000)


class MemoryPatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=20_000)


class ExportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_inactive: bool = False


class StepupBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=512)
    method: str = Field(min_length=1, max_length=10)
    resource: str = Field(min_length=1, max_length=500)
    # Exact-parameter binding (A7): required, {} for bodyless actions.
    params: dict
    workspace_id: str = Field(default="default", min_length=1,
                              max_length=512)
    ceiling: float | None = Field(default=None, ge=0)

    @field_validator("method")
    @classmethod
    def _method_ok(cls, value: str) -> str:
        method = value.strip().upper()
        if method not in ("GET", "POST", "PATCH", "PUT", "DELETE"):
            raise ValueError("method must be an HTTP method")
        return method

    @field_validator("resource")
    @classmethod
    def _resource_ok(cls, value: str) -> str:
        if any(ch.isspace() or ord(ch) < 32 for ch in value):
            raise ValueError("resource must not contain whitespace or controls")
        if not _normalize_resource(value):
            raise ValueError("resource must not be empty")
        return value


class SettingsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    autonomy_level: int = Field(ge=0, le=4)

    @field_validator("autonomy_level", mode="before")
    @classmethod
    def _reject_bool_and_non_int(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("autonomy_level must be an integer 0-4")
        return value


class ApiKeySettingsBody(BaseModel):
    # api_key is write-only: accepted here, never returned by any
    # endpoint. Empty means "keep the existing stored key" on save,
    # or "test with the configured key" on test.
    model_config = ConfigDict(extra="forbid")
    provider: str = Field(min_length=1, max_length=64)
    base_url: str = Field(min_length=1, max_length=2048)
    model: str = Field(min_length=1, max_length=200)
    api_key: str = Field(default="", max_length=4096)
    vision: bool = False


class PhoneControlBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    # token write-only: empty keeps saved token, never returned.
    token: str = Field(default="", max_length=512)
    bridge_url: str = Field(default="http://127.0.0.1:8718",
                            max_length=300)
    blocklist: list[str] = Field(default_factory=list, max_length=200)


class TraitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trait: str = Field(min_length=1, max_length=64)
    value: float = Field(ge=0.0, le=1.0)


class GoalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(default="", max_length=5_000)


class ApproveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool = True


class DecideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accept: bool


class ReactBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    interested: bool


class ReminderBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2_000)
    due_at: str = Field(min_length=1, max_length=100)
    repeat_seconds: float | None = Field(default=None, gt=0)


class ToolPermBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed: bool


class BatchApproveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op_ids: list[str] = Field(min_length=1, max_length=50)
    plan_hash: str = Field(min_length=64, max_length=64)


class SessionApprovalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str = Field(min_length=1, max_length=32)
    ttl_seconds: float = Field(default=4 * 3600.0, gt=0, le=12 * 3600.0)


class ResolveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resolution: str = Field(min_length=1, max_length=64)
    result: str | None = Field(default=None, max_length=5_000)


class ConsolidateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: str = Field(min_length=1, max_length=200)


class PreferenceFeedbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=200)
    value: str = Field(default="", max_length=2_000)
    kind: str = Field(default="explicit", pattern="^(explicit|implicit)$")
    positive: bool = True


class CuriosityTopicBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(min_length=1, max_length=200)


class ContradictionResolveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accept: bool


def _isolation_disclosure() -> dict:
    """Honest isolation tier for the dashboard (Termux = gate-only)."""
    try:
        from nova.compute.sandbox import policy_from_env, sandbox_available
        policy = policy_from_env()
        available = sandbox_available()
    except Exception:  # noqa: BLE001 - disclosure must never break health
        policy, available = "auto", False
    if available and policy != "off":
        return {"tier": "sandbox", "gate_not_sandbox": False,
                "label": "Sandbox (bubblewrap)",
                "detail": "Commands run in bubblewrap namespaces; "
                          "network blocked unless per-action approved."}
    return {"tier": "gate-only", "gate_not_sandbox": True,
            "label": "Gate only — NOT a sandbox",
            "detail": "No OS sandbox on this host (e.g. Termux): "
                      "commands run as your user with host network "
                      "when approved. Classification gate + approvals "
                      "+ audit only."}


def _emergency_active(core) -> bool:
    return core.db.get_setting("emergency_stop") == "1"


def _user_actor_token(core, origin: str = "dashboard"):
    """F-B7: mint a server-side user actor token after auth checks.

    Returns None for cores without an authority (legacy/test doubles);
    boundaries with an authority configured refuse bare actor strings.
    """
    authority = getattr(core, "actor_authority", None)
    if authority is None:
        return None
    return authority.mint("user", origin)


def _require_not_emergency(core, what: str) -> None:
    if _emergency_active(core):
        raise HTTPException(
            403, f"emergency stop is active; {what} is blocked. "
                 "Explicit override: clear the stop with step-up "
                 "authentication (POST /api/security/emergency-stop/clear).")


_SECRET_KEY_RE = re.compile(
    r"key|token|secret|password|passwd|credential|authorization|"
    r"api[_-]?key|private", re.I)


def _redact_value(value, _depth: int = 0):
    """Recursively redact secret-shaped keys in nested dicts/lists."""
    if _depth > 12:
        return "[redacted: too deep]"
    if isinstance(value, dict):
        return {
            k: ("[redacted]" if _SECRET_KEY_RE.search(str(k))
                else _redact_value(v, _depth + 1))
            for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(v, _depth + 1) for v in value]
    return value


def _redact_json_text(raw: str) -> tuple[str, bool]:
    """(display text, fully_shown) for a JSON-text field.

    The approver must see the exact parameters being approved, so
    there is no display-length cap: the full redacted text is
    returned however long it is (the UI collapses long blocks).
    Unparseable text is not echoed raw if it looks secret-bearing
    (fail closed: shown as "[redacted]", fully_shown=False so the UI
    can warn that part of the operation is not reviewable).
    """
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        if _SECRET_KEY_RE.search(raw):
            return "[redacted]", False
        return raw, True
    return json.dumps(_redact_value(parsed), default=str), True


def _redact_op(op: dict) -> dict:
    """Redact approval args + outcome shown to a session, in full.

    Redaction is recursive: nested dict/list secret-shaped keys in
    both ``args_json`` and ``outcome`` are masked, not just the
    top level. Nothing is truncated for length: approving from a
    capped view while execution uses the full pinned args would
    break exact-parameter review. Each field gains
    ``<field>_length`` (chars of the displayed redacted text) and
    ``<field>_truncated`` (True only when secret-shaped unparseable
    text had to be withheld entirely).
    """
    op = dict(op)
    for field in ("args_json", "outcome"):
        raw = op.get(field)
        if isinstance(raw, str) and raw:
            text, fully_shown = _redact_json_text(raw)
            op[field] = text
            op[field + "_length"] = len(text)
            op[field + "_truncated"] = not fully_shown
        elif isinstance(raw, (dict, list)):
            value = _redact_value(raw)
            op[field] = value
            op[field + "_length"] = len(
                json.dumps(value, default=str))
            op[field + "_truncated"] = False
    return op


# -- app factory ---------------------------------------------------------------------

def create_app() -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        # Refcounted so nested TestClients sharing one app do not shut the
        # core down under each other; real uvicorn has exactly one lifespan.
        # The core starts eagerly here (startup recovery, MCP, background
        # loops) rather than lazily on the first authenticated request, so
        # a broken core fails at boot, not on first use. Unauthenticated
        # /api/health still returns only status+version.
        _STATE._lifespan_refs += 1
        try:
            await _STATE.core_instance()
        except BaseException:
            _STATE._lifespan_refs -= 1
            raise
        try:
            yield
        finally:
            _STATE._lifespan_refs -= 1
            if _STATE._lifespan_refs <= 0 and _STATE.core is not None:
                core, _STATE.core, _STATE.auth = _STATE.core, None, None
                try:
                    await core.shutdown()
                except Exception:  # noqa: BLE001
                    logger.exception("core shutdown failed")

    # Docs/OpenAPI disabled: no unauthenticated API surface description (M7).
    app = FastAPI(title="NOVA", version=APP_VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    # Last added = outermost: security headers wrap every response.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())
    app.add_middleware(OriginCheckMiddleware)
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    static_dir = Path(__file__).parent / "static"

    # -- error mapping (L6): known errors are JSON, never bare 500s -----------

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request,
                                exc: RequestValidationError):
        # Strip "input"/"url" from pydantic errors: the default 422
        # body echoes submitted values, which would bounce a
        # write-only API key (or dashboard token) back to the client.
        detail = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""),
                   "type": e.get("type", "")} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.exception_handler(ApprovalRequired)
    async def _approval_required(request: Request, exc: ApprovalRequired):
        return JSONResponse(
            {"detail": str(exc), "op_id": getattr(exc, "op_id", None)},
            status_code=409,
        )

    @app.exception_handler(UnknownTool)
    async def _unknown_tool(request: Request, exc: UnknownTool):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(EmergencyStopped)
    @app.exception_handler(PermissionDenied)
    @app.exception_handler(ToolDisabled)
    async def _forbidden(request: Request, exc: Exception):
        return JSONResponse({"detail": str(exc)}, status_code=403)

    @app.exception_handler(BudgetExceeded)
    @app.exception_handler(ModelError)
    @app.exception_handler(CredentialMissing)
    async def _model_unavailable(request: Request, exc: Exception):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(ToolError)
    @app.exception_handler(NovaMemoryError)
    @app.exception_handler(ValueError)
    async def _bad_request(request: Request, exc: Exception):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/")
    async def index():
        return FileResponse(static_dir / "index.html")

    @app.get("/favicon.svg")
    @app.get("/favicon.ico")
    async def favicon():
        return FileResponse(static_dir / "favicon.svg",
                            media_type="image/svg+xml")

    @app.get("/api/health")
    async def health(request: Request):
        # Must not leak state to unauthenticated callers (Low); detail
        # requires a valid session. (The core itself starts eagerly in
        # lifespan; health never instantiates it.)
        if _STATE.core is None:
            return {"status": "ok", "version": APP_VERSION}
        core = _STATE.core
        token = _session_token(request)
        if (not token or not _session_valid(core, _hash(token))) \
                and not _auto_session_allowed(request):
            # Loopback auto-session callers get detail too: without it
            # the UI status stayed on "Connecting..." forever on phones
            # whose first health call carried no session cookie yet.
            return {"status": "ok", "version": APP_VERSION}
        return {
            "status": "ok",
            "initialized": True,
            "version": APP_VERSION,
            "autonomy_level": core.config.autonomy_level,
            "isolation": _isolation_disclosure(),
            "model_configured": core.secrets.has_api_key(),
            "emergency_stop": _emergency_active(core),
        }

    # -- auth -----------------------------------------------------------------

    @app.post("/api/login")
    async def login(body: LoginBody, request: Request,
                    state: AgentState = Depends(get_state)):
        source = _source(request)
        stamp = state.try_reserve_auth_attempt("login", source)
        if stamp is None:
            raise HTTPException(429, "too many failed attempts; wait 15 minutes")
        if not await state.verify_token(body.token):
            state.auth.audit("anonymous", "login_failed",
                             f"bad dashboard token from {source}")
            raise HTTPException(401, "invalid dashboard token")
        state.auth_attempt_succeeded("login", source, stamp)
        token = secrets.token_urlsafe(32)
        now = _utcnow_dt()
        expires = now + _dt.timedelta(seconds=SESSION_TTL_S)
        absolute = now + _dt.timedelta(seconds=SESSION_ABSOLUTE_TTL_S)
        try:
            state.core.db.execute(
                "INSERT INTO sessions(token_hash, created_at, expires_at, "
                "absolute_expires_at) VALUES(?,?,?,?)",
                (_hash(token), now.isoformat(timespec="seconds"),
                 expires.isoformat(timespec="seconds"),
                 absolute.isoformat(timespec="seconds")),
            )
        except sqlite3.OperationalError as exc:
            if "absolute_expires_at" not in str(exc):
                raise
            # Pre-v2 schema: absolute cap is derived from created_at.
            state.core.db.execute(
                "INSERT INTO sessions(token_hash, created_at, expires_at) VALUES(?,?,?)",
                (_hash(token), now.isoformat(timespec="seconds"),
                 expires.isoformat(timespec="seconds")),
            )
        state.auth.audit("user", "login", "dashboard session created")
        # Cookie-only delivery (M3): the session token never appears in JSON,
        # so page script cannot read/persist it. Bearer remains accepted
        # server-side for API clients that obtained a token out of band.
        response = JSONResponse({
            "ok": True,
            "expires_in_s": SESSION_TTL_S,
            "absolute_expires_in_s": SESSION_ABSOLUTE_TTL_S,
        })
        response.set_cookie(
            "nova_session", token, httponly=True, samesite="strict",
            max_age=SESSION_ABSOLUTE_TTL_S, path="/",
        )
        return response

    @app.post("/api/logout")
    async def logout(actor: dict = Depends(get_actor),
                     core: AgentCore = Depends(get_core),
                     auth: AuthorizationService = Depends(get_auth)):
        core.db.execute(
            "UPDATE sessions SET revoked = 1 WHERE token_hash = ?",
            (actor["session_hash"],),
        )
        auth.clear_stepups(actor["session_hash"])
        auth.audit(actor["session_hash"], "logout", "dashboard session revoked")
        response = JSONResponse({"ok": True})
        response.delete_cookie("nova_session", path="/", httponly=True,
                               samesite="strict")
        return response

    @app.post("/api/security/stepup")
    async def stepup(body: StepupBody, request: Request,
                     actor: dict = Depends(get_actor),
                     state: AgentState = Depends(get_state)):
        source = _source(request)
        stamp = state.try_reserve_auth_attempt("stepup", source)
        if stamp is None:
            raise HTTPException(429, "too many failed attempts; wait 15 minutes")
        if not await state.verify_token(body.token):
            state.auth.audit(actor["session_hash"], "stepup_failed", "bad token")
            raise HTTPException(401, "invalid dashboard token")
        state.auth_attempt_succeeded("stepup", source, stamp)
        resource = _normalize_resource(body.resource)
        state.auth.audit(actor["session_hash"], "stepup_granted",
                         f"{body.method} {resource}")
        return state.auth.grant_stepup(
            actor["session_hash"], body.method, resource,
            params=body.params, workspace_id=body.workspace_id,
            ceiling=body.ceiling)

    # -- chat ------------------------------------------------------------------

    @app.post("/api/chat")
    async def chat(body: ChatBody, actor: dict = Depends(get_actor),
                   core: AgentCore = Depends(get_core),
                   auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "chat", actor)
        if _emergency_active(core):
            from nova.core.chat_extras import parse_slash
            from nova.core.conversation import is_crisis
            if not is_crisis(body.message) and not parse_slash(body.message):
                _require_not_emergency(core, "chat (model spend)")
        try:
            result = await core.conversation.handle_user_message(
                body.message, body.conversation_id,
                incognito=body.incognito,
                ephemeral_history=body.ephemeral_history,
                attachments=body.attachments,
                model=body.model, thinking=body.thinking)
            generated = None
            if not body.incognito and not result.get("artifacts"):
                from nova.file_dashboard import maybe_generate_from_chat
                generated = maybe_generate_from_chat(core, body.message)
            if generated is not None:
                result = {**result, "artifacts": [generated["artifact"]],
                          "generated_project": generated["project"]}
            return result
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc

    @app.get("/api/conversations")
    async def conversations(limit: int = Query(default=100, ge=1, le=500),
                            offset: int = Query(default=0, ge=0),
                            q: str | None = Query(default=None, max_length=200),
                            archived: bool = Query(default=False),
                            actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        return core.conversation.list_conversations(
            limit=limit, offset=offset, query=q, archived=archived)

    @app.get("/api/conversations/{conversation_id}/messages")
    async def messages(conversation_id: str,
                       limit: int = Query(default=500, ge=1, le=1000),
                       offset: int = Query(default=0, ge=0),
                       actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        return core.conversation.get_messages(
            conversation_id, limit=limit, offset=offset)

    @app.post("/api/conversations/{conversation_id}/summarize")
    async def summarize(conversation_id: str, actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"conversations/{conversation_id}/summarize", actor)
        _require_not_emergency(core, "summarization (model spend)")
        return {"summary": await core.conversation.summarize(conversation_id)}

    @app.post("/api/chat/stream")
    async def chat_stream(body: ChatBody, actor: dict = Depends(get_actor),
                          core: AgentCore = Depends(get_core),
                          auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "chat/stream", actor)
        if _emergency_active(core):
            from nova.core.chat_extras import parse_slash
            from nova.core.conversation import is_crisis
            if not is_crisis(body.message) and not parse_slash(body.message):
                _require_not_emergency(core, "chat (model spend)")
        import json as _json
        async def gen():
            try:
                async for event in core.conversation.stream_user_message(
                        body.message, body.conversation_id,
                        incognito=body.incognito,
                        ephemeral_history=body.ephemeral_history,
                        attachments=body.attachments,
                        model=body.model, thinking=body.thinking):
                    yield {"event": event.get("type", "message"),
                           "data": _json.dumps(event, default=str)}
            except Exception as exc:  # noqa: BLE001
                yield {"event": "error",
                       "data": _json.dumps({"type": "error",
                                            "error": str(exc)})}
        return EventSourceResponse(gen(), ping=15)

    @app.patch("/api/conversations/{conversation_id}")
    async def rename_conversation(conversation_id: str, body: RenameBody,
                                  actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core),
                                  auth: AuthorizationService = Depends(get_auth)):
        auth.check("PATCH", f"conversations/{conversation_id}", actor)
        try:
            return core.conversation.rename_conversation(
                conversation_id, body.title)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/fork")
    async def fork_conversation(conversation_id: str, body: ForkBody,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"conversations/{conversation_id}/fork", actor)
        try:
            return core.conversation.fork_conversation(
                conversation_id, body.upto_message_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/regenerate")
    async def regenerate(conversation_id: str,
                         actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core),
                         auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"conversations/{conversation_id}/regenerate",
                   actor)
        _require_not_emergency(core, "regenerate (model spend)")
        try:
            return await core.conversation.regenerate_last(conversation_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/conversations/{conversation_id}/context")
    async def context_status(conversation_id: str,
                             actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core)):
        return core.conversation.context_status(conversation_id)

    @app.post("/api/conversations/{conversation_id}/flags")
    async def conversation_flags(conversation_id: str,
                                 body: ConvFlagsBody,
                                 actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"conversations/{conversation_id}/flags", actor)
        try:
            return core.conversation.set_conversation_flags(
                conversation_id, pinned=body.pinned,
                archived=body.archived)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str, request: Request,
                                  actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core),
                                  auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", f"conversations/{conversation_id}", actor,
                   _stepup(request), params={}, force_sensitive=True)
        try:
            return core.conversation.delete_conversation(conversation_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/clear-pinned")
    async def clear_pinned(conversation_id: str,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST",
                   f"conversations/{conversation_id}/clear-pinned", actor)
        return core.conversation.clear_pinned(conversation_id)

    @app.post("/api/conversations/{conversation_id}/compact")
    async def compact_context(conversation_id: str,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"conversations/{conversation_id}/compact",
                   actor)
        _require_not_emergency(core, "compaction (model spend)")
        try:
            return await core.conversation.compact_context(conversation_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/auto-consolidate")
    async def auto_consolidate(conversation_id: str,
                               actor: dict = Depends(get_actor),
                               core: AgentCore = Depends(get_core),
                               auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST",
                   f"conversations/{conversation_id}/auto-consolidate",
                   actor)
        return await core.conversation.auto_consolidate(
            conversation_id, reason="thread-switch")

    @app.post("/api/messages/{message_id}/edit-resend")
    async def edit_resend(message_id: int, body: EditMessageBody,
                          actor: dict = Depends(get_actor),
                          core: AgentCore = Depends(get_core),
                          auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"messages/{message_id}/edit-resend", actor)
        _require_not_emergency(core, "edit-resend (model spend)")
        try:
            return await core.conversation.edit_and_resend(
                message_id, body.text)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/chat/mentions")
    async def chat_mentions(q: str = Query(default="", max_length=100),
                            actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        return core.conversation.mention_suggestions(q)

    @app.get("/api/proactive-cards")
    async def proactive_cards(actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core)):
        return core.conversation.sync_proactive_cards()

    @app.post("/api/proactive-cards/{card_id}/ack")
    async def ack_proactive_card(card_id: int, body: CardAckBody,
                                 actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"proactive-cards/{card_id}/ack", actor)
        try:
            return core.conversation.ack_proactive_card(
                card_id, body.status)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/chat/degraded")
    async def chat_degraded(actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        configured = core.secrets.has_api_key()
        return {"degraded": not configured or _emergency_active(core),
                "model_configured": configured,
                "emergency_stop": _emergency_active(core),
                "local_commands": "/help /status /remember /note "
                                  "/goal /memories /reminders"}

    @app.get("/api/conversations/{conversation_id}/export")
    async def export_conversation(
            conversation_id: str,
            format: str = Query(default="md", pattern="^(md|json)$"),
            redact_pii: bool = Query(default=False),
            actor: dict = Depends(get_actor),
            core: AgentCore = Depends(get_core)):
        try:
            out = core.conversation.export_conversation(
                conversation_id, format, redact_pii=redact_pii)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        from fastapi.responses import Response as _Response
        media = "application/json" if format == "json" else "text/markdown"
        return _Response(
            out["content"], media_type=media,
            headers={"Content-Disposition":
                     f'attachment; filename="{out["filename"]}"'})

    @app.post("/api/messages/{message_id}/pin")
    async def pin_message(message_id: int, body: PinBody,
                          actor: dict = Depends(get_actor),
                          core: AgentCore = Depends(get_core),
                          auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"messages/{message_id}/pin", actor)
        try:
            return core.conversation.set_pinned(message_id, body.pinned)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/messages/{message_id}/feedback")
    async def feedback_message(message_id: int, body: FeedbackBody,
                               actor: dict = Depends(get_actor),
                               core: AgentCore = Depends(get_core),
                               auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"messages/{message_id}/feedback", actor)
        if body.rating == 0:
            raise HTTPException(422, "rating must be -1 or 1")
        try:
            return core.conversation.set_feedback(
                message_id, body.rating, body.note)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/custom-instructions")
    async def get_custom_instructions(
            actor: dict = Depends(get_actor),
            core: AgentCore = Depends(get_core)):
        return {"custom_instructions":
                core.conversation.get_custom_instructions()}

    @app.put("/api/custom-instructions")
    async def put_custom_instructions(
            body: CustomInstructionsBody,
            actor: dict = Depends(get_actor),
            core: AgentCore = Depends(get_core),
            auth: AuthorizationService = Depends(get_auth)):
        auth.check("PUT", "custom-instructions", actor)
        return core.conversation.set_custom_instructions(
            body.custom_instructions)

    @app.get("/api/observability")
    async def observability(actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        usage = core.db.query(
            "SELECT COUNT(*) AS calls, COALESCE(SUM(ok),0) AS ok, "
            "COALESCE(SUM(total_tokens),0) AS tokens FROM usage_log")
        ops = core.db.query(
            "SELECT state, COUNT(*) AS n FROM operations GROUP BY state")
        tools = core.db.query(
            "SELECT tool_name, COUNT(*) AS n FROM operations "
            "GROUP BY tool_name ORDER BY n DESC LIMIT 20")
        return {"model_calls": usage[0] if usage else {},
                "operations_by_state": ops, "tools": tools,
                "usage_summary": (core.model.usage_summary()
                                  if hasattr(core.model, "usage_summary")
                                  else {})}

    # -- memory -----------------------------------------------------------------
    # Literal routes (contradictions, export) precede /{memory_id} routes.

    @app.get("/api/memories")
    async def list_memories(query: str | None = Query(default=None, max_length=500),
                            limit: int = Query(default=200, ge=1, le=500),
                            offset: int = Query(default=0, ge=0),
                            actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        if query:
            rows = core.memory.search(query, limit=limit + offset)
            return rows[offset:offset + limit]
        rows = core.memory.active(limit=limit + offset)
        return rows[offset:offset + limit]

    @app.get("/api/memories/contradictions")
    async def list_contradictions(actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core)):
        fn = getattr(core.memory, "list_contradictions", None)
        if callable(fn):
            return fn()[:200]
        try:  # pre-v2 core fallback
            return core.db.query(
                "SELECT * FROM memory_contradictions WHERE status = 'pending' "
                "ORDER BY id"
            )
        except Exception:
            logger.exception("listing memory contradictions failed")
            return []

    @app.post("/api/memories/contradictions/{contradiction_id}/resolve")
    async def resolve_contradiction(contradiction_id: int,
                                    body: ContradictionResolveBody,
                                    request: Request,
                                    actor: dict = Depends(get_actor),
                                    core: AgentCore = Depends(get_core),
                                    auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST",
                   f"memories/contradictions/{contradiction_id}/resolve",
                   actor, _stepup(request), params=_params(body))
        _require_not_emergency(core, "memory writes")
        fn = getattr(core.memory, "resolve_contradiction", None)
        if not callable(fn):
            raise HTTPException(501, "contradiction review not available in this core")
        try:
            result = fn(contradiction_id, body.accept, actor="user",
                        actor_token=_user_actor_token(core))
        except TypeError:
            result = fn(contradiction_id, body.accept, actor="user")
        return result if isinstance(result, dict) else {"ok": True, "result": result}

    @app.get("/api/memories/pending-review")
    async def pending_review(actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core)):
        fn = getattr(core.memory, "list_pending_review", None)
        return fn()[:200] if callable(fn) else []

    @app.post("/api/memories/pending-review/{memory_id}/approve")
    async def approve_pending(memory_id: int, request: Request,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"memories/pending-review/{memory_id}/approve",
                   actor, _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "memory writes")
        return core.memory.approve_pending(memory_id, actor="user",
                                           actor_token=_user_actor_token(core))

    @app.post("/api/memories/pending-review/{memory_id}/reject")
    async def reject_pending(memory_id: int, request: Request,
                             actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core),
                             auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"memories/pending-review/{memory_id}/reject",
                   actor, _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "memory writes")
        return core.memory.reject_pending(memory_id, actor="user",
                                          actor_token=_user_actor_token(core))

    @app.post("/api/memories/export")
    async def export_memories(request: Request, body: ExportBody | None = None,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "memories/export", actor, _stepup(request),
                   params=_params(body))
        include_inactive = bool(body and body.include_inactive)
        auth.audit(actor["session_hash"], "memories_export",
                   f"include_inactive={include_inactive}")
        # Explicit opt-in only: deleted/superseded content is excluded from
        # the default export (M20). Newer cores accept include_inactive on
        # export_all(); older ones always exported everything.
        export_all = core.memory.export_all
        try:
            payload = export_all(include_inactive=include_inactive, actor="user",
                                 actor_token=_user_actor_token(core))
        except TypeError:
            if include_inactive:
                payload = export_all()
            else:
                return core.memory.active(limit=10_000)
        return JSONResponse(content=json.loads(payload))

    @app.post("/api/memories")
    async def add_memory(body: MemoryBody, request: Request,
                         actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core),
                         auth: AuthorizationService = Depends(get_auth)):
        # user_fact/confirmed_fact creation requires step-up (B7): a stolen
        # session must not mint high-trust memories. Other origins are writes.
        auth.check("POST", "memories", actor, _stepup(request),
                   force_sensitive=body.origin in ("user_fact", "confirmed_fact"),
                   params=_params(body))
        _require_not_emergency(core, "memory writes")
        mid = core.memory.add(body.kind, body.origin, body.content, body.importance,
                              evidence=body.evidence, actor="user")
        return core.memory.get(mid)

    @app.patch("/api/memories/{memory_id}")
    async def correct_memory(memory_id: int, body: MemoryPatchBody,
                             request: Request,
                             actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core),
                             auth: AuthorizationService = Depends(get_auth)):
        auth.check("PATCH", f"memories/{memory_id}", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "memory writes")
        if core.memory.get(memory_id) is None:
            raise HTTPException(404, f"memory {memory_id} not found")
        core.memory.correct(memory_id, body.content, actor="user",
                            actor_token=_user_actor_token(core))
        return core.memory.get(memory_id)

    @app.post("/api/memories/{memory_id}/supersede")
    async def supersede_memory(memory_id: int, body: MemoryBody,
                               request: Request,
                               actor: dict = Depends(get_actor),
                               core: AgentCore = Depends(get_core),
                               auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"memories/{memory_id}/supersede", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "memory writes")
        new_id = core.memory.supersede(memory_id, body.kind, body.origin,
                                       body.content, body.importance,
                                       evidence=body.evidence, actor="user",
                                       confirmed_by_user=True)
        return core.memory.get(new_id)

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: int, request: Request,
                            actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core),
                            auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", f"memories/{memory_id}", actor, _stepup(request), params={})
        _require_not_emergency(core, "memory writes")
        if core.memory.get(memory_id) is None:
            raise HTTPException(404, f"memory {memory_id} not found")
        core.memory.delete(memory_id, actor="user",
                           actor_token=_user_actor_token(core))
        return {"ok": True}

    @app.delete("/api/memories")
    async def purge_all_memories(request: Request, actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", "memories", actor, _stepup(request), params={})
        _require_not_emergency(core, "memory writes")
        # Hard delete ALL memories including superseded/deleted (M20) — the
        # old soft-delete of active rows retained the content it claimed
        # to purge.
        # Iterate per-id purge(): a bare DELETE FROM memories (as in an
        # early purge_all) corrupts the external-content FTS5 index
        # ("database disk image is malformed") on this schema.
        rows = core.db.query("SELECT id FROM memories")
        for row in rows:
            core.memory.purge(row["id"], actor="user",
                              actor_token=_user_actor_token(core))
        count = len(rows)
        auth.audit(actor["session_hash"], "memories_purged", f"{count} hard-deleted")
        return {"ok": True, "deleted": count, "purged": count}


    # -- personality & settings (sensitive) ---------------------------------------

    @app.get("/api/personality")
    async def get_personality(actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core)):
        return {"identity": core.personality.identity.to_dict(),
                "traits": core.personality.traits()}

    @app.patch("/api/personality/traits")
    async def set_trait(body: TraitBody, request: Request,
                        actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("PATCH", "personality/traits", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "personality changes")
        value = core.personality.set_trait(body.trait, body.value)
        return {"trait": body.trait, "value": value}

    @app.get("/api/settings")
    async def get_settings(actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core)):
        return {**core.config.to_dict(),
                "isolation": _isolation_disclosure(),
                "session_approvals": core.tools.list_session_approvals(),
                "auto_session": bool(actor.get("auto_session"))}

    @app.patch("/api/settings")
    async def set_autonomy(body: SettingsBody, request: Request,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        # Body model enforces int (non-bool) 0-4 (M8); persist so a restart
        # cannot silently restore a higher file value.
        auth.check("PATCH", "settings", actor, _stepup(request),
                   params=_params(body),
                   ceiling_value=float(body.autonomy_level))
        _require_not_emergency(core, "settings/autonomy changes")
        old = core.config.autonomy_level
        core.db.set_setting("autonomy_level", str(body.autonomy_level))
        core.config.autonomy_level = body.autonomy_level
        auth.audit(actor["session_hash"], "autonomy_changed",
                   f"{old} -> {body.autonomy_level}")
        return {"autonomy_level": body.autonomy_level}

    # -- API-key settings (write-only key; sensitive mutations) -----------------
    # Direct-loopback auto-session: no token popup (audited instead).
    # Proxied / non-loopback / NOVA_REQUIRE_LOGIN=1 sessions never carry
    # auto_session, so AuthorizationService.check demands the existing
    # step-up nonce bound to binding_params() (key presence, never the
    # key itself). Status shows configured/provider/model only.

    @app.get("/api/settings/api-key")
    async def get_api_key_settings(actor: dict = Depends(get_actor),
                                   core: AgentCore = Depends(get_core)):
        from nova import api_key_settings
        return api_key_settings.settings_status(core.config, core.secrets)

    @app.put("/api/settings/api-key")
    async def put_api_key_settings(body: ApiKeySettingsBody,
                                   request: Request,
                                   actor: dict = Depends(get_actor),
                                   core: AgentCore = Depends(get_core),
                                   auth: AuthorizationService = Depends(get_auth)):
        from nova import api_key_settings
        auth.check("PUT", "settings/api-key", actor, _stepup(request),
                   force_sensitive=True,
                   params=api_key_settings.binding_params(
                       body.provider, body.base_url, body.model,
                       body.api_key, body.vision))
        _require_not_emergency(core, "API-key settings changes")
        try:
            status = api_key_settings.save_settings(
                core, body.provider, body.base_url, body.model,
                body.api_key, vision=body.vision)
        except api_key_settings.ApiKeySettingsError as exc:
            raise HTTPException(400, str(exc)) from None
        auth.audit(actor["session_hash"], "api_key_settings_saved",
                   f"provider={status['provider']} model={status['model']} "
                   f"key_updated={bool(body.api_key.strip())}")
        return status

    @app.post("/api/settings/api-key/test")
    async def test_api_key_settings(body: ApiKeySettingsBody,
                                    request: Request,
                                    actor: dict = Depends(get_actor),
                                    core: AgentCore = Depends(get_core),
                                    auth: AuthorizationService = Depends(get_auth)):
        from nova import api_key_settings
        auth.check("POST", "settings/api-key/test", actor,
                   _stepup(request), force_sensitive=True,
                   params=api_key_settings.binding_params(
                       body.provider, body.base_url, body.model,
                       body.api_key, body.vision))
        _require_not_emergency(core, "API-key connection tests")
        key = body.api_key.strip()
        if not key:
            # Test with the configured key (env wins over stored).
            try:
                key = core.secrets.get_api_key()
            except Exception:
                raise HTTPException(
                    400, "no API key configured: enter one to test, "
                         "or save one first") from None
        try:
            result = await api_key_settings.test_connection(
                body.provider, body.base_url, body.model, key)
        except api_key_settings.ApiKeySettingsError as exc:
            raise HTTPException(400, str(exc)) from None
        auth.audit(actor["session_hash"], "api_key_tested",
                   f"provider={result['provider']} "
                   f"model={result['model']} ok={result['ok']}")
        return result

    @app.post("/api/settings/api-key/clear")
    async def clear_api_key_settings(request: Request,
                                     actor: dict = Depends(get_actor),
                                     core: AgentCore = Depends(get_core),
                                     auth: AuthorizationService = Depends(get_auth)):
        from nova import api_key_settings
        auth.check("POST", "settings/api-key/clear", actor,
                   _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "API-key settings changes")
        status = api_key_settings.clear_stored_key(core)
        auth.audit(actor["session_hash"], "api_key_cleared",
                   f"removed_stored_key={status['removed_stored_key']} "
                   f"key_source={status['key_source']}")
        return status


    # -- phone control settings (triple toggle: this is NOVA's switch) --
    @app.get("/api/settings/phone-control")
    async def get_phone_control(actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core)):
        return core.phone.status()

    @app.put("/api/settings/phone-control")
    async def put_phone_control(body: PhoneControlBody, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        from nova.phone_control import PHONE_TOOL_NAMES, PhoneControlError
        auth.check("PUT", "settings/phone-control", actor,
                   _stepup(request), force_sensitive=True,
                   params={"enabled": body.enabled,
                           "token_set": bool(body.token.strip()),
                           "bridge_url": body.bridge_url,
                           "blocklist": body.blocklist})
        _require_not_emergency(core, "phone-control settings changes")
        try:
            status = core.phone.save_settings(
                enabled=body.enabled,
                token=body.token.strip() or None,
                blocklist=body.blocklist or None,
                bridge_url=body.bridge_url)
        except PhoneControlError as exc:
            raise HTTPException(400, str(exc)) from None
        # Pairing convenience: NOVA toggle on enables phone tools in
        # chat; off disables them again. Toggle/session/blocklist
        # gates in the manager apply regardless of tool permission.
        for name in PHONE_TOOL_NAMES:
            try:
                core.tools.set_permission(name, bool(body.enabled))
            except Exception:
                pass
        auth.audit(actor["session_hash"], "phone_control_settings_saved",
                   f"enabled={body.enabled} "
                   f"token_updated={bool(body.token.strip())}")
        return status

    @app.post("/api/settings/phone-control/stop")
    async def stop_phone_control(request: Request,
                                 actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        from nova.phone_control import PHONE_TOOL_NAMES
        auth.check("POST", "settings/phone-control/stop", actor,
                   _stepup(request), force_sensitive=True, params={})
        status = core.phone.stop()
        for name in PHONE_TOOL_NAMES:
            try:
                core.tools.set_permission(name, False)
            except Exception:
                pass
        auth.audit(actor["session_hash"], "phone_control_stopped", "")
        return status

    # -- goals & autonomy ------------------------------------------------------------

    @app.get("/api/goals")
    async def goals(status: str | None = Query(default=None, max_length=64),
                    limit: int = Query(default=100, ge=1, le=500),
                    offset: int = Query(default=0, ge=0),
                    actor: dict = Depends(get_actor),
                    core: AgentCore = Depends(get_core)):
        return core.autonomy.list_goals(status, limit=limit, offset=offset)

    @app.post("/api/goals")
    async def propose_goal(body: GoalBody, actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "goals", actor)
        _require_not_emergency(core, "goal creation")
        return core.autonomy.propose_goal(body.title, body.description)

    @app.post("/api/goals/{goal_id}/approve")
    async def approve_goal(goal_id: str, body: ApproveBody, request: Request,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        # Approving a goal authorizes autonomous tool execution: sensitive.
        auth.check("POST", f"goals/{goal_id}/approve", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "goal approval")
        result = core.autonomy.approve_goal(goal_id, body.approved)
        # Grok item 3: approving the goal only authorizes planning.
        # Steps land in 'plan_review' (tasks queued, nothing executes)
        # until Kai reviews and approves the plan itself.
        if body.approved:
            try:
                tasks = await core.autonomy.plan_goal(
                    goal_id, require_plan_approval=True)
                result = {**result, "status": "plan_review",
                          "tasks": tasks}
            except (PermissionError, ValueError) as exc:
                result = {**result, "plan_error": str(exc)}
        return result

    @app.post("/api/goals/{goal_id}/approve-plan")
    async def approve_plan(goal_id: str, body: ApproveBody,
                           request: Request,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        # Releasing a plan authorizes autonomous tool execution: step-up.
        auth.check("POST", f"goals/{goal_id}/approve-plan", actor,
                   _stepup(request), params=_params(body))
        _require_not_emergency(core, "plan approval")
        try:
            return core.autonomy.approve_plan(goal_id, body.approved)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/goals/{goal_id}/trace")
    async def goal_trace(goal_id: str,
                         actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core)):
        # Replayable autonomy trace (Grok item 8), secret-scrubbed at
        # write time; exportable as JSON for debugging a bad plan.
        return {"goal_id": goal_id,
                "traces": core.autonomy.list_traces(goal_id)}

    @app.post("/api/goals/{goal_id}/plan")
    async def plan_goal(goal_id: str, request: Request,
                        actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        # Planning spends model budget and creates executable tasks: step-up.
        auth.check("POST", f"goals/{goal_id}/plan", actor, _stepup(request), params={})
        _require_not_emergency(core, "goal planning (model spend)")
        return {"tasks": await core.autonomy.plan_goal(
            goal_id, require_plan_approval=True),
            "status": "plan_review"}

    @app.post("/api/goals/{goal_id}/replan")
    async def replan_goal(goal_id: str, request: Request,
                          actor: dict = Depends(get_actor),
                          core: AgentCore = Depends(get_core),
                          auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"goals/{goal_id}/replan", actor, _stepup(request),
                   params={})
        _require_not_emergency(core, "goal planning (model spend)")
        return {"tasks": await core.autonomy.replan_goal(goal_id)}

    @app.post("/api/tasks/{task_id}/retry")
    async def retry_task(task_id: str, request: Request,
                         actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core),
                         auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"tasks/{task_id}/retry", actor, _stepup(request),
                   params={})
        _require_not_emergency(core, "task retry")
        return core.autonomy.retry_task(task_id)

    @app.post("/api/autonomy/run-cycle")
    async def run_cycle(request: Request, actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        # Executes tools: sensitive (M2).
        auth.check("POST", "autonomy/run-cycle", actor, _stepup(request), params={})
        _require_not_emergency(core, "autonomy run-cycle")
        return await core.autonomy.run_cycle()

    # -- proposals, preferences & curiosity -------------------------------------------

    @app.get("/api/proposals")
    async def proposals(actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core)):
        return core.db.query(
            "SELECT * FROM proposals WHERE status = 'pending' "
            "ORDER BY created_at DESC LIMIT 200"
        )

    @app.post("/api/proposals/{proposal_id}/decide")
    async def decide_proposal(proposal_id: str, body: DecideBody,
                              request: Request,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        # Trait proposals change personality: sensitive (M2).
        auth.check("POST", f"proposals/{proposal_id}/decide", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "proposal decisions")
        row = core.db.query_one(
            "SELECT type FROM proposals WHERE id = ?", (proposal_id,))
        if row and row["type"] == "goal":
            return core.autonomy.decide_goal_proposal(proposal_id, body.accept)
        return core.learning.decide_proposal(proposal_id, body.accept, actor="user")

    @app.get("/api/preferences")
    async def get_preferences(actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core)):
        rows_fn = getattr(core.learning, "preference_rows", None)
        return {
            "preferences": core.learning.active_preferences(),
            "rows": rows_fn() if callable(rows_fn) else [],
        }

    @app.post("/api/preferences/feedback")
    async def preference_feedback(body: PreferenceFeedbackBody,
                                  request: Request,
                                  actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core),
                                  auth: AuthorizationService = Depends(get_auth)):
        # Explicit preferences enter the system prompt at high confidence:
        # step-up required (B7). Implicit feedback remains a session write.
        auth.check("POST", "preferences/feedback", actor, _stepup(request),
                   force_sensitive=(body.kind == "explicit"),
                   params=_params(body))
        _require_not_emergency(core, "preference writes")
        return core.learning.record_feedback(
            body.key, body.value, body.kind, body.positive, actor="user"
        )

    @app.get("/api/curiosity")
    async def curiosity_pending(actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core)):
        return core.curiosity.pending_questions()[:100]

    @app.get("/api/curiosity/topics")
    async def curiosity_topics(actor: dict = Depends(get_actor),
                               core: AgentCore = Depends(get_core)):
        fn = getattr(core.curiosity, "topics", None)
        return fn(include_muted=True) if callable(fn) else []

    @app.post("/api/curiosity/topics")
    async def curiosity_add_topic(body: CuriosityTopicBody,
                                  actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core),
                                  auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "curiosity/topics", actor)
        _require_not_emergency(core, "curiosity changes")
        add_topic = getattr(core.curiosity, "add_topic", None)
        if callable(add_topic):
            result = add_topic(body.topic)
        else:  # pre-v1.1 core: reinforce() creates the interest row
            core.curiosity.reinforce(body.topic)
            result = None
        topics_fn = getattr(core.curiosity, "topics", None)
        return {
            "ok": True,
            "topic": body.topic.strip().lower(),
            "result": result if isinstance(result, (dict, list)) else None,
            "topics": topics_fn(include_muted=True) if callable(topics_fn) else [],
        }

    @app.post("/api/curiosity/topics/{topic}/mute")
    async def curiosity_mute_topic(topic: str, actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core),
                                  auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"curiosity/topics/{topic}/mute", actor)
        _require_not_emergency(core, "curiosity changes")
        core.curiosity.mute(topic)
        return {"ok": True, "topic": topic.strip().lower(), "muted": True}

    @app.post("/api/curiosity/generate")
    async def curiosity_generate(request: Request,
                                 actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "curiosity/generate", actor, _stepup(request), params={})
        _require_not_emergency(core, "curiosity generation (model spend)")
        out = await core.curiosity.generate_question()
        return out or {"question": None, "why": "no question this cycle"}

    @app.post("/api/curiosity/{proposal_id}/react")
    async def curiosity_react(proposal_id: str, body: ReactBody,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"curiosity/{proposal_id}/react", actor)
        _require_not_emergency(core, "curiosity changes")
        return core.curiosity.react(proposal_id, body.interested)

    # -- scheduler ----------------------------------------------------------------------

    @app.get("/api/reminders")
    async def reminders(actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core)):
        return core.scheduler.list_reminders()[:200]

    @app.post("/api/reminders")
    async def add_reminder(body: ReminderBody, actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "reminders", actor)
        _require_not_emergency(core, "reminder changes")
        return core.scheduler.add_reminder(body.message, body.due_at, body.repeat_seconds)

    @app.delete("/api/reminders/{reminder_id}")
    async def cancel_reminder(reminder_id: str, actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", f"reminders/{reminder_id}", actor)
        _require_not_emergency(core, "reminder changes")
        core.scheduler.cancel(reminder_id)
        return {"ok": True}

    @app.post("/api/reminders/fire-due")
    async def fire_due(actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core),
                       auth: AuthorizationService = Depends(get_auth)):
        # Authenticated (get_actor) and audited (auth.check) (M2).
        auth.check("POST", "reminders/fire-due", actor)
        _require_not_emergency(core, "reminder delivery")
        deliver = getattr(core, "deliver_due_reminders", None)
        if callable(deliver):
            fired = await deliver()
        else:  # pragma: no cover - older core fallback
            fired = core.scheduler.due_reminders()
            for item in fired:
                await core.event_bus.publish(
                    "notification", {"kind": "reminder", "message": item["message"]})
        auth.audit(actor["session_hash"], "reminders_fired", f"{len(fired)} fired")
        return fired

    @app.get("/api/notifications")
    async def notifications(actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        fn = getattr(core, "pending_notifications", None)
        return fn()[:100] if callable(fn) else []

    @app.post("/api/notifications/{delivery_id}/ack")
    async def ack_notification(delivery_id: str,
                               actor: dict = Depends(get_actor),
                               core: AgentCore = Depends(get_core),
                               auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"notifications/{delivery_id}/ack", actor)
        fn = getattr(core, "ack_notification", None)
        return {"ok": bool(fn(delivery_id)) if callable(fn) else False}

    @app.get("/api/briefing")
    async def briefing(actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        pending = core.curiosity.pending_questions()
        question = pending[0]["question"] if pending else None
        return core.scheduler.briefing(curiosity_question=question)

    # -- activity, operations, tools --------------------------------------------------------

    @app.get("/api/activity")
    async def activity(limit: int = Query(default=100, ge=1, le=500),
                       actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        rows = core.db.query(
            "SELECT * FROM decision_log ORDER BY id DESC LIMIT ?", (limit,)
        )
        for row in rows:  # mask any legacy full session hashes (L6)
            row["actor"] = _mask_actor(row.get("actor"))
        return rows

    @app.get("/api/usage")
    async def usage(actor: dict = Depends(get_actor),
                    core: AgentCore = Depends(get_core)):
        summary_fn = getattr(core.model, "usage_summary", None)
        if callable(summary_fn):
            summary = summary_fn()
            if isinstance(summary, dict):
                return {
                    "calls_today": summary.get(
                        "successful_requests", core.model.calls_today()),
                    "daily_budget": core.config.daily_model_calls,
                    **summary,
                }
        return {"calls_today": core.model.calls_today(),
                "daily_budget": core.config.daily_model_calls}

    @app.get("/api/operations")
    async def operations(actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core)):
        awaiting = core.tools.pending_approvals()
        now = _utcnow_dt()
        for op in awaiting:  # surface age for approval hygiene (L1)
            created = _parse_ts(op.get("created_at"))
            if created is not None and "age_seconds" not in op:
                op["age_seconds"] = max(0, int((now - created).total_seconds()))
        eligible = [o["id"] for o in awaiting if o.get("batch_eligible")]
        return {
            "awaiting_approval": [_redact_op(o) for o in awaiting[:100]],
            "needs_review": [_redact_op(o) for o in
                             core.tools.operations_needing_review()[:100]],
            "batch_eligible_ids": eligible,
            "batch_plan_hash": (core.tools.pending_batch_hash(eligible)
                                if eligible else None),
            "session_approvals": core.tools.list_session_approvals(),
            "isolation": _isolation_disclosure(),
        }

    @app.post("/api/operations/{op_id}/approve")
    async def approve_operation(op_id: str, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"operations/{op_id}/approve", actor, _stepup(request),
                   params={})  # op_id in resource; args pinned in core
        return await core.tools.approve_operation(op_id)

    @app.post("/api/operations/approve-batch")
    async def approve_batch(body: BatchApproveBody, request: Request,
                            actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core),
                            auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "operations/approve-batch", actor,
                   _stepup(request), params=_params(body))
        _require_not_emergency(core, "batch approval")
        return await core.tools.approve_batch(body.op_ids, body.plan_hash)

    @app.post("/api/operations/session-approvals")
    async def grant_session_approval(body: SessionApprovalBody,
                                     request: Request,
                                     actor: dict = Depends(get_actor),
                                     core: AgentCore = Depends(get_core),
                                     auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "operations/session-approvals", actor,
                   _stepup(request), params=_params(body))
        _require_not_emergency(core, "session approval grant")
        return core.tools.grant_session_approval(body.category,
                                                 body.ttl_seconds)

    @app.post("/api/operations/session-approvals/revoke")
    async def revoke_session_approval(body: SessionApprovalBody,
                                      request: Request,
                                      actor: dict = Depends(get_actor),
                                      core: AgentCore = Depends(get_core),
                                      auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "operations/session-approvals/revoke", actor,
                   _stepup(request), params=_params(body))
        return core.tools.revoke_session_approval(body.category)

    @app.post("/api/operations/{op_id}/decline")
    async def decline_operation(op_id: str, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"operations/{op_id}/decline", actor, _stepup(request),
                   params={})
        _require_not_emergency(core, "operation decline")
        core.tools.decline_operation(op_id)
        return {"ok": True}

    @app.post("/api/operations/{op_id}/resolve")
    async def resolve_operation(op_id: str, body: ResolveBody, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"operations/{op_id}/resolve", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "operation resolution")
        core.tools.resolve_review(op_id, body.resolution, body.result)
        return {"ok": True}

    @app.get("/api/tools")
    async def tools_list(actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core)):
        return core.tools.list_tools()[:500]

    @app.patch("/api/tools/{tool_name}")
    async def tool_permission(tool_name: str, body: ToolPermBody, request: Request,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("PATCH", f"tools/{tool_name}", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "tool permission changes")
        known = {t.get("name") for t in core.tools.list_tools()}
        if tool_name not in known:
            raise HTTPException(404, f"unknown tool {tool_name!r}")
        core.tools.set_permission(tool_name, body.allowed)
        return {"tool": tool_name, "allowed": body.allowed}

    # -- extensions: custom tools, skills, MCP servers -------------------
    # Mutations are force-sensitive (step-up; loopback auto-session
    # audited per Kai's localhost policy). Adding an MCP server only
    # persists config — execution requires explicit test/enable.

    @app.get("/api/extensions")
    async def extensions_overview(actor: dict = Depends(get_actor),
                                  core: AgentCore = Depends(get_core)):
        ext = core.extensions
        return {"tools": core.tools.list_tools()[:500],
                "custom_tools": ext.list_custom_tools(),
                "skills": ext.list_skills(),
                "mcp_servers": ext.list_mcp_servers()}

    @app.post("/api/extensions/custom-tools")
    async def custom_tool_add(body: CustomToolBody, request: Request,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "extensions/custom-tools", actor,
                   _stepup(request), force_sensitive=True,
                   params=_params(body))
        _require_not_emergency(core, "custom tool changes")
        return core.extensions.add_custom_tool(body.model_dump())

    @app.delete("/api/extensions/custom-tools/{name}")
    async def custom_tool_remove(name: str, request: Request,
                                 actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", f"extensions/custom-tools/{name}", actor,
                   _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "custom tool changes")
        return core.extensions.remove_custom_tool(name)

    @app.post("/api/extensions/skills")
    async def skill_add(body: SkillBody, request: Request,
                        actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "extensions/skills", actor, _stepup(request),
                   force_sensitive=True, params=_params(body))
        _require_not_emergency(core, "skill changes")
        return core.extensions.add_skill(body.name, body.description,
                                         body.instructions)

    @app.patch("/api/extensions/skills/{skill_id}")
    async def skill_update(skill_id: str, body: SkillPatchBody,
                           request: Request,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("PATCH", f"extensions/skills/{skill_id}", actor,
                   _stepup(request), force_sensitive=True,
                   params=_params(body))
        _require_not_emergency(core, "skill changes")
        return core.extensions.update_skill(
            skill_id, name=body.name, description=body.description,
            instructions=body.instructions, enabled=body.enabled)

    @app.delete("/api/extensions/skills/{skill_id}")
    async def skill_remove(skill_id: str, request: Request,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", f"extensions/skills/{skill_id}", actor,
                   _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "skill changes")
        return core.extensions.remove_skill(skill_id)

    @app.post("/api/extensions/mcp-servers")
    async def mcp_server_add(body: McpServerBody, request: Request,
                             actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core),
                             auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "extensions/mcp-servers", actor,
                   _stepup(request), force_sensitive=True,
                   params=_params(body))
        _require_not_emergency(core, "MCP server changes")
        return core.extensions.add_mcp_server(body.model_dump())

    @app.post("/api/extensions/mcp-servers/{name}/test")
    async def mcp_server_test(name: str, request: Request,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"extensions/mcp-servers/{name}/test", actor,
                   _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "MCP server connection")
        try:
            return await core.extensions.connect_mcp(
                name, persist_enabled=False)
        except Exception as exc:  # noqa: BLE001 — report, never 500
            raise HTTPException(502, f"MCP connection failed: {exc}")

    @app.post("/api/extensions/mcp-servers/{name}/enable")
    async def mcp_server_enable(name: str, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"extensions/mcp-servers/{name}/enable", actor,
                   _stepup(request), force_sensitive=True, params={})
        _require_not_emergency(core, "MCP server connection")
        try:
            return await core.extensions.connect_mcp(
                name, persist_enabled=True)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"MCP connection failed: {exc}")

    @app.post("/api/extensions/mcp-servers/{name}/disable")
    async def mcp_server_disable(name: str, request: Request,
                                 actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", f"extensions/mcp-servers/{name}/disable", actor,
                   _stepup(request), force_sensitive=True, params={})
        return await core.extensions.disable_mcp(name)

    @app.delete("/api/extensions/mcp-servers/{name}")
    async def mcp_server_remove(name: str, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("DELETE", f"extensions/mcp-servers/{name}", actor,
                   _stepup(request), force_sensitive=True, params={})
        return await core.extensions.remove_mcp(name)

    # -- security -----------------------------------------------------------------------------

    @app.post("/api/security/emergency-stop")
    async def emergency_stop(request: Request, actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core),
                             auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "security/emergency-stop", actor, _stepup(request), params={})
        # Propagate to a registered compute backend too, not just the
        # registry gate (in-flight backend ops kept running otherwise).
        from nova.compute.tools_integration import propagate_emergency_stop
        propagation = propagate_emergency_stop(core.tools)
        summary = propagation.get("registry_summary") or propagation
        core.db.execute("UPDATE sessions SET revoked = 1 WHERE revoked = 0")
        auth.clear_stepups()  # no nonce survives an emergency stop (M1)
        auth.audit(actor["session_hash"], "emergency_stop",
                   json.dumps(summary, default=str)[:500]
                   if isinstance(summary, dict) else "engaged")
        await core.event_bus.publish("notification", {"kind": "emergency_stop"})
        result: dict[str, Any] = {"ok": True}
        if isinstance(summary, dict):
            result.update(summary)
        result["compute_propagation"] = {
            k: propagation.get(k) for k in
            ("registry_stopped", "client_present", "client_stopped",
             "client_stop_scheduled",
             "errors") if k in propagation}
        return result

    @app.post("/api/security/emergency-stop/clear")
    async def emergency_stop_clear(request: Request, actor: dict = Depends(get_actor),
                                   core: AgentCore = Depends(get_core),
                                   auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "security/emergency-stop/clear", actor, _stepup(request),
                   params={})
        core.tools.clear_emergency_stop()
        auth.audit(actor["session_hash"], "emergency_stop_cleared", "cleared")
        return {"ok": True}

    @app.post("/api/consolidate")
    async def consolidate(body: ConsolidateBody, request: Request,
                          actor: dict = Depends(get_actor),
                          core: AgentCore = Depends(get_core),
                          auth: AuthorizationService = Depends(get_auth)):
        # Writes memories from model output: sensitive (M2).
        auth.check("POST", "consolidate", actor, _stepup(request),
                   params=_params(body))
        _require_not_emergency(core, "consolidation (model spend/memory writes)")
        stored = await core.consolidator.consolidate(body.conversation_id)
        return {"stored": stored}

    # -- SSE events -------------------------------------------------------------------------

    @app.get("/api/events", response_class=EventSourceResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
    async def events(request: Request, actor: dict = Depends(get_actor),
                     core: AgentCore = Depends(get_core)):
        queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAX)
        session_hash = actor["session_hash"]
        loop = asyncio.get_running_loop()

        def _enqueue(payload: dict) -> None:
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                logger.warning("SSE queue overflow; dropping event")

        def on_event(payload: dict) -> None:
            # EventBus runs sync handlers in a worker thread; asyncio.Queue
            # is not thread-safe, so hop back onto the loop thread.
            try:
                loop.call_soon_threadsafe(_enqueue, payload)
            except RuntimeError:  # loop closed during shutdown
                pass

        core.event_bus.subscribe("notification", on_event)
        core.event_bus.subscribe("conversation.turn", on_event)

        async def generator():
            try:
                yield {"event": "message",
                       "data": json.dumps({"kind": "connected"})}
                pending_fn = getattr(core, "pending_notifications", None)
                if callable(pending_fn):
                    for item in pending_fn()[:100]:
                        yield {"event": "message",
                               "data": json.dumps(item, default=str)}
                while True:
                    if await request.is_disconnected():
                        break
                    # Revocation/expiry must terminate established streams (M6).
                    if not _session_valid(core, session_hash):
                        break
                    try:
                        payload = await asyncio.wait_for(
                            queue.get(), timeout=SSE_RECHECK_S
                        )
                    except (asyncio.TimeoutError, TimeoutError):
                        continue
                    yield {"event": "message",
                           "data": json.dumps(payload, default=str)}
            finally:
                core.event_bus.unsubscribe("notification", on_event)
                core.event_bus.unsubscribe("conversation.turn", on_event)

        return EventSourceResponse(generator(), ping=15)

    # -- developer experience (Phase 7): jobs/diffs/logs/approvals/curation/
    # routing/costs/compute/explorer/terminal/history.  Session + step-up
    # dependencies are injected so auth semantics stay single-sourced here.
    from nova.file_dashboard import register_file_routes
    register_file_routes(
        app, get_actor=get_actor, get_core=get_core, get_auth=get_auth,
        stepup_header=_stepup, emergency_active=_emergency_active)
    from nova.dev_dashboard import register_dev_routes
    register_dev_routes(
        app, get_actor=get_actor, get_core=get_core, get_auth=get_auth,
        stepup_header=_stepup, emergency_active=_emergency_active)
    from nova.code_dashboard import register_code_routes
    register_code_routes(
        app, get_actor=get_actor, get_core=get_core, get_auth=get_auth,
        stepup_header=_stepup, emergency_active=_emergency_active)

    return app


def main() -> None:
    """Launcher: hard-binds 127.0.0.1 on the configured dashboard port (M7)."""
    import uvicorn

    from nova.core.agent_core import _default_base_dir
    config = AgentConfig.from_file(_default_base_dir() / "config" / "app.json")
    os.environ.setdefault("NOVA_BIND_HOST", "127.0.0.1")
    uvicorn.run(create_app(), host="127.0.0.1", port=config.dashboard_port)


run = main

if __name__ == "__main__":
    main()
