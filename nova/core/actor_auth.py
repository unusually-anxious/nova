"""Authenticated actor identity (F-B7).

Historically every trust boundary in NOVA took a bare ``actor="user"``
string asserted by the caller.  Any code path -- including one steered
by model output or external content -- could assert it, laundering
agent actions as user actions (memory provenance, dev-memory approval,
tool gates).

This module replaces assertion with proof:

* :class:`ActorAuthority` holds a server-side secret (never exposed to
  the model, tool arguments, or external content) and mints short-lived
  HMAC-signed actor tokens bound to a kind, an origin, and optionally a
  dashboard session.
* Boundaries that have an authority configured REQUIRE a valid token
  for privileged kinds (``user`` and ``user_delegated``).  A bare
  string, a forged token, an expired token, or a token minted for a
  different kind is refused.
* ``user_delegated`` is the chat-tool-loop kind: the model chooses the
  tool, but the server mints the token only inside an authenticated
  user conversation, so low/medium tools run at the user's request
  while sensitive tools still need approval -- and the audit log no
  longer claims the user personally executed a model-chosen call.

Localhost policy is unchanged: loopback auto-session still needs no
sign-in or popups.  The dashboard mints actor tokens server-side after
its existing session/step-up checks; the user sees no new friction.

Threat model honesty: this stops model/external-content forgery and
accidental actor laundering between subsystems.  It does not stop
another process running as the same OS user who can read the secret
file -- that needs OS isolation (A1), not tokens.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

ACTOR_KINDS = ("user", "user_delegated", "agent", "system")
PRIVILEGED_KINDS = ("user", "user_delegated")
DEFAULT_TTL_SECONDS = 3600
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")


def _hex_text_secret(data: bytes) -> bytes | None:
    """Return hex/text secret bytes, stripping only a trailing newline.

    New secret files store ``secrets.token_hex(...)`` plus a newline.
    Raw binary secrets from older installs are left unchanged.
    """
    text = data
    if text.endswith(b"\n"):
        text = text[:-1]
        if text.endswith(b"\r"):
            text = text[:-1]
    if len(text) >= 64 and len(text) % 2 == 0 and all(
            b in _HEX_DIGITS for b in text):
        return text
    return None


class ActorAuthError(PermissionError):
    """Actor proof missing, forged, expired, or for the wrong kind."""


@dataclass(frozen=True)
class ActorIdentity:
    kind: str
    origin: str
    authenticated: bool
    session_id: str | None = None
    expires_at: float | None = None

    @property
    def is_user(self) -> bool:
        return self.kind == "user" and self.authenticated


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class ActorAuthority:
    """Mints and verifies HMAC-signed actor tokens."""

    def __init__(self, secret: bytes | str):
        if isinstance(secret, str):
            secret = secret.encode("utf-8")
        if len(secret) < 32:
            raise ValueError("actor authority secret must be >= 32 bytes")
        self._secret = secret

    @classmethod
    def from_secret_file(cls, path: str | Path) -> "ActorAuthority":
        """Load or create a 0600 secret file (Termux-safe, no /tmp)."""
        p = Path(path)
        if p.exists():
            data = p.read_bytes()
            hex_secret = _hex_text_secret(data)
            # Existing raw-byte installs must keep the exact file
            # contents: strip() would drop leading/trailing whitespace
            # bytes and invalidate tokens minted before reload.
            secret = hex_secret if hex_secret is not None else data
            if len(secret) >= 32:
                return cls(secret)
        p.parent.mkdir(parents=True, exist_ok=True)
        secret = secrets.token_bytes(48).hex().encode("ascii")
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(secret + b"\n")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        tmp.replace(p)
        try:
            p.chmod(0o600)
        except OSError:
            pass
        return cls(secret)

    def mint(self, kind: str, origin: str, *,
             session_id: str | None = None,
             ttl_seconds: int = DEFAULT_TTL_SECONDS) -> str:
        if kind not in ACTOR_KINDS:
            raise ValueError(f"unknown actor kind {kind!r}")
        if not origin or not isinstance(origin, str):
            raise ValueError("actor origin is required")
        payload = {
            "kind": kind, "origin": origin, "session": session_id,
            "exp": int(time.time()) + int(ttl_seconds),
            "nonce": secrets.token_hex(8),
        }
        body = _b64(json.dumps(payload, sort_keys=True,
                               separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(self._secret, body.encode("ascii"),
                       hashlib.sha256).hexdigest()
        return f"nova-actor-v1.{body}.{sig}"

    def verify(self, token: str | None, *,
               required_kind: str | None = None) -> ActorIdentity:
        if not token or not isinstance(token, str):
            raise ActorAuthError("actor token required")
        parts = token.split(".")
        if len(parts) != 3 or parts[0] != "nova-actor-v1":
            raise ActorAuthError("malformed actor token")
        body, sig = parts[1], parts[2]
        expected = hmac.new(self._secret, body.encode("ascii"),
                            hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ActorAuthError("invalid actor token (forgery rejected)")
        try:
            payload = json.loads(_unb64(body).decode("utf-8"))
        except Exception as exc:
            raise ActorAuthError("malformed actor token payload") from exc
        kind = payload.get("kind")
        if kind not in ACTOR_KINDS:
            raise ActorAuthError(f"unknown actor kind {kind!r}")
        if required_kind is not None and kind != required_kind:
            raise ActorAuthError(
                f"actor token is for {kind!r}, not {required_kind!r}")
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or time.time() > float(exp):
            raise ActorAuthError("actor token expired")
        return ActorIdentity(
            kind=kind, origin=str(payload.get("origin") or "unknown"),
            authenticated=True, session_id=payload.get("session"),
            expires_at=float(exp))

    def require(self, actor: str, token: str | None) -> ActorIdentity:
        """Verify proof for a claimed actor kind.

        Privileged kinds always need a valid token.  ``agent``/``system``
        may run tokenless (they are the least-privilege default), but a
        presented token must still verify and match the claim.
        """
        if actor not in ACTOR_KINDS:
            raise ActorAuthError(f"unknown actor {actor!r}")
        if actor in PRIVILEGED_KINDS:
            return self.verify(token, required_kind=actor)
        if token:
            return self.verify(token, required_kind=actor)
        return ActorIdentity(kind=actor, origin="unauthenticated",
                             authenticated=False)
