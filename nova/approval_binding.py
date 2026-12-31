"""Exact-parameter approval binding + local approver signing (v1.3 A7).

An approval is only valid for the exact canonical parameters, workspace
and ceiling it was minted for.  Approver records are HMAC-signed with a
local key file (0600); a record whose approver string was merely typed
by the caller -- unsigned, or signed with another key -- is forgery and
must be rejected fail-closed.

Honest limit: HMAC is symmetric.  Anyone who can read the 0600 key file
(same OS user) can mint.  The boundary this creates is against
agent/guest-side callers and other OS users who cannot read the key,
not against code already running as the approver's user.  That is why
the key lives outside any workspace, at 0600, and is never passed via
environment or argv.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
from pathlib import Path
from typing import Any, Optional, Union
import contextvars

PathLike = Union[str, "os.PathLike[str]"]


class ApprovalBindingError(ValueError):
    """Params cannot be canonically bound, or a signature is invalid."""


def _canonical(value: Any, path: str = "params") -> Any:
    """Strict JSON-canonical form; anything ambiguous is refused.

    Only None/bool/int/finite-float/str/list/dict(str keys) bind.
    Tuples, sets, bytes, custom objects, NaN/inf and non-string dict
    keys are rejected rather than stringified (``default=str`` would
    let distinct parameter sets collide on one hash).
    """
    if value is None or type(value) is bool or type(value) is str:
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ApprovalBindingError(f"{path}: non-finite number")
        return value
    if type(value) is list:
        return [_canonical(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if type(value) is dict:
        out = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ApprovalBindingError(f"{path}: non-string key {key!r}")
            out[key] = _canonical(item, f"{path}.{key}")
        return out
    raise ApprovalBindingError(
        f"{path}: {type(value).__name__} is not canonically bindable")


def canonical_json(value: Any) -> str:
    return json.dumps(_canonical(value), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True)


def canonical_params_hash(params: Any) -> str:
    """SHA-256 of the canonical JSON of *params* (exact binding)."""
    return hashlib.sha256(canonical_json(params).encode("utf-8")).hexdigest()


def validate_ceiling(ceiling: Any, what: str = "ceiling") -> Optional[float]:
    if ceiling is None:
        return None
    if isinstance(ceiling, bool) or not isinstance(ceiling, (int, float)):
        raise ApprovalBindingError(f"{what} must be a finite number >= 0")
    try:
        value = float(ceiling)
    except (OverflowError, ValueError):
        raise ApprovalBindingError(
            f"{what} must be a finite number >= 0") from None
    if not math.isfinite(value) or value < 0:
        raise ApprovalBindingError(f"{what} must be a finite number >= 0")
    return value


def validate_workspace_id(workspace_id: Any) -> str:
    if not isinstance(workspace_id, str) or not workspace_id.strip() \
            or len(workspace_id) > 512 or "\x00" in workspace_id:
        raise ApprovalBindingError("workspace_id must be a non-empty string")
    return workspace_id


# ----------------------------------------------------------------------
# Local approver key (0600, outside any workspace)
# ----------------------------------------------------------------------

def default_approval_key_path() -> Path:
    override = os.environ.get("NOVA_APPROVAL_KEY_PATH")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "nova" / "approval.key"
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state).expanduser() if state else \
        Path.home() / ".local" / "state"
    return base / "nova" / "approval.key"


def load_or_create_approval_key(path: Optional[PathLike] = None) -> bytes:
    """Return the approver HMAC key, creating it 0600 if absent.

    An existing key file with group/world permissions is refused
    (fail closed) rather than silently used or chmodded: widened
    permissions mean the approver boundary may already be gone.
    """
    key_path = Path(path).expanduser() if path is not None \
        else default_approval_key_path()
    if key_path.is_symlink() or key_path.exists():
        if key_path.is_symlink() or not key_path.is_file():
            raise ApprovalBindingError(
                f"approval key {key_path} is not a regular file")
        if os.name == "posix" and key_path.stat().st_mode & 0o077:
            raise ApprovalBindingError(
                f"approval key {key_path} must be 0600 "
                f"(mode {oct(key_path.stat().st_mode & 0o777)})")
        raw = key_path.read_bytes().strip()
        try:
            key = bytes.fromhex(raw.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            key = raw
        if len(key) < 32:
            raise ApprovalBindingError("approval key is too short (<32 bytes)")
        return key
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(key_path.parent, 0o700)
        except OSError:
            pass
    key = secrets.token_bytes(32)
    # O_EXCL so two racing creators cannot overwrite each other's key.
    fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, key.hex().encode("ascii") + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)
    if os.name == "posix":
        os.chmod(key_path, 0o600)
    return key


def _key_bytes(key: Union[bytes, str]) -> bytes:
    if isinstance(key, str):
        encoded = key.encode("utf-8")
        if len(encoded) < 16:
            raise ApprovalBindingError("approval signing key too short")
        return encoded
    if not isinstance(key, (bytes, bytearray)) or len(key) < 16:
        raise ApprovalBindingError("approval signing key too short")
    return bytes(key)


def sign_payload(key: Union[bytes, str], payload: dict) -> str:
    """HMAC-SHA256 hex over the canonical JSON of *payload*."""
    return hmac.new(_key_bytes(key), canonical_json(payload).encode("utf-8"),
                    hashlib.sha256).hexdigest()


def verify_payload(key: Union[bytes, str], payload: dict,
                   signature: Any) -> bool:
    if not isinstance(signature, str) or not signature:
        return False
    try:
        expected = sign_payload(key, payload)
    except ApprovalBindingError:
        return False
    return hmac.compare_digest(
        signature.encode("utf-8", "surrogatepass"), expected.encode("ascii"))


__all__ = [
    "ApprovalBindingError", "canonical_json", "canonical_params_hash",
    "validate_ceiling", "validate_workspace_id",
    "default_approval_key_path", "load_or_create_approval_key",
    "sign_payload", "verify_payload",
    "set_approved_operation", "clear_approved_operation", "approved_for",
    "approved_operation_args",
]


# ----------------------------------------------------------------------
# Approved-operation context (chat network/install, 2026-12-31)
# ----------------------------------------------------------------------
# Set ONLY by ToolRegistry.approve_operation around handler execution,
# bound to the exact {tool_name, args} hash queued for approval.  A
# handler that needs per-action approval (network/install) checks this
# hash against its own exact parameters; direct/model calls have no
# context and are refused.  ContextVar so concurrent approvals in
# other tasks/threads cannot leak into this execution.
_approved_op_hash: contextvars.ContextVar = contextvars.ContextVar(
    "nova_approved_op_hash", default=None)


def set_approved_operation(tool_name: str, args: dict):
    """Mark this execution as Kai-approved for exact tool+args."""
    return _approved_op_hash.set((
        canonical_params_hash({"tool_name": tool_name, "args": args}),
        tool_name, canonical_json(args)))


def clear_approved_operation(token) -> None:
    _approved_op_hash.reset(token)


def approved_for(tool_name: str, args: dict) -> bool:
    current = _approved_op_hash.get()
    if not current:
        return False
    try:
        expected = canonical_params_hash(
            {"tool_name": tool_name, "args": args})
    except ApprovalBindingError:
        return False
    return hmac.compare_digest(current[0], expected)


def approved_operation_args(tool_name: str):
    """Exact approved args dict for *tool_name*, or None.

    Lets a handler verify the exact argv Kai approved even when
    optional arguments were omitted at queue time.
    """
    current = _approved_op_hash.get()
    if not current or current[1] != tool_name:
        return None
    return json.loads(current[2])
