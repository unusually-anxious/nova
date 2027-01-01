"""Secure credential management.

The dashboard token is generated with a CSPRNG and only its PBKDF2 hash is
persisted. API keys come from the environment or a gitignored secrets file —
never from source code.

v1.1 (M10): the secrets file is written atomically — a temp file in the same
directory created with mode 0600 via os.open, fsynced, then os.replace()d —
so there is no write-then-chmod window where the API key sits in a
world-readable file, and a crash never leaves a torn file. A symlinked
secrets path is refused (writing through it could clobber an arbitrary file
the link points at). First-boot token generation is race-safe across
processes via an exclusive lock file: a concurrent creator wins, the loser
re-reads and refuses instead of overwriting the winner's token hash.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
from pathlib import Path


class MissingCredential(RuntimeError):
    pass


def _same_lock_file(first_stat, first_content, other_stat, other_content) -> bool:
    """True when *other* is the same lock file we inspected earlier.

    Inode reuse after unlink+recreate can make a fresh lock share the
    stale lock's inode, so identity also requires matching content and
    mtime.
    """
    if first_stat is None or other_stat is None:
        return False
    if first_content is None or other_content is None:
        return False
    return (
        (other_stat.st_ino, other_stat.st_dev)
        == (first_stat.st_ino, first_stat.st_dev)
        and other_stat.st_mtime_ns == first_stat.st_mtime_ns
        and other_stat.st_size == first_stat.st_size
        and other_content == first_content
    )


class SecretStore:
    PBKDF2_ITERATIONS = 200_000

    def __init__(self, secrets_path: str | Path = "config/secrets.json") -> None:
        self.secrets_path = Path(secrets_path)

    # -- secrets file ------------------------------------------------------

    def _check_parent(self) -> None:
        parent = self.secrets_path.parent
        if parent.is_symlink():
            raise RuntimeError(
                f"refusing secrets in symlinked directory {parent}")

    def _read(self) -> dict:
        self._check_parent()
        if self.secrets_path.is_symlink():
            raise RuntimeError(
                f"refusing to read secrets through symlink {self.secrets_path}")
        if not self.secrets_path.exists():
            return {}
        try:
            data = json.loads(self.secrets_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"secrets file {self.secrets_path} is not valid JSON") from exc
        if not isinstance(data, dict):
            # Never silently overwrite a corrupt/non-dict secrets file (B15).
            raise RuntimeError(
                f"secrets file {self.secrets_path} must contain a JSON object; "
                "refusing to overwrite it")
        return data

    def _write(self, data: dict) -> None:
        parent = self.secrets_path.parent
        self._check_parent()
        parent.mkdir(parents=True, exist_ok=True)
        self._check_parent()
        if self.secrets_path.is_symlink():
            raise RuntimeError(
                f"refusing to write secrets through symlink {self.secrets_path}"
            )
        payload = (json.dumps(data, indent=2) + "\n").encode("utf-8")
        # Temp file in the SAME directory (so os.replace is atomic on one
        # filesystem), created 0600 from the first byte.
        fd, tmp_name = tempfile.mkstemp(
            dir=str(parent), prefix=".secrets-", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            # os.fchmod does not exist on Windows; mkstemp already creates
            # the file 0600 on POSIX, and the post-replace chmod below
            # tightens the final path where supported.
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            fh = os.fdopen(fd, "wb")
            fd = None  # fh owns the descriptor now
            with fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            # Re-check right before the rename: never follow a symlink that
            # appeared (or was planted) at the target path.
            if self.secrets_path.is_symlink():
                raise RuntimeError(
                    f"refusing to write secrets through symlink {self.secrets_path}"
                )
            os.replace(tmp_path, self.secrets_path)
            os.chmod(self.secrets_path, 0o600)
            # Fsync the directory so the rename itself is durable.
            try:
                dir_fd = os.open(str(parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass  # directory fsync is best-effort (not on all platforms)
        finally:
            if fd is not None:
                # Error before os.fdopen took ownership: do not leak the fd.
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_path.unlink()
            except (FileNotFoundError, OSError):
                pass

    # -- API key ------------------------------------------------------------

    def _configured_api_key(self) -> str:
        env = str(os.environ.get("NOVA_API_KEY") or "").strip()
        if env:
            return env
        stored = self._read().get("api_key")
        return str(stored).strip() if stored else ""

    def has_api_key(self) -> bool:
        return bool(self._configured_api_key())

    def api_key_source(self) -> str:
        """Where the effective key comes from: environment|stored|none.

        Precedence (unchanged): a non-empty ``NOVA_API_KEY`` environment
        variable wins over the stored key in ``config/secrets.json``.
        Only the source is reported, never the key itself.
        """
        if str(os.environ.get("NOVA_API_KEY") or "").strip():
            return "environment"
        stored = self._read().get("api_key")
        if stored and str(stored).strip():
            return "stored"
        return "none"

    def has_stored_api_key(self) -> bool:
        stored = self._read().get("api_key")
        return bool(stored and str(stored).strip())

    def set_api_key(self, api_key: str) -> None:
        """Store *api_key* write-only (0600 via _write), preserving
        other secrets-file fields such as the dashboard token hash.

        The key is never logged or echoed; validation errors do not
        include the submitted value.
        """
        if not isinstance(api_key, str):
            raise ValueError("api_key must be a string")
        key = api_key.strip()
        if not key:
            raise ValueError("api_key must not be empty")
        if len(key) > 4096:
            raise ValueError("api_key is too long")
        if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F
               for ch in key):
            raise ValueError(
                "api_key must not contain whitespace or control characters")
        data = self._read()
        data["api_key"] = key
        self._write(data)

    def clear_api_key(self) -> bool:
        """Remove the stored key. Returns True if one was present.

        Does not affect ``NOVA_API_KEY``: if the environment variable
        is set it still wins (see api_key_source), which callers must
        surface rather than claiming the key is gone.
        """
        data = self._read()
        if "api_key" not in data:
            return False
        del data["api_key"]
        self._write(data)
        return True

    def get_api_key(self) -> str:
        key = self._configured_api_key()
        if not key:
            raise MissingCredential(
                "No AMD API key configured. Set NOVA_API_KEY or put "
                '{"api_key": "..."} in config/secrets.json.'
            )
        return key

    # -- dashboard token ----------------------------------------------------

    def _hash_token(self, token: str, salt_hex: str) -> str:
        digest = hashlib.pbkdf2_hmac(
            "sha256", token.encode("utf-8"), bytes.fromhex(salt_hex), self.PBKDF2_ITERATIONS
        )
        return digest.hex()

    def dashboard_token_exists(self) -> bool:
        return "dashboard_token_hash" in self._read()

    def ensure_dashboard_token(self) -> str:
        """Return the plaintext token, generating it on first boot.

        Race-safe: an O_EXCL lock file serializes creators across processes.
        If another process created the token first, this raises (the
        plaintext is unrecoverable by design) rather than overwriting it.
        """
        self._check_parent()
        self.secrets_path.parent.mkdir(parents=True, exist_ok=True)
        self._check_parent()
        # Refuse corrupt secrets before taking the lock/overwriting.
        self._read()
        lock_path = self.secrets_path.with_name(self.secrets_path.name + ".lock")
        deadline = time.monotonic() + 10.0
        while True:
            try:
                lock_fd = os.open(
                    str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                )
                break
            except FileExistsError:
                if self.dashboard_token_exists():
                    raise RuntimeError(
                        "Dashboard token already exists; the plaintext is not recoverable."
                    )
                # Stale-lock recovery: a lock older than 5s whose creator
                # never produced a token is presumed crashed/planted.
                # Atomically rename it aside (only one recoverer wins).
                try:
                    first_stat = lock_path.stat()
                    age = time.time() - first_stat.st_mtime
                except OSError:
                    first_stat = None
                    age = 0.0
                if age > 5.0 and first_stat is not None:
                    stale = lock_path.with_name(
                        lock_path.name + f".stale-{os.getpid()}")
                    try:
                        first_content = lock_path.read_bytes()
                    except OSError:
                        first_content = None
                    try:
                        # Re-check immediately before renaming. Inode/device
                        # alone is not enough: after unlink+recreate Linux
                        # may reuse the inode, so a fresh competitor lock
                        # can look like the stale one we aged. Content and
                        # mtime identify the file we actually inspected.
                        current = lock_path.stat()
                        try:
                            current_content = lock_path.read_bytes()
                        except OSError:
                            current_content = None
                        if not _same_lock_file(
                                first_stat, first_content, current,
                                current_content) \
                                or time.time() - current.st_mtime <= 5.0:
                            pass  # not the stale lock we inspected; wait
                        else:
                            os.rename(lock_path, stale)
                            moved = stale.stat()
                            try:
                                moved_content = stale.read_bytes()
                            except OSError:
                                moved_content = None
                            if not _same_lock_file(
                                    first_stat, first_content, moved,
                                    moved_content) \
                                    or time.time() - moved.st_mtime <= 5.0:
                                # Raced despite the recheck: we moved a
                                # fresh lock. Restore it if the path is
                                # free; never delete someone else's lock.
                                try:
                                    os.link(stale, lock_path)
                                    stale.unlink(missing_ok=True)
                                except OSError:
                                    pass
                            else:
                                stale.unlink(missing_ok=True)
                                continue
                    except OSError:
                        pass
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "timed out waiting for dashboard token creation lock"
                    )
                time.sleep(0.02)
        try:
            lock_stat = os.fstat(lock_fd)
            lock_identity = (lock_stat.st_ino, lock_stat.st_dev)
        except OSError:
            lock_identity = None
        try:
            os.write(lock_fd, f"{os.getpid()} {time.time():.0f}\n".encode())
            data = self._read()
            if "dashboard_token_hash" in data:
                raise RuntimeError(
                    "Dashboard token already exists; the plaintext is not recoverable."
                )
            token = secrets.token_urlsafe(32)
            salt = secrets.token_bytes(16).hex()
            data["dashboard_token_salt"] = salt
            data["dashboard_token_hash"] = self._hash_token(token, salt)
            self._write(data)
            return token
        finally:
            os.close(lock_fd)
            # Unlink only if the path still names *our* lock file; if a
            # successor created a fresh lock there, it is not ours to delete.
            try:
                current = lock_path.stat()
                if lock_identity is not None and \
                        (current.st_ino, current.st_dev) == lock_identity:
                    lock_path.unlink()
            except (FileNotFoundError, OSError):
                pass

    def verify_dashboard_token(self, token: str) -> bool:
        """Constant-time verify. Malformed stored salt/hash -> False, never raise.

        Note: this is CPU-bound (PBKDF2). Async callers must use
        verify_dashboard_token_async() so the event loop is not blocked (M5).
        """
        if not isinstance(token, str) or not token:
            return False
        try:
            data = self._read()
        except RuntimeError:
            return False
        salt = data.get("dashboard_token_salt")
        stored = data.get("dashboard_token_hash")
        if not isinstance(salt, str) or not isinstance(stored, str):
            return False
        if not salt or not stored:
            return False
        try:
            computed = self._hash_token(token, salt)
        except (ValueError, TypeError):
            # Non-hex salt, odd length, etc. — treat as no match.
            return False
        # Compare encoded bytes: compare_digest on str raises TypeError
        # for non-ASCII, and a corrupt stored hash must yield False.
        return hmac.compare_digest(
            computed.encode("utf-8", "surrogatepass"),
            stored.encode("utf-8", "surrogatepass"))

    async def verify_dashboard_token_async(self, token: str) -> bool:
        """Verify off the event loop (PBKDF2 must not block it, M5)."""
        return await asyncio.to_thread(self.verify_dashboard_token, token)
