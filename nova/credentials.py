"""Secure credential management.

The dashboard token is generated with a CSPRNG and only its PBKDF2 hash is
persisted. API keys come from the environment or a gitignored secrets file —
never from source code.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path


class MissingCredential(RuntimeError):
    pass


class SecretStore:
    PBKDF2_ITERATIONS = 200_000

    def __init__(self, secrets_path: str | Path = "config/secrets.json") -> None:
        self.secrets_path = Path(secrets_path)

    # -- secrets file ------------------------------------------------------

    def _read(self) -> dict:
        if not self.secrets_path.exists():
            return {}
        try:
            data = json.loads(self.secrets_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"secrets file {self.secrets_path} is not valid JSON") from exc
        return data if isinstance(data, dict) else {}

    def _write(self, data: dict) -> None:
        self.secrets_path.parent.mkdir(parents=True, exist_ok=True)
        self.secrets_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.chmod(self.secrets_path, 0o600)

    # -- API key ------------------------------------------------------------

    def has_api_key(self) -> bool:
        return bool(os.environ.get("NOVA_API_KEY")) or bool(self._read().get("api_key"))

    def get_api_key(self) -> str:
        key = os.environ.get("NOVA_API_KEY") or self._read().get("api_key")
        if not key:
            raise MissingCredential(
                "No AMD API key configured. Set NOVA_API_KEY or put "
                '{"api_key": "..."} in config/secrets.json.'
            )
        return str(key)

    # -- dashboard token ----------------------------------------------------

    def _hash_token(self, token: str, salt_hex: str) -> str:
        digest = hashlib.pbkdf2_hmac(
            "sha256", token.encode("utf-8"), bytes.fromhex(salt_hex), self.PBKDF2_ITERATIONS
        )
        return digest.hex()

    def dashboard_token_exists(self) -> bool:
        return "dashboard_token_hash" in self._read()

    def ensure_dashboard_token(self) -> str:
        """Return the plaintext token, generating it on first boot."""
        data = self._read()
        if "dashboard_token_hash" in data:
            raise RuntimeError("Dashboard token already exists; the plaintext is not recoverable.")
        token = secrets.token_urlsafe(32)
        salt = secrets.token_bytes(16).hex()
        data["dashboard_token_salt"] = salt
        data["dashboard_token_hash"] = self._hash_token(token, salt)
        self._write(data)
        return token

    def verify_dashboard_token(self, token: str) -> bool:
        data = self._read()
        salt = data.get("dashboard_token_salt")
        stored = data.get("dashboard_token_hash")
        if not salt or not stored:
            return False
        return hmac.compare_digest(self._hash_token(token, salt), stored)
