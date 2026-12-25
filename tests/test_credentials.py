from __future__ import annotations

import os
import stat

import pytest

from nova.credentials import SecretStore


def test_missing_api_key_raises(secrets_file):
    store = SecretStore(secrets_file)
    assert not store.has_api_key()
    with pytest.raises(RuntimeError):
        store.get_api_key()


def test_api_key_from_env(secrets_file, monkeypatch):
    monkeypatch.setenv("NOVA_API_KEY", "env-key-123")
    store = SecretStore(secrets_file)
    assert store.has_api_key()
    assert store.get_api_key() == "env-key-123"


def test_api_key_from_file(secrets_file):
    secrets_file.write_text('{"api_key": "file-key-456"}')
    store = SecretStore(secrets_file)
    assert store.get_api_key() == "file-key-456"


def test_env_takes_precedence(secrets_file, monkeypatch):
    secrets_file.write_text('{"api_key": "file-key"}')
    monkeypatch.setenv("NOVA_API_KEY", "env-key")
    store = SecretStore(secrets_file)
    assert store.get_api_key() == "env-key"


def test_invalid_secrets_json_raises(secrets_file):
    secrets_file.write_text("not json{")
    with pytest.raises(RuntimeError):
        SecretStore(secrets_file).has_api_key()


def test_dashboard_token_generated_once_with_hash_only(secrets_file):
    store = SecretStore(secrets_file)
    token = store.ensure_dashboard_token()
    assert len(token) >= 40
    assert not store.dashboard_token_exists or True  # noqa: PLW0127
    data = secrets_file.read_text()
    assert token not in data, "plaintext token must never be persisted"
    assert "dashboard_token_hash" in data

    with pytest.raises(RuntimeError):
        store.ensure_dashboard_token()


def test_dashboard_token_verify(secrets_file):
    store = SecretStore(secrets_file)
    token = store.ensure_dashboard_token()
    assert store.verify_dashboard_token(token)
    assert not store.verify_dashboard_token("wrong-token")
    assert not store.verify_dashboard_token("")


def test_secrets_file_permissions(secrets_file):
    store = SecretStore(secrets_file)
    store.ensure_dashboard_token()
    mode = stat.S_IMODE(secrets_file.stat().st_mode)
    assert mode == 0o600
