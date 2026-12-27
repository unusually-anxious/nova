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


def test_blank_api_key_is_not_configured(secrets_file, monkeypatch):
    monkeypatch.setenv("NOVA_API_KEY", "   ")
    secrets_file.write_text('{"api_key": "  "}')
    store = SecretStore(secrets_file)
    assert not store.has_api_key()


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
    assert store.dashboard_token_exists()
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


# -- v1.1 hardening (M10) -------------------------------------------------------


def test_write_is_atomic_and_leaves_no_temp_files(secrets_file):
    store = SecretStore(secrets_file)
    store._write({"api_key": "k1"})
    store._write({"api_key": "k2"})
    assert store.get_api_key() == "k2"
    leftovers = [p.name for p in secrets_file.parent.iterdir()
                 if p.name != secrets_file.name]
    assert leftovers == [], f"temp/lock files left behind: {leftovers}"
    assert stat.S_IMODE(secrets_file.stat().st_mode) == 0o600


def test_write_refuses_symlink_target(secrets_file, tmp_ws):
    target = tmp_ws / "elsewhere.json"
    target.write_text('{"api_key": "original"}')
    secrets_file.symlink_to(target)
    store = SecretStore(secrets_file)
    with pytest.raises(RuntimeError, match="symlink"):
        store._write({"api_key": "clobber"})
    # The symlink target must be untouched.
    assert target.read_text() == '{"api_key": "original"}'


def test_ensure_token_refuses_symlink(secrets_file, tmp_ws):
    target = tmp_ws / "elsewhere.json"
    target.write_text("{}")
    secrets_file.symlink_to(target)
    with pytest.raises(RuntimeError, match="symlink"):
        SecretStore(secrets_file).ensure_dashboard_token()
    assert target.read_text() == "{}"


@pytest.mark.parametrize("data", [
    {"dashboard_token_salt": "not-hex!!", "dashboard_token_hash": "ab" * 32},
    {"dashboard_token_salt": "abc", "dashboard_token_hash": "ab" * 32},  # odd len
    {"dashboard_token_salt": 12345, "dashboard_token_hash": "ab" * 32},
    {"dashboard_token_salt": "ab" * 16, "dashboard_token_hash": 999},
    {"dashboard_token_salt": "", "dashboard_token_hash": ""},
    {"dashboard_token_hash": "ab" * 32},   # salt missing
    {"dashboard_token_salt": "ab" * 16},   # hash missing
])
def test_verify_malformed_stored_hash_returns_false(secrets_file, data):
    import json
    secrets_file.write_text(json.dumps(data))
    store = SecretStore(secrets_file)
    assert store.verify_dashboard_token("any-token") is False


def test_verify_corrupt_json_returns_false(secrets_file):
    secrets_file.write_text("not json{")
    assert SecretStore(secrets_file).verify_dashboard_token("x") is False


def test_concurrent_token_creation_single_winner(secrets_file):
    """Two racing creators: exactly one token is minted, never overwritten."""
    import threading

    results: dict[str, object] = {}

    def create(name: str) -> None:
        try:
            results[name] = SecretStore(secrets_file).ensure_dashboard_token()
        except RuntimeError as exc:
            results[name] = exc

    threads = [threading.Thread(target=create, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    tokens = [v for v in results.values() if isinstance(v, str)]
    errors = [v for v in results.values() if isinstance(v, RuntimeError)]
    assert len(tokens) == 1 and len(errors) == 1
    # The winner's token still verifies (the loser did not overwrite it).
    assert SecretStore(secrets_file).verify_dashboard_token(tokens[0])
    assert not list(secrets_file.parent.glob("*.lock"))


@pytest.mark.asyncio
async def test_verify_async_helper(secrets_file):
    store = SecretStore(secrets_file)
    token = store.ensure_dashboard_token()
    assert await store.verify_dashboard_token_async(token) is True
    assert await store.verify_dashboard_token_async("wrong") is False
