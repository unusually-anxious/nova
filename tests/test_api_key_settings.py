"""API-key settings UI backend: write-only key, SSRF-guarded base URL,
step-up on non-loopback/proxied, direct loopback without popup."""

from __future__ import annotations

import asyncio
import json
import stat
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import nova.api_key_settings as aks
import nova.dashboard as dashboard_module
from nova.config import AgentConfig
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

TOKEN = "dashboard-token-for-api-key-tests"
KEY = "sk-test-SECRETKEY-1234567890"


@pytest.fixture()
def seeded(tmp_ws, monkeypatch):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        TOKEN, data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    monkeypatch.delenv("NOVA_REQUIRE_LOGIN", raising=False)
    monkeypatch.delenv("NOVA_BIND_HOST", raising=False)
    monkeypatch.delenv("NOVA_API_KEY", raising=False)
    monkeypatch.delenv("NOVA_ALLOW_PROXIED_AUTO_SESSION", raising=False)
    return tmp_ws


def _client(host="127.0.0.1"):
    return TestClient(create_app(), client=(host, 54321),
                      raise_server_exceptions=False)


def _login(c, headers=None):
    r = c.post("/api/login", json={"token": TOKEN}, headers=headers or {})
    assert r.status_code == 200, r.text


def _stepup(c, method, resource, params, headers=None):
    r = c.post("/api/security/stepup", headers=headers or {}, json={
        "token": TOKEN, "method": method, "resource": resource,
        "params": params})
    assert r.status_code == 200, r.text
    assert KEY not in r.text
    return {**(headers or {}), "X-Nova-Stepup": r.json()["nonce"]}


BODY = {"provider": "amd-tokenlab",
        "base_url": "https://api.tokenlab.amd.com/v1",
        "model": "DeepSeek-V4.1-Flash", "api_key": KEY}
BINDING = {"provider": BODY["provider"], "base_url": BODY["base_url"],
           "model": BODY["model"], "api_key_set": True, "vision": False}


# -- base URL validation (SSRF) ----------------------------------------------

@pytest.mark.parametrize("provider,url", [
    ("amd-tokenlab", "http://api.tokenlab.amd.com/v1"),       # http remote
    ("openai", "https://127.0.0.1/v1"),                       # loopback
    ("openai", "https://localhost/v1"),
    ("openai", "https://[::1]/v1"),
    ("openai", "https://[::ffff:127.0.0.1]/v1"),              # mapped
    ("openai", "https://10.0.0.5/v1"),                        # private
    ("openai", "https://192.168.1.10/v1"),
    ("openai", "https://172.16.0.1/v1"),
    ("openai", "https://169.254.169.254/latest/meta-data"),   # metadata
    ("openai", "https://100.64.0.1/v1"),                      # CGNAT
    ("openai", "https://[fe80::1]/v1"),                       # link-local
    ("openai", "https://0.0.0.0/v1"),
    ("openai", "https://printer.local/v1"),
    ("openai", "https://db.internal/v1"),
    ("openai", "https://2130706433/v1"),                      # inet_aton form
    ("openai", "https://0x7f000001/v1"),
    ("openai", "https://user:pass@api.openai.com/v1"),        # credentials
    ("openai", "https://api.openai.com/v1?x=1"),              # query
    ("openai", "https://api.openai.com/v1#frag"),
    ("openai", "ftp://api.openai.com/v1"),
    ("openai", "not a url"),
    ("localhost", "http://192.168.1.10:11434/v1"),            # LAN != loopback
    ("localhost", "https://api.openai.com/v1"),               # must be loopback
    ("localhost", "http://example.com/v1"),
])
def test_validate_base_url_refuses(provider, url):
    with pytest.raises(aks.ApiKeySettingsError) as exc:
        aks.validate_base_url(provider, url)
    assert url not in str(exc.value)  # never echo submitted value


@pytest.mark.parametrize("provider,url,expected", [
    ("amd-tokenlab", "https://api.tokenlab.amd.com/v1",
     "https://api.tokenlab.amd.com/v1"),
    ("openai", "https://api.openai.com/v1/",
     "https://api.openai.com/v1"),
    ("openai", "https://api.openai.com/v1/chat/completions",
     "https://api.openai.com/v1"),
    ("custom", "https://8.8.8.8/v1", "https://8.8.8.8/v1"),
    ("localhost", "http://127.0.0.1:11434/v1",
     "http://127.0.0.1:11434/v1"),
    ("localhost", "http://localhost:11434/v1",
     "http://localhost:11434/v1"),
    ("localhost", "http://[::1]:11434/v1", "http://[::1]:11434/v1"),
    ("localhost", "https://127.0.0.1:8443/v1",
     "https://127.0.0.1:8443/v1"),
])
def test_validate_base_url_allows(provider, url, expected):
    assert aks.validate_base_url(provider, url) == expected


# -- SecretStore + save/clear (unit, fake core) --------------------------------

def _fake_core(tmp_path):
    (tmp_path / "config").mkdir(exist_ok=True)
    return SimpleNamespace(
        base_dir=tmp_path, config=AgentConfig(),
        secrets=SecretStore(tmp_path / "config" / "secrets.json"),
        model=SimpleNamespace(
            endpoint=None,
            set_endpoint=lambda url: None))


def test_save_persists_key_600_and_config(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("NOVA_API_KEY", raising=False)
    core = _fake_core(tmp_path)
    # Pre-existing config keys are preserved.
    (tmp_path / "config" / "app.json").write_text(
        json.dumps({"autonomy_level": 2, "timezone": "UTC"}))
    with caplog.at_level("INFO"):
        status = aks.save_settings(
            core, "openai", "https://api.openai.com/v1", "gpt-x", KEY)
    assert KEY not in json.dumps(status)
    assert KEY not in caplog.text
    assert status["configured"] is True
    assert status["key_source"] == "stored"
    assert status["provider"] == "openai" and status["model"] == "gpt-x"
    secrets_path = tmp_path / "config" / "secrets.json"
    assert json.loads(secrets_path.read_text())["api_key"] == KEY
    assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600
    app = json.loads((tmp_path / "config" / "app.json").read_text())
    assert app["provider"] == "openai"
    assert app["endpoint"] == "https://api.openai.com/v1"
    assert app["primary_model"] == "gpt-x"
    assert app["structured_model"] == "gpt-x"
    assert app["autonomy_level"] == 2  # preserved
    assert stat.S_IMODE(
        (tmp_path / "config" / "app.json").stat().st_mode) == 0o600
    # Live config applied; fallback/reasoning untouched.
    assert core.config.provider == "openai"
    assert core.config.primary_model == "gpt-x"
    assert core.config.fallback_model == "GLM-5.3-Flash"
    # Restart would load the same provider/endpoint/model.
    reloaded = AgentConfig.from_file(tmp_path / "config" / "app.json")
    assert (reloaded.provider, reloaded.endpoint, reloaded.primary_model) \
        == ("openai", "https://api.openai.com/v1", "gpt-x")


def test_save_empty_key_keeps_existing_and_clear_removes(tmp_path,
                                                         monkeypatch):
    monkeypatch.delenv("NOVA_API_KEY", raising=False)
    core = _fake_core(tmp_path)
    aks.save_settings(core, "amd-tokenlab",
                      "https://api.tokenlab.amd.com/v1",
                      "DeepSeek-V4.1-Flash", KEY)
    aks.save_settings(core, "amd-tokenlab",
                      "https://api.tokenlab.amd.com/v1",
                      "GLM-5.3-Flash", "")  # keep key, change model
    assert core.secrets.get_api_key() == KEY
    status = aks.clear_stored_key(core)
    assert status["removed_stored_key"] is True
    assert status["configured"] is False
    assert not core.secrets.has_api_key()
    assert aks.clear_stored_key(core)["removed_stored_key"] is False


def test_env_key_takes_precedence_and_survives_clear(tmp_path, monkeypatch):
    core = _fake_core(tmp_path)
    core.secrets.set_api_key(KEY)
    monkeypatch.setenv("NOVA_API_KEY", "env-key-wins")
    status = aks.settings_status(core.config, core.secrets)
    assert status["key_source"] == "environment"
    assert status["env_key_overrides"] is True
    assert "env-key-wins" not in json.dumps(status)
    status = aks.clear_stored_key(core)
    assert status["configured"] is True  # env still in effect, honestly
    assert core.secrets.get_api_key() == "env-key-wins"


def test_secret_store_rejects_bad_key_without_echo(tmp_path):
    store = SecretStore(tmp_path / "secrets.json")
    for bad in ("", "  ", "has space in it", "x" * 5000):
        with pytest.raises(ValueError) as exc:
            store.set_api_key(bad)
        if bad.strip():
            assert bad.strip() not in str(exc.value)


def test_redact():
    assert aks.redact(f"failed with {KEY} Bearer {KEY}", KEY) \
        == "failed with [redacted] Bearer [redacted]"


# -- test connection (mock transport) -------------------------------------------

def _run(coro):
    return asyncio.run(coro)


def test_connection_success_mock_no_key_leak(caplog):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["url"] = str(request.url)
        seen["host"] = request.headers.get("host")
        # Provider body echoes the key: must never be returned.
        return httpx.Response(200, json={"echo": KEY})

    with caplog.at_level("INFO"):
        result = _run(aks.test_connection(
            "openai", "https://api.openai.com/v1", "gpt-x", KEY,
            transport=httpx.MockTransport(handler),
            resolver=lambda host, port: ["93.184.216.34"]))
    assert result["ok"] is True and result["status_code"] == 200
    assert KEY not in json.dumps(result) and KEY not in caplog.text
    assert seen["auth"] == f"Bearer {KEY}"
    # Pinned to the validated IP, original Host preserved (no re-resolve).
    assert "93.184.216.34" in seen["url"]
    assert seen["host"] == "api.openai.com"


def test_connection_http_failure_and_redirect():
    for code in (401, 500, 302):
        result = _run(aks.test_connection(
            "localhost", "http://127.0.0.1:11434/v1", "llama", KEY,
            transport=httpx.MockTransport(
                lambda req, c=code: httpx.Response(
                    c, headers={"Location": "https://169.254.169.254/"},
                    text=KEY))))
        assert result["ok"] is False and result["status_code"] == code
        assert KEY not in json.dumps(result)


def test_connection_connect_error_and_timeout_bounded():
    def boom(request):
        raise httpx.ConnectError(f"refused {KEY}", request=request)

    result = _run(aks.test_connection(
        "localhost", "http://127.0.0.1:11434/v1", "llama", KEY,
        transport=httpx.MockTransport(boom)))
    assert result["ok"] is False and result["status_code"] is None
    assert KEY not in json.dumps(result)

    class Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            await asyncio.sleep(5)
            return httpx.Response(200, json={})

    started = time.monotonic()
    result = _run(aks.test_connection(
        "localhost", "http://127.0.0.1:11434/v1", "llama", KEY,
        transport=Slow(), timeout=0.2))
    assert time.monotonic() - started < 3.0  # bounded, not 5s
    assert result["ok"] is False and "timed out" in result["detail"]


def test_connection_dns_private_answer_refused():
    with pytest.raises(aks.ApiKeySettingsError):
        _run(aks.test_connection(
            "custom", "https://evil.example.com/v1", "m", KEY,
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200)),
            resolver=lambda host, port: ["10.0.0.1"]))


def test_connection_requires_key_and_valid_url():
    with pytest.raises(aks.ApiKeySettingsError):
        _run(aks.test_connection(
            "openai", "https://api.openai.com/v1", "gpt-x", ""))
    with pytest.raises(aks.ApiKeySettingsError):
        _run(aks.test_connection(
            "openai", "https://192.168.1.1/v1", "gpt-x", KEY))


# -- dashboard endpoints ---------------------------------------------------------

def test_loopback_save_status_clear_no_popup_no_echo(seeded):
    with _client() as c:
        r = c.get("/api/settings/api-key")
        assert r.status_code == 200 and r.json()["configured"] is False
        # Direct loopback auto-session: sensitive save, no step-up/token.
        r = c.put("/api/settings/api-key", json=BODY)
        assert r.status_code == 200, r.text
        assert KEY not in r.text
        assert r.json()["configured"] is True
        r = c.get("/api/settings/api-key")
        assert KEY not in r.text
        assert r.json()["provider"] == "amd-tokenlab"
        # Key persisted 0600; config persisted; live model repointed.
        secrets_path = seeded / "config" / "secrets.json"
        assert json.loads(secrets_path.read_text())["api_key"] == KEY
        assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600
        core = dashboard_module._STATE.core
        assert core.config.primary_model == "DeepSeek-V4.1-Flash"
        assert str(core.model._client.base_url).rstrip("/") \
            == "https://api.tokenlab.amd.com/v1"
        rows = core.db.query(
            "SELECT detail FROM decision_log WHERE action LIKE 'api_key%'")
        assert rows and all(KEY not in row["detail"] for row in rows)
        # /api/settings also never carries the key.
        assert KEY not in c.get("/api/settings").text
        # Clear (also no popup on loopback).
        r = c.post("/api/settings/api-key/clear", json={})
        assert r.status_code == 200 and r.json()["configured"] is False
        assert KEY not in r.text


def test_loopback_validation_errors_never_echo_key(seeded):
    with _client() as c:
        bad_url = dict(BODY, base_url="http://api.openai.com/v1")
        r = c.put("/api/settings/api-key", json=bad_url)
        assert r.status_code == 400 and KEY not in r.text
        # Key pasted into the base_url field must not bounce back.
        pasted = dict(BODY, base_url=KEY)
        r = c.put("/api/settings/api-key", json=pasted)
        assert r.status_code == 400 and KEY not in r.text
        # Oversized key -> 422 without echoing the submitted input.
        r = c.put("/api/settings/api-key",
                  json=dict(BODY, api_key=KEY + "x" * 5000))
        assert r.status_code == 422 and KEY not in r.text
        # SSRF literal refused at the API too.
        r = c.put("/api/settings/api-key", json=dict(
            BODY, provider="custom",
            base_url="https://169.254.169.254/v1"))
        assert r.status_code == 400 and KEY not in r.text


def test_non_loopback_requires_stepup_bound_to_params(seeded):
    with _client("203.0.113.9") as c:
        assert c.put("/api/settings/api-key",
                     json=BODY).status_code == 401
        _login(c)
        r = c.put("/api/settings/api-key", json=BODY)
        assert r.status_code == 403  # step-up required
        # Nonce bound to different params does not authorise this save.
        wrong = _stepup(c, "PUT", "/api/settings/api-key",
                        dict(BINDING, model="other-model"))
        r = c.put("/api/settings/api-key", json=BODY, headers=wrong)
        assert r.status_code == 403
        headers = _stepup(c, "PUT", "/api/settings/api-key", BINDING)
        r = c.put("/api/settings/api-key", json=BODY, headers=headers)
        assert r.status_code == 200, r.text
        assert KEY not in r.text
        # Clear and test are sensitive too.
        assert c.post("/api/settings/api-key/clear",
                      json={}).status_code == 403
        headers = _stepup(c, "POST", "/api/settings/api-key/clear", {})
        r = c.post("/api/settings/api-key/clear", json={},
                   headers=headers)
        assert r.status_code == 200 and r.json()["configured"] is False


def test_proxied_loopback_requires_login_and_stepup(seeded):
    proxy = {"X-Forwarded-For": "203.0.113.9"}
    with _client() as c:
        # Proxy headers: no auto-session even from loopback.
        assert c.get("/api/settings/api-key",
                     headers=proxy).status_code == 401
        _login(c, headers=proxy)
        r = c.put("/api/settings/api-key", json=BODY, headers=proxy)
        assert r.status_code == 403  # step-up, no loopback bypass
        headers = _stepup(c, "PUT", "/api/settings/api-key", BINDING,
                          headers=proxy)
        r = c.put("/api/settings/api-key", json=BODY, headers=headers)
        assert r.status_code == 200, r.text
        assert KEY not in r.text


def test_test_endpoint_uses_entered_or_configured_key(seeded, monkeypatch):
    calls = {}

    async def fake_test(provider, base_url, model, key, **kw):
        calls.update(provider=provider, base_url=base_url,
                     model=model, key=key)
        return {"ok": True, "provider": provider, "model": model,
                "status_code": 200, "latency_ms": 3,
                "detail": "connection ok"}

    monkeypatch.setattr(aks, "test_connection", fake_test)
    with _client() as c:
        r = c.post("/api/settings/api-key/test", json=BODY)
        assert r.status_code == 200 and r.json()["ok"] is True
        assert KEY not in r.text and calls["key"] == KEY
        # No entered key and none configured -> honest 400.
        r = c.post("/api/settings/api-key/test",
                   json=dict(BODY, api_key=""))
        assert r.status_code == 400 and KEY not in r.text
        # Save, then test with blank key uses the stored key.
        assert c.put("/api/settings/api-key",
                     json=BODY).status_code == 200
        r = c.post("/api/settings/api-key/test",
                   json=dict(BODY, api_key=""))
        assert r.status_code == 200 and calls["key"] == KEY
        assert KEY not in r.text


def test_env_precedence_reported_by_status(seeded, monkeypatch):
    monkeypatch.setenv("NOVA_API_KEY", "env-secret-value")
    with _client() as c:
        r = c.get("/api/settings/api-key")
        assert r.json()["configured"] is True
        assert r.json()["env_key_overrides"] is True
        assert "env-secret-value" not in r.text
        r = c.post("/api/settings/api-key/clear", json={})
        assert r.json()["configured"] is True  # env still wins
        assert "env-secret-value" not in r.text


def test_settings_ui_block_present_write_only():
    from pathlib import Path
    html = (Path(__file__).parent.parent / "nova" / "static"
            / "index.html").read_text(encoding="utf-8")
    for element_id in ("api-key-card", "api-key-provider",
                       "api-key-base-url", "api-key-model", "api-key-key",
                       "api-key-save-btn", "api-key-test-btn",
                       "api-key-clear-btn", "api-key-status"):
        assert f'id="{element_id}"' in html
    assert 'id="api-key-key" type="password"' in html
    assert "api_key_set" in html  # step-up binding excludes the key
    assert html.count("<script") == 1
    assert "innerHTML" not in html and "localStorage" not in html


def test_classify_and_emergency_stop_block(seeded):
    from nova.dashboard import AuthorizationService
    assert AuthorizationService.classify(
        "PUT", "settings/api-key") == "sensitive"
    assert AuthorizationService.classify(
        "POST", "settings/api-key/test") == "sensitive"
    assert AuthorizationService.classify(
        "POST", "settings/api-key/clear") == "sensitive"
    assert AuthorizationService.classify(
        "GET", "settings/api-key") == "read"
    with _client() as c:
        assert c.get("/api/settings/api-key").status_code == 200
        dashboard_module._STATE.core.db.set_setting("emergency_stop", "1")
        r = c.put("/api/settings/api-key", json=BODY)
        assert r.status_code == 403 and KEY not in r.text
        r = c.post("/api/settings/api-key/clear", json={})
        assert r.status_code == 403


def test_vision_toggle_persists_allowlist(seeded):
    with _client() as c:
        r = c.put("/api/settings/api-key", json={**BODY, "vision": True})
        assert r.status_code == 200, r.text
        assert r.json()["vision_supported"] is True
        cfg = json.loads((seeded / "config" / "app.json").read_text())
        assert cfg["vision_models"] == [BODY["model"]]
        r = c.put("/api/settings/api-key", json={**BODY, "vision": False})
        assert r.json()["vision_supported"] is False
        cfg = json.loads((seeded / "config" / "app.json").read_text())
        assert cfg["vision_models"] == []
