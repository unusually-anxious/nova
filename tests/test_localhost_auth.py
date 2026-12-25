"""Localhost auto-session: loopback only, flag re-enables login,
Host/Origin/CSRF retained, step-up still token-verified."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.dashboard import AgentState, create_app
from nova.credentials import SecretStore

DASHBOARD_TOKEN = "test-dashboard-token-123"


@pytest.fixture()
def seeded(tmp_ws, monkeypatch):
    path = tmp_ws / "config" / "secrets.json"
    store = SecretStore(path)
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    monkeypatch.delenv("NOVA_REQUIRE_LOGIN", raising=False)
    monkeypatch.delenv("NOVA_BIND_HOST", raising=False)
    return tmp_ws


def _client(host="127.0.0.1"):
    return TestClient(create_app(), client=(host, 54321),
                      raise_server_exceptions=False)


def test_loopback_auto_session_no_signin(seeded):
    with _client() as c:
        assert c.get("/api/settings").status_code == 200
        assert c.get("/api/memories").status_code == 200


def test_non_loopback_client_rejected(seeded):
    with _client("203.0.113.9") as c:
        assert c.get("/api/settings").status_code == 401


def test_require_login_flag_reenables_token_login(seeded, monkeypatch):
    monkeypatch.setenv("NOVA_REQUIRE_LOGIN", "1")
    with _client() as c:
        assert c.get("/api/settings").status_code == 401
        resp = c.post("/api/login", json={"token": DASHBOARD_TOKEN})
        assert resp.status_code == 200
        assert c.get("/api/settings").status_code == 200


def test_non_loopback_bind_requires_login(seeded, monkeypatch):
    monkeypatch.setenv("NOVA_BIND_HOST", "0.0.0.0")
    with _client() as c:
        assert c.get("/api/settings").status_code == 401


def test_csrf_and_host_checks_retained(seeded):
    with _client() as c:
        # Cross-origin mutation rejected even with auto-session.
        resp = c.post("/api/chat", json={"message": "hi"},
                      headers={"Origin": "https://evil.example"})
        assert resp.status_code == 403
        # DNS-rebinding style Host rejected by TrustedHost.
        resp = c.get("/api/settings", headers={"Host": "evil.example"})
        assert resp.status_code == 400


def test_stepup_still_requires_token(seeded):
    with _client() as c:
        # Sensitive step-up minting still verifies the dashboard token.
        bad = c.post("/api/security/stepup", json={
            "token": "wrong", "method": "POST",
            "resource": "goals/x/approve", "params": {}})
        assert bad.status_code == 401
        good = c.post("/api/security/stepup", json={
            "token": DASHBOARD_TOKEN, "method": "POST",
            "resource": "goals/x/approve", "params": {}})
        assert good.status_code == 200
        assert good.json()["nonce"]


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "::ffff:127.0.0.1",
                                  "127.0.0.2"])
def test_loopback_variants_auto_session(seeded, host):
    with _client(host) as c:
        assert c.get("/api/settings").status_code == 200


def test_stale_cookie_does_not_block_auto_session(seeded):
    # Kai's Termux case: browser holds a revoked/unknown session cookie.
    with _client() as c:
        c.cookies.set("nova_session", "stale-revoked-token")
        assert c.get("/api/settings").status_code == 200


def test_stale_cookie_non_loopback_still_401(seeded):
    with _client("203.0.113.9") as c:
        c.cookies.set("nova_session", "stale-revoked-token")
        assert c.get("/api/settings").status_code == 401


def test_stale_cookie_require_login_still_401(seeded, monkeypatch):
    monkeypatch.setenv("NOVA_REQUIRE_LOGIN", "1")
    with _client() as c:
        c.cookies.set("nova_session", "stale-revoked-token")
        assert c.get("/api/settings").status_code == 401


def test_login_error_rendering_no_object_object():
    html = (dashboard_module.Path(dashboard_module.__file__).parent
            / "static" / "index.html").read_text(encoding="utf-8")
    assert "errText(d, \"sign-in failed\")" in html
    assert 'd.detail || "sign-in failed"' not in html
