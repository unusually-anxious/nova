"""Loopback auto-session: no step-up token popup; elsewhere step-up stays."""

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.dashboard import AgentState, create_app
from nova.credentials import SecretStore

TOKEN = "test-token"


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
    return tmp_ws


def _client(host="127.0.0.1"):
    return TestClient(create_app(), client=(host, 54321),
                      raise_server_exceptions=False)


def test_loopback_sensitive_action_no_token(seeded):
    with _client() as c:
        assert c.get("/api/settings").json()["auto_session"] is True
        # curiosity/generate was Kai's popup screenshot: sensitive, model
        # spend may 503 without a key, but must NOT demand step-up (403).
        r = c.post("/api/curiosity/generate", json={})
        assert r.status_code != 403, r.text
        # settings PATCH (sensitive) succeeds with no token at all
        r = c.patch("/api/settings", json={"autonomy_level": 2})
        assert r.status_code == 200, r.text
        # destructive file delete (force-sensitive) also no popup/token
        pid = c.post("/api/files/projects", json={"name": "Del"}).json()["id"]
        r = c.delete(f"/api/files/projects/{pid}")
        assert r.status_code == 200, r.text


def test_loopback_sensitive_action_audited(seeded):
    with _client() as c:
        c.patch("/api/settings", json={"autonomy_level": 3})
        core = dashboard_module._STATE.core
        rows = core.db.query(
            "SELECT detail FROM decision_log WHERE detail LIKE ?",
            ("%loopback_auto_session%",))
        assert rows, "sensitive auto-session action must be audited"


def test_require_login_flag_still_requires_stepup(seeded, monkeypatch):
    monkeypatch.setenv("NOVA_REQUIRE_LOGIN", "1")
    with _client() as c:
        assert c.patch("/api/settings",
                       json={"autonomy_level": 2}).status_code == 401
        assert c.post("/api/login", json={"token": TOKEN}).status_code == 200
        assert c.get("/api/settings").json()["auto_session"] is False
        r = c.patch("/api/settings", json={"autonomy_level": 2})
        assert r.status_code == 403  # step-up token still required


def test_non_loopback_still_requires_login_and_stepup(seeded):
    with _client("203.0.113.9") as c:
        assert c.patch("/api/settings",
                       json={"autonomy_level": 2}).status_code == 401
        assert c.post("/api/login", json={"token": TOKEN}).status_code == 200
        assert c.get("/api/settings").json()["auto_session"] is False
        r = c.patch("/api/settings", json={"autonomy_level": 2})
        assert r.status_code == 403


def test_csrf_origin_still_rejected_on_loopback(seeded):
    with _client() as c:
        r = c.patch("/api/settings", json={"autonomy_level": 2},
                    headers={"Origin": "http://evil.example"})
        assert r.status_code in (400, 403)
