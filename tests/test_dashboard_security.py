"""v1.1 dashboard security tests (M1-M8, M12, L1, L6).

Covers step-up binding/reuse/caps, sensitive reclassification, cookie-only
login, per-source rate limiting, session absolute cap, unauthenticated
health leaks nothing (core starts eagerly in lifespan), security headers / Host / Origin checks, activity limits + actor
masking, export/purge privacy, new preference/curiosity/reminder/
contradiction routes, usage summary, and known-error mapping.
"""

from __future__ import annotations

import datetime as dt
import re
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

DASHBOARD_TOKEN = "test-dashboard-token-abcdef"


@pytest.fixture()
def seeded_secrets(tmp_ws):
    path = tmp_ws / "config" / "secrets.json"
    store = SecretStore(path)
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    return path


@pytest.fixture()
def client(tmp_ws, seeded_secrets, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


def _login(client) -> dict:
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text
    return {}


def _stepup(client, method: str, resource: str, params=None,
            ceiling=None) -> dict:
    resp = client.post("/api/security/stepup", json={
        "token": DASHBOARD_TOKEN, "method": method, "resource": resource,
        "params": params or {}, "ceiling": ceiling})
    assert resp.status_code == 200, resp.text
    return {"X-Nova-Stepup": resp.json()["nonce"]}


def _core():
    return dashboard_module._STATE.core


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class TestCookieOnlyLogin:
    def test_login_response_has_no_session_token(self, client):
        resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
        assert resp.status_code == 200
        assert "session_token" not in resp.json()
        cookie = resp.headers["set-cookie"]
        assert "nova_session=" in cookie
        assert "httponly" in cookie.lower()
        assert "samesite=strict" in cookie.lower()

    def test_cookie_authenticates_and_bearer_still_accepted(self, client):
        _login(client)
        assert client.get("/api/memories").status_code == 200
        token = client.cookies.get("nova_session")
        client.cookies.clear()
        assert client.get("/api/memories").status_code == 401
        bearer = {"Authorization": f"Bearer {token}"}
        assert client.get("/api/memories", headers=bearer).status_code == 200

    def test_logout_clears_cookie_audits_and_clears_stepups(self, client):
        _login(client)
        _stepup(client, "PATCH", "/api/settings",
                params={"autonomy_level": 2}, ceiling=2)
        assert dashboard_module._STATE.auth._stepup  # one outstanding nonce
        resp = client.post("/api/logout")
        assert resp.status_code == 200
        assert "nova_session=" in resp.headers.get("set-cookie", "")
        assert dashboard_module._STATE.auth._stepup == {}
        assert client.get("/api/memories").status_code == 401
        _login(client)
        actions = [r["action"] for r in client.get("/api/activity").json()]
        assert "logout" in actions


class TestStepupBinding:
    def test_nonce_bound_to_resource_and_method(self, client):
        _login(client)
        wrong_resource = _stepup(client, "PATCH", "/api/tools/note_write")
        assert client.patch("/api/settings", headers=wrong_resource,
                            json={"autonomy_level": 2}).status_code == 403
        wrong_method = _stepup(client, "POST", "/api/settings")
        assert client.patch("/api/settings", headers=wrong_method,
                            json={"autonomy_level": 2}).status_code == 403
        right = _stepup(client, "PATCH", "/api/settings",
                        params={"autonomy_level": 2}, ceiling=2)
        assert client.patch("/api/settings", headers=right,
                            json={"autonomy_level": 2}).status_code == 200

    def test_nonce_bound_to_session(self, client):
        _login(client)
        nonce = _stepup(client, "PATCH", "/api/settings",
                        params={"autonomy_level": 2}, ceiling=2)
        with TestClient(client.app) as other:
            _login(other)  # different session, same dashboard token
            assert other.patch("/api/settings", headers=nonce,
                               json={"autonomy_level": 2}).status_code == 403
            own = _stepup(other, "PATCH", "/api/settings",
                          params={"autonomy_level": 2}, ceiling=2)
            assert other.patch("/api/settings", headers=own,
                               json={"autonomy_level": 2}).status_code == 200

    def test_outstanding_nonce_cap_evicts_oldest(self, client):
        _login(client)
        nonces = [_stepup(client, "PATCH", "/api/settings",
                          params={"autonomy_level": 2}, ceiling=2)
                  for _ in range(4)]
        # Cap is 3 per session: the first was evicted by the fourth.
        assert client.patch("/api/settings", headers=nonces[0],
                            json={"autonomy_level": 2}).status_code == 403
        assert client.patch("/api/settings", headers=nonces[3],
                            json={"autonomy_level": 2}).status_code == 200

    def test_emergency_stop_clears_all_stepups(self, client):
        _login(client)
        _stepup(client, "PATCH", "/api/settings",
                params={"autonomy_level": 2}, ceiling=2)
        stop = _stepup(client, "POST", "/api/security/emergency-stop")
        assert client.post("/api/security/emergency-stop",
                           headers=stop).status_code == 200
        assert dashboard_module._STATE.auth._stepup == {}
        # Sessions revoked too.
        assert client.get("/api/memories").status_code == 401


class TestSensitiveReclassification:
    def test_sensitive_actions_require_stepup(self, client):
        _login(client)
        # user_fact creation itself is sensitive now (B7).
        assert client.post("/api/memories", json={
            "content": "a fact", "origin": "user_fact"}).status_code == 403
        stepped = _stepup(client, "POST", "/api/memories",
                          params={"content": "a fact",
                                  "origin": "user_fact"})
        created = client.post("/api/memories", headers=stepped, json={
            "content": "a fact", "origin": "user_fact"}).json()
        mid = created["id"]
        cases = [
            ("POST", f"/api/memories/{mid}/supersede",
             {"content": "newer", "origin": "user_fact"}),
            ("POST", "/api/memories",
             {"content": "asserted", "origin": "confirmed_fact"}),
            ("POST", "/api/memories",
             {"content": "asserted", "origin": "user_fact"}),
            ("POST", "/api/preferences/feedback",
             {"key": "tone", "value": "concise", "kind": "explicit"}),
            ("POST", "/api/curiosity/generate", None),
            ("POST", "/api/goals/whatever/plan", None),
            ("POST", "/api/memories/pending-review/1/approve", None),
            ("POST", "/api/memories/pending-review/1/reject", None),
            ("POST", "/api/consolidate", {"conversation_id": "nope"}),
            ("POST", "/api/autonomy/run-cycle", None),
            ("POST", "/api/memories/contradictions/1/resolve", {"accept": True}),
            ("PATCH", "/api/personality/traits", {"trait": "humor", "value": 0.5}),
        ]
        for method, path, body in cases:
            resp = client.request(method, path, json=body)
            assert resp.status_code == 403, (method, path, resp.text)

    def test_write_actions_stay_session_only(self, client):
        _login(client)
        assert client.post("/api/goals", json={"title": "G"}).status_code == 200
        due = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()
        assert client.post("/api/reminders", json={
            "message": "stretch", "due_at": due}).status_code == 200
        # High-trust writes are NOT session-only (B7): user_fact memories,
        # explicit preferences (the feedback default kind) and curiosity
        # generation (model spend) all require step-up.
        assert client.post("/api/memories", json={
            "content": "ordinary", "origin": "user_fact"}).status_code == 403
        assert client.post("/api/preferences/feedback", json={
            "key": "tone", "value": "concise"}).status_code == 403
        assert client.post("/api/curiosity/generate").status_code == 403
        # Implicit feedback remains a plain session write.
        assert client.post("/api/preferences/feedback", json={
            "key": "tone", "value": "concise",
            "kind": "implicit"}).status_code == 200
        assert client.post("/api/curiosity/topics",
                           json={"topic": "astronomy"}).status_code == 200
        assert client.post("/api/curiosity/topics/astronomy/mute").status_code == 200
        assert client.post("/api/chat", json={"message": "hi"}).status_code == 200

    def test_fire_due_requires_auth_and_audits(self, client):
        assert client.post("/api/reminders/fire-due").status_code == 401
        _login(client)
        due = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=5)).isoformat()
        client.post("/api/reminders", json={"message": "now", "due_at": due})
        fired = client.post("/api/reminders/fire-due")
        assert fired.status_code == 200 and len(fired.json()) == 1
        actions = [r["action"] for r in client.get("/api/activity").json()]
        assert "reminders_fired" in actions


class TestAutonomyValidation:
    @pytest.mark.parametrize("bad", [5, -1, True, 2.5, "3", None])
    def test_invalid_autonomy_rejected(self, client, bad):
        _login(client)
        stepped = _stepup(client, "PATCH", "/api/settings",
                          params={"autonomy_level": bad})
        resp = client.patch("/api/settings", headers=stepped,
                            json={"autonomy_level": bad})
        assert resp.status_code == 422, (bad, resp.text)

    def test_autonomy_persisted_to_db_and_config(self, client):
        _login(client)
        stepped = _stepup(client, "PATCH", "/api/settings",
                          params={"autonomy_level": 3}, ceiling=3)
        assert client.patch("/api/settings", headers=stepped,
                            json={"autonomy_level": 3}).status_code == 200
        assert _core().config.autonomy_level == 3
        assert _core().db.get_setting("autonomy_level") == "3"


class TestRateLimiting:
    def test_per_source_buckets_and_success_clears(self):
        state = AgentState()
        for _ in range(5):
            state.record_auth_fail("10.0.0.1")
        assert state.rate_limited("10.0.0.1")
        assert not state.rate_limited("10.0.0.2")  # other source unaffected
        state.clear_auth_fails("10.0.0.1")
        assert not state.rate_limited("10.0.0.1")

    def test_login_success_clears_bucket(self, client):
        for _ in range(4):
            assert client.post("/api/login",
                               json={"token": "wrong"}).status_code == 401
        _login(client)  # success clears; four more fails must not lock out
        client.post("/api/logout")
        for _ in range(4):
            assert client.post("/api/login",
                               json={"token": "wrong"}).status_code == 401
        assert client.post("/api/login",
                           json={"token": DASHBOARD_TOKEN}).status_code == 200

    def test_stepup_is_rate_limited(self, client):
        _login(client)
        for _ in range(5):
            resp = client.post("/api/security/stepup", json={
                "token": "wrong", "method": "PATCH", "resource": "/api/settings",
                "params": {"autonomy_level": 2}, "ceiling": 2})
            assert resp.status_code == 401
        # Even the correct token is throttled now (shared per-source bucket).
        resp = client.post("/api/security/stepup", json={
            "token": DASHBOARD_TOKEN, "method": "PATCH",
            "resource": "/api/settings",
            "params": {"autonomy_level": 2}, "ceiling": 2})
        assert resp.status_code == 429


class TestSessionAbsoluteCap:
    def _age_session(self, client, created_hours_ago: float,
                     expires_in_s: float) -> None:
        core = _core()
        now = dt.datetime.now(dt.timezone.utc)
        created = now - dt.timedelta(hours=created_hours_ago)
        expires = now + dt.timedelta(seconds=expires_in_s)
        absolute = created + dt.timedelta(hours=12)
        try:
            core.db.execute(
                "UPDATE sessions SET created_at = ?, expires_at = ?, "
                "absolute_expires_at = ?",
                (created.isoformat(timespec="seconds"),
                 expires.isoformat(timespec="seconds"),
                 absolute.isoformat(timespec="seconds")))
        except Exception:
            core.db.execute(
                "UPDATE sessions SET created_at = ?, expires_at = ?",
                (created.isoformat(timespec="seconds"),
                 expires.isoformat(timespec="seconds")))

    def test_absolute_cap_expires_despite_sliding_window(self, client):
        _login(client)
        self._age_session(client, created_hours_ago=13, expires_in_s=3600)
        assert client.get("/api/memories").status_code == 401

    def test_sliding_renewal_never_passes_absolute_cap(self, client):
        _login(client)
        self._age_session(client, created_hours_ago=11.9, expires_in_s=60)
        assert client.get("/api/memories").status_code == 200
        row = _core().db.query_one("SELECT * FROM sessions")
        created = dt.datetime.fromisoformat(row["created_at"])
        expires = dt.datetime.fromisoformat(row["expires_at"])
        assert expires <= created + dt.timedelta(hours=12)


class TestHostOriginHeaders:
    def test_health_leaks_nothing_unauthenticated(self, client):
        # Intentional behavior change: lifespan starts the core eagerly,
        # so it already exists before any request. Unauthenticated
        # health still leaks no state whatsoever (Low): exactly status +
        # version, no initialized/emergency/autonomy/model keys.
        assert dashboard_module._STATE.core is not None
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert set(resp.json()) == {"status", "version"}

    def test_security_headers(self, client):
        resp = client.get("/")
        csp = resp.headers["content-security-policy"]
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
        assert "base-uri 'none'" in csp
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["referrer-policy"] == "no-referrer"
        api_resp = client.get("/api/health")
        assert api_resp.headers["cache-control"] == "no-store"

    def test_bad_host_rejected(self, client):
        resp = client.get("/api/health", headers={"Host": "evil.example"})
        assert resp.status_code == 400

    def test_cross_origin_mutation_rejected(self, client):
        _login(client)
        resp = client.post("/api/goals", json={"title": "x"},
                           headers={"Origin": "http://evil.example"})
        assert resp.status_code == 403
        resp = client.post("/api/goals", json={"title": "x"},
                           headers={"Referer": "http://evil.example/page"})
        assert resp.status_code == 403
        resp = client.post("/api/goals", json={"title": "x"},
                           headers={"Origin": "http://testserver"})
        assert resp.status_code == 200


class TestLimitsAndMasking:
    @pytest.mark.parametrize("limit", [-1, 0, 501, 100000])
    def test_activity_limit_validated(self, client, limit):
        _login(client)
        assert client.get(f"/api/activity?limit={limit}").status_code == 422

    def test_activity_masks_session_hash_actors(self, client):
        _login(client)
        _core().db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) "
            "VALUES(?,?,?,?)",
            ("a" * 64, "legacy", "x",
             dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")))
        rows = client.get("/api/activity?limit=50").json()
        assert rows
        for row in rows:
            assert not re.fullmatch(r"[0-9a-f]{64}", row["actor"]), row
        legacy = [r for r in rows if r["action"] == "legacy"]
        assert legacy[0]["actor"] == "session:aaaaaaaa"

    def test_body_size_and_chat_length_caps(self, client):
        _login(client)
        resp = client.post("/api/chat", json={"message": "x" * 20_001})
        assert resp.status_code == 422
        # Chat body cap is sized to the advertised attachments
        # (5 x 20 MiB original photos, base64), so 1.1 MB reaches
        # validation (422 length cap) instead of the old blanket 413
        # that rejected ~800 KB photos; beyond the chat cap it is
        # still 413, and non-chat endpoints keep the 1 MB cap.
        resp = client.post("/api/chat", json={"message": "x" * 1_100_000})
        assert resp.status_code == 422
        resp = client.post("/api/chat",
                           json={"message": "x" * 150_000_000})
        assert resp.status_code == 413
        resp = client.post("/api/login", json={"token": "x" * 1_100_000})
        assert resp.status_code == 413


class TestExportAndPurgePrivacy:
    def test_export_excludes_deleted_by_default(self, client):
        _login(client)
        stepped = _stepup(client, "POST", "/api/memories",
                          params={"content": "keep this memory",
                                  "origin": "user_fact"})
        assert client.post("/api/memories", headers=stepped, json={
            "content": "keep this memory", "origin": "user_fact"}).status_code == 200
        stepped = _stepup(client, "POST", "/api/memories",
                          params={"content": "delete this memory",
                                  "origin": "user_fact"})
        doomed = client.post("/api/memories", headers=stepped, json={
            "content": "delete this memory", "origin": "user_fact"}).json()
        stepped = _stepup(client, "DELETE", f"/api/memories/{doomed['id']}")
        client.delete(f"/api/memories/{doomed['id']}", headers=stepped)

        stepped = _stepup(client, "POST", "/api/memories/export")
        exported = client.post("/api/memories/export", headers=stepped,
                               json={}).json()
        contents = [m["content"] for m in exported]
        assert "keep this memory" in contents
        assert "delete this memory" not in contents

        stepped = _stepup(client, "POST", "/api/memories/export",
                          params={"include_inactive": True})
        full = client.post("/api/memories/export", headers=stepped,
                           json={"include_inactive": True}).json()
        assert "delete this memory" in [m["content"] for m in full]

    def test_bulk_purge_hard_deletes_everything(self, client):
        _login(client)
        stepped = _stepup(client, "POST", "/api/memories",
                          params={"content": "one",
                                  "origin": "user_fact"})
        assert client.post("/api/memories", headers=stepped, json={
            "content": "one", "origin": "user_fact"}).status_code == 200
        stepped = _stepup(client, "POST", "/api/memories",
                          params={"content": "two",
                                  "origin": "user_fact"})
        second = client.post("/api/memories", headers=stepped, json={
            "content": "two", "origin": "user_fact"}).json()
        stepped = _stepup(client, "DELETE", f"/api/memories/{second['id']}")
        client.delete(f"/api/memories/{second['id']}", headers=stepped)
        stepped = _stepup(client, "DELETE", "/api/memories")
        resp = client.delete("/api/memories", headers=stepped)
        assert resp.status_code == 200
        assert resp.json()["deleted"] == 2  # active + soft-deleted
        row = _core().db.query_one("SELECT COUNT(*) AS n FROM memories")
        assert row["n"] == 0


class TestNewRoutes:
    def test_preferences_roundtrip(self, client):
        _login(client)
        # Explicit preferences enter the prompt at high confidence: the
        # session alone must not set them (B7).
        assert client.post("/api/preferences/feedback", json={
            "key": "tone", "value": "concise", "kind": "explicit",
            "positive": True}).status_code == 403
        stepped = _stepup(client, "POST", "/api/preferences/feedback",
                          params={"key": "tone", "value": "concise",
                                  "kind": "explicit", "positive": True})
        resp = client.post("/api/preferences/feedback", headers=stepped, json={
            "key": "tone", "value": "concise", "kind": "explicit",
            "positive": True})
        assert resp.status_code == 200, resp.text
        prefs = client.get("/api/preferences").json()
        assert prefs["preferences"].get("tone") == "concise"

    def test_curiosity_topics_add_mute_list(self, client):
        _login(client)
        assert client.post("/api/curiosity/topics",
                           json={"topic": "Astronomy"}).status_code == 200
        topics = client.get("/api/curiosity/topics").json()
        assert any(t["topic"] == "astronomy" for t in topics)
        assert client.post(
            "/api/curiosity/topics/astronomy/mute").status_code == 200
        topics = client.get("/api/curiosity/topics").json()
        row = [t for t in topics if t["topic"] == "astronomy"][0]
        assert row["muted"] == 1

    def test_reminder_delete(self, client):
        _login(client)
        due = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()
        created = client.post("/api/reminders", json={
            "message": "later", "due_at": due}).json()
        rid = created.get("reminder_id") or created.get("id")
        assert client.delete(f"/api/reminders/{rid}").status_code == 200
        assert client.get("/api/reminders").json() == []

    def test_contradiction_review_routes(self, client, monkeypatch):
        _login(client)
        resolved = []
        monkeypatch.setattr(
            _core().memory, "list_contradictions",
            lambda: [{"id": 7, "existing_content": "old",
                      "new_content": "new", "status": "pending"}],
            raising=False)
        monkeypatch.setattr(
            _core().memory, "resolve_contradiction",
            lambda cid, accept, actor=None: (
                resolved.append((cid, accept, actor)) or {"ok": True}),
            raising=False)
        rows = client.get("/api/memories/contradictions").json()
        assert rows[0]["id"] == 7
        assert client.post("/api/memories/contradictions/7/resolve",
                           json={"accept": True}).status_code == 403
        stepped = _stepup(client, "POST",
                          "/api/memories/contradictions/7/resolve",
                          params={"accept": True})
        resp = client.post("/api/memories/contradictions/7/resolve",
                           headers=stepped, json={"accept": True})
        assert resp.status_code == 200
        # Dashboard must wire the authenticated user actor through (B1).
        assert resolved == [(7, True, "user")]

    def test_usage_uses_summary_when_present(self, client, monkeypatch):
        _login(client)
        monkeypatch.setattr(
            _core().model, "usage_summary",
            lambda: {"total_requests": 9, "successful_requests": 7,
                      "total_tokens": 1234,
                      "budgets": {"daily_model_requests": 400}},
            raising=False)
        usage = client.get("/api/usage").json()
        assert usage["total_requests"] == 9
        assert usage["successful_requests"] == 7
        assert usage["total_tokens"] == 1234
        assert usage["calls_today"] == 7


class TestErrorMapping:
    def test_known_errors_are_not_bare_500(self, client):
        _login(client)
        stepped = _stepup(client, "PATCH", "/api/personality/traits",
                          params={"trait": "nope", "value": 0.5})
        assert client.patch("/api/personality/traits", headers=stepped, json={
            "trait": "nope", "value": 0.5}).status_code == 400
        stepped = _stepup(client, "PATCH", "/api/tools/nope_tool",
                          params={"allowed": True})
        assert client.patch("/api/tools/nope_tool", headers=stepped,
                            json={"allowed": True}).status_code == 404
        stepped = _stepup(client, "PATCH", "/api/memories/999999",
                          params={"content": "x"})
        assert client.patch("/api/memories/999999", headers=stepped,
                            json={"content": "x"}).status_code == 404
        stepped = _stepup(client, "POST", "/api/proposals/nope/decide",
                          params={"accept": True})
        assert client.post("/api/proposals/nope/decide", headers=stepped,
                           json={"accept": True}).status_code == 400
        stepped = _stepup(client, "POST", "/api/operations/nope/approve")
        assert client.post("/api/operations/nope/approve",
                           headers=stepped).status_code in (400, 404)

    def test_model_and_approval_errors_map(self, client, monkeypatch):
        _login(client)
        from nova.core.model_manager import BudgetExceeded
        from nova.core.tools import ApprovalRequired

        async def budget(*args, **kwargs):
            raise BudgetExceeded("daily budget reached")

        monkeypatch.setattr(_core().conversation, "handle_user_message", budget)
        resp = client.post("/api/chat", json={"message": "hi"})
        assert resp.status_code == 503
        assert "budget" in resp.json()["detail"]

        async def approval(*args, **kwargs):
            raise ApprovalRequired("op-123")

        monkeypatch.setattr(_core().conversation, "handle_user_message", approval)
        resp = client.post("/api/chat", json={"message": "hi"})
        assert resp.status_code == 409
        assert resp.json()["op_id"] == "op-123"


class TestFrontendStatic:
    def test_index_html_has_no_token_storage_or_unsafe_rendering(self):
        html = (Path(dashboard_module.__file__).parent
                / "static" / "index.html").read_text(encoding="utf-8")
        assert "sessionStorage" not in html
        assert "localStorage" not in html
        assert "prompt(" not in html
        assert "innerHTML" not in html
        assert "Bearer" not in html
        assert 'id="stepup-token" type="password"' in html
        assert "textContent" in html

    def test_sse_connected_event_and_auth(self, tmp_ws, seeded_secrets, monkeypatch):
        # Python 3.10 resolves Starlette 1.7, whose TestClient waits for the
        # full ASGI body. /api/events stays open, so client.stream() hangs.
        # A real Uvicorn server streams incrementally and keeps the
        # unbuffered SSE path under test. NOVA_REQUIRE_LOGIN=1 keeps the
        # unauthenticated 401 check on loopback.
        monkeypatch.setenv("NOVA_REQUIRE_LOGIN", "1")
        monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
        app = create_app()
        port = _free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=port,
                                log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and not server.started:
                time.sleep(0.05)
            assert server.started
            while (time.monotonic() < deadline
                   and dashboard_module._STATE.core is None):
                time.sleep(0.05)
            assert dashboard_module._STATE.core is not None
            base = f"http://127.0.0.1:{port}"
            with httpx.Client(timeout=10.0, trust_env=False) as http:
                assert http.get(f"{base}/api/events").status_code == 401
                login = http.post(f"{base}/api/login",
                                  json={"token": DASHBOARD_TOKEN})
                assert login.status_code == 200, login.text
                with http.stream("GET", f"{base}/api/events") as resp:
                    assert resp.status_code == 200
                    lines = []
                    for line in resp.iter_lines():
                        if line:
                            lines.append(line)
                        if any("connected" in item for item in lines):
                            break
                    assert any("connected" in item for item in lines)
        finally:
            server.should_exit = True
            thread.join(timeout=5)


class TestStepupExpiryAndOpsDecline:
    def test_expired_nonce_rejected(self, client):
        _login(client)
        headers = _stepup(client, "PATCH", "/api/settings",
                          params={"autonomy_level": 2}, ceiling=2)
        auth = dashboard_module._STATE.auth
        for record in auth._stepup.values():
            record["expires"] = 0  # force expiry
        assert client.patch("/api/settings", headers=headers,
                            json={"autonomy_level": 2}).status_code == 403

    def test_operations_decline_requires_stepup(self, client):
        import asyncio

        from nova.core.tools import ApprovalRequired, ToolSpec

        _login(client)
        core = _core()
        core.tools.register(ToolSpec(
            "decline_probe", "test-only sensitive tool", lambda: {"ok": True},
            risk_class="sensitive", idempotent=True))
        core.tools.set_permission("decline_probe", True)
        with pytest.raises(ApprovalRequired) as excinfo:
            asyncio.run(core.tools.execute(
                "user", "decline_probe", {},
                actor_token=core.actor_authority.mint("user", "test")))
        op_id = excinfo.value.op_id
        assert client.post(
            f"/api/operations/{op_id}/decline").status_code == 403
        stepped = _stepup(client, "POST", f"/api/operations/{op_id}/decline")
        assert client.post(f"/api/operations/{op_id}/decline",
                           headers=stepped).status_code == 200
        # Resolve is sensitive too (unknown op still gated first).
        assert client.post(f"/api/operations/{op_id}/resolve",
                           json={"resolution": "abandon"}).status_code == 403
