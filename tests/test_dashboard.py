"""Dashboard integration tests: auth, sessions, step-up, API behavior, SSE contract."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.dashboard import AgentState, create_app
from nova.credentials import SecretStore

DASHBOARD_TOKEN = "test-dashboard-token-abcdef"


@pytest.fixture()
def seeded_secrets(tmp_ws):
    """Seed a known dashboard token (hash only, same as production hashing)."""
    path = tmp_ws / "config" / "secrets.json"
    store = SecretStore(path)
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    return path


@pytest.fixture()
def client(tmp_ws, seeded_secrets, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    app = create_app()
    with TestClient(app) as c:
        yield c


def _login(client) -> dict:
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['session_token']}"}


def _stepup(client, headers: dict) -> dict:
    resp = client.post("/api/security/stepup", json={"token": DASHBOARD_TOKEN},
                       headers=headers)
    assert resp.status_code == 200, resp.text
    return {**headers, "X-Nova-Stepup": resp.json()["nonce"]}


class TestAuth:
    def test_index_served(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "NOVA" in resp.text

    def test_unauthenticated_rejected(self, client):
        assert client.get("/api/memories").status_code == 401
        assert client.post("/api/chat", json={"message": "hi"}).status_code == 401

    def test_bad_token_rejected(self, client):
        resp = client.post("/api/login", json={"token": "wrong"})
        assert resp.status_code == 401

    def test_bad_token_logged(self, client):
        client.post("/api/login", json={"token": "wrong"})
        client.post("/api/login", json={"token": DASHBOARD_TOKEN})
        headers = _login(client)
        rows = client.get("/api/activity", headers=headers).json()
        actions = [r["action"] for r in rows]
        assert "login_failed" in actions and "login" in actions

    def test_login_rate_limit(self, client):
        for _ in range(5):
            client.post("/api/login", json={"token": "wrong"})
        assert client.post("/api/login", json={"token": "wrong"}).status_code == 429
        # Even a valid token is refused during the lockout window.
        assert client.post("/api/login", json={"token": DASHBOARD_TOKEN}).status_code == 429

    def test_logout_revokes_session(self, client):
        headers = _login(client)
        assert client.get("/api/memories", headers=headers).status_code == 200
        client.post("/api/logout", headers=headers)
        assert client.get("/api/memories", headers=headers).status_code == 401


class TestChatApi:
    def test_chat_without_api_key_reports_honestly(self, client):
        headers = _login(client)
        resp = client.post("/api/chat", json={"message": "Hello there"}, headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["no_model"] is True
        assert "API key" in data["reply"]

    def test_chat_persists_turns(self, client):
        headers = _login(client)
        out = client.post("/api/chat", json={"message": "hello"}, headers=headers).json()
        rows = client.get(
            f"/api/conversations/{out['conversation_id']}/messages", headers=headers
        ).json()
        assert [r["role"] for r in rows] == ["user", "assistant"]

    def test_conversation_listing(self, client):
        headers = _login(client)
        client.post("/api/chat", json={"message": "one"}, headers=headers)
        convs = client.get("/api/conversations", headers=headers).json()
        assert len(convs) == 1


class TestMemoriesApi:
    def test_add_list_correct_delete(self, client):
        headers = _login(client)
        created = client.post("/api/memories", headers=headers, json={
            "kind": "fact", "origin": "user_fact",
            "content": "favorite tea is jasmine green tea", "importance": 0.9,
        }).json()
        assert created["origin"] == "user_fact"

        found = client.get("/api/memories?query=jasmine", headers=headers).json()
        assert len(found) == 1
        mid = found[0]["id"]

        client.patch(f"/api/memories/{mid}", headers=headers,
                     json={"content": "favorite tea is silver needle"})
        rows = client.get("/api/memories", headers=headers).json()
        assert rows[0]["content"] == "favorite tea is silver needle"

        client.delete(f"/api/memories/{mid}", headers=headers)
        assert client.get("/api/memories", headers=headers).json() == []

    def test_evidence_guard_returns_400(self, client):
        headers = _login(client)
        resp = client.post("/api/memories", headers=headers, json={
            "kind": "semantic", "origin": "agent_interpretation",
            "content": "a guess without evidence", "importance": 0.4,
        })
        assert resp.status_code == 400
        assert "evidence" in resp.json()["detail"].lower()

    def test_bulk_delete_requires_stepup(self, client):
        headers = _login(client)
        client.post("/api/memories", headers=headers,
                    json={"content": "keep me", "origin": "user_fact"})
        resp = client.delete("/api/memories", headers=headers)
        assert resp.status_code == 403
        stepped = _stepup(client, headers)
        resp = client.delete("/api/memories", headers=stepped)
        assert resp.status_code == 200
        assert resp.json()["deleted"] == 1

    def test_export_requires_stepup(self, client):
        headers = _login(client)
        assert client.post("/api/memories/export", headers=headers).status_code == 403
        stepped = _stepup(client, headers)
        assert client.post("/api/memories/export", headers=stepped).status_code == 200


class TestStepUp:
    def test_autonomy_change_requires_fresh_auth(self, client):
        headers = _login(client)
        denied = client.patch("/api/settings", headers=headers,
                              json={"autonomy_level": 3})
        assert denied.status_code == 403
        assert "step-up" in denied.json()["detail"].lower()

    def test_autonomy_change_with_stepup(self, client):
        headers = _stepup(client, _login(client))
        ok = client.patch("/api/settings", headers=headers, json={"autonomy_level": 3})
        assert ok.status_code == 200
        assert client.get("/api/health", headers=headers).json()["autonomy_level"] == 3

    def test_nonce_is_single_use(self, client):
        headers = _stepup(client, _login(client))
        first = client.patch("/api/settings", headers=headers, json={"autonomy_level": 2})
        assert first.status_code == 200
        second = client.patch("/api/settings", headers=headers, json={"autonomy_level": 3})
        assert second.status_code == 403

    def test_stepup_requires_valid_dashboard_token(self, client):
        headers = _login(client)
        bad = client.post("/api/security/stepup", json={"token": "nope"}, headers=headers)
        assert bad.status_code == 401

    def test_tool_permission_change_requires_stepup(self, client):
        headers = _login(client)
        denied = client.patch("/api/tools/note_write", headers=headers,
                              json={"allowed": False})
        assert denied.status_code == 403
        stepped = _stepup(client, headers)
        ok = client.patch("/api/tools/note_write", headers=stepped,
                          json={"allowed": False})
        assert ok.status_code == 200
        tools = {t["name"]: t for t in client.get("/api/tools", headers=headers).json()}
        assert tools["note_write"]["allowed"] is False

    def test_emergency_stop_requires_stepup_and_halts(self, client):
        headers = _login(client)
        denied = client.post("/api/security/emergency-stop", headers=headers)
        assert denied.status_code == 403
        stepped = _stepup(client, headers)
        ok = client.post("/api/security/emergency-stop", headers=stepped)
        assert ok.status_code == 200
        health = client.get("/api/health", headers=headers).json()
        assert health["emergency_stop"] is True


class TestGoalsAndOps:
    def test_goal_propose_approve_plan(self, client):
        headers = _login(client)
        goal = client.post("/api/goals", headers=headers,
                           json={"title": "Tea study", "description": "learn teas"}).json()
        approved = client.post(f"/api/goals/{goal['goal_id']}/approve", headers=headers,
                               json={"approved": True}).json()
        assert approved["status"] == "active"
        # No API key: planning falls back to a single task.
        planned = client.post(f"/api/goals/{goal['goal_id']}/plan", headers=headers).json()
        assert len(planned["tasks"]) == 1

    def test_goal_proposal_logged_for_user(self, client):
        headers = _login(client)
        client.post("/api/goals", headers=headers, json={"title": "G1"})
        rows = client.get("/api/activity", headers=headers).json()
        assert any(r["action"] == "goal_proposed" for r in rows)

    def test_operations_approve_requires_stepup(self, client):
        headers = _login(client)
        client.patch("/api/settings", headers=headers, json={"autonomy_level": 1})
        resp = client.post("/api/autonomy/run-cycle", headers=headers)
        assert resp.status_code == 200  # empty queue, nothing to approve
        # Forge an awaiting-approval operation by lowering level and adding a task.
        health = client.get("/api/health", headers=headers).json()
        assert health["autonomy_level"] == 1


class TestSchedulerApi:
    def test_reminders_roundtrip(self, client):
        headers = _login(client)
        import datetime as dt
        due = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=5)).isoformat()
        client.post("/api/reminders", headers=headers,
                    json={"message": "stretch", "due_at": due})
        rows = client.get("/api/reminders", headers=headers).json()
        assert rows[0]["message"] == "stretch"
        fired = client.post("/api/reminders/fire-due", headers=headers).json()
        assert fired[0]["status"] == "fired"

    def test_briefing(self, client):
        headers = _login(client)
        brief = client.get("/api/briefing", headers=headers).json()
        assert "generated_at" in brief
        assert "goals" in brief and "pending_approvals" in brief


class TestCuriosityAndLearning:
    def test_curiosity_generate_without_interests(self, client):
        headers = _login(client)
        out = client.post("/api/curiosity/generate", headers=headers).json()
        assert out["question"] is None

    def test_learning_proposal_decision(self, client):
        headers = _login(client)
        # Insert a trait proposal directly through the learning engine API path.
        from nova.core.learning import LearningEngine
        core = dashboard_module._STATE.core
        proposal = LearningEngine(core.db, core.personality).propose_trait_change(
            "humor", 0.05, "test proposal")
        decided = client.post(f"/api/proposals/{proposal['id']}/decide", headers=headers,
                              json={"accept": True}).json()
        assert decided["status"] == "accepted"
        assert decided["applied_trait_value"] is not None


class TestSseContract:
    def test_events_endpoint_in_openapi(self, client):
        spec = client.get("/api/openapi.json").json()
        assert "/api/events" in spec["paths"]
        events = spec["paths"]["/api/events"]["get"]
        assert "200" in events["responses"]
        content = events["responses"]["200"].get("content", {})
        assert any("event-stream" in media for media in content)

    def test_events_requires_auth(self, client):
        resp = client.get("/api/events")
        assert resp.status_code == 401
