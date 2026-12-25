"""Integration-finisher regression tests (NOVA v1.1.1 stabilization).

Covers the seams between the three stabilization workstreams:
- pending-review dashboard endpoints (quarantined candidate listed,
  approve/reject require step-up, approve activates, reject deletes);
- contradiction resolve through the dashboard with actor="user" wiring
  against the real MemoryStore (no monkeypatched resolve);
- config endpoint validation (query/fragment/whitespace host/port)
  and unknown-key rejection;
- event bus: blocking sync handlers are bounded and cannot stall the
  loop or siblings;
- learning trait-decide race: in-memory traits reload from the DB and
  never revert another instance's persisted changes;
- reminder claim + outbox intent atomicity (one transaction, identical
  due-selection), including legacy-naive timestamps and the
  crash-after-commit-before-publish window.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.config import AgentConfig, ConfigError
from nova.core.agent_core import AgentCore
from nova.core.event_bus import EventBus
from nova.core.learning import LearningEngine
from nova.core.personality import Personality
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app
from nova.db import Database

DASHBOARD_TOKEN = "test-dashboard-token-abcdef"
UTC = dt.timezone.utc


@pytest.fixture()
def client(tmp_ws, monkeypatch):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


def _login(client) -> None:
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text


def _stepup(client, method: str, resource: str, params=None) -> dict:
    resp = client.post("/api/security/stepup", json={
        "token": DASHBOARD_TOKEN, "method": method, "resource": resource,
        "params": params or {}})
    assert resp.status_code == 200, resp.text
    return {"X-Nova-Stepup": resp.json()["nonce"]}


def _core():
    return dashboard_module._STATE.core


# ---------------------------------------------------------------- pending review

class TestPendingReviewEndpoints:
    def test_approve_and_reject_require_stepup_and_transition(self, client):
        _login(client)
        core = _core()
        keep = core.memory.add(
            "fact", "user_fact", "quarantined candidate to approve", 0.8,
            actor="user", pending_review=True)
        drop = core.memory.add(
            "fact", "user_fact", "quarantined candidate to reject", 0.8,
            actor="user", pending_review=True)

        # Listed for review, but not live: absent from the memories API.
        pending = client.get("/api/memories/pending-review").json()
        assert {row["id"] for row in pending} == {keep, drop}
        live_ids = {row["id"] for row in client.get("/api/memories").json()}
        assert keep not in live_ids and drop not in live_ids

        # Approve without step-up: refused, still quarantined.
        assert client.post(
            f"/api/memories/pending-review/{keep}/approve").status_code == 403
        assert core.memory.is_quarantined(core.memory.get(keep))

        # Approve with step-up: becomes live, leaves the review list.
        stepped = _stepup(client, "POST",
                          f"/api/memories/pending-review/{keep}/approve")
        resp = client.post(f"/api/memories/pending-review/{keep}/approve",
                           headers=stepped)
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "active"
        assert core.memory.get(keep)["status"] == "active"
        pending = client.get("/api/memories/pending-review").json()
        assert {row["id"] for row in pending} == {drop}
        live_ids = {row["id"] for row in client.get("/api/memories").json()}
        assert keep in live_ids

        # Re-approving a live memory is an error, not a no-op success.
        stepped = _stepup(client, "POST",
                          f"/api/memories/pending-review/{keep}/approve")
        assert client.post(f"/api/memories/pending-review/{keep}/approve",
                           headers=stepped).status_code == 400

        # Reject without step-up: refused, still quarantined.
        assert client.post(
            f"/api/memories/pending-review/{drop}/reject").status_code == 403
        assert core.memory.is_quarantined(core.memory.get(drop))

        # Reject with step-up: candidate deleted, never live.
        stepped = _stepup(client, "POST",
                          f"/api/memories/pending-review/{drop}/reject")
        resp = client.post(f"/api/memories/pending-review/{drop}/reject",
                           headers=stepped)
        assert resp.status_code == 200, resp.text
        assert core.memory.get(drop)["status"] == "deleted"
        assert client.get("/api/memories/pending-review").json() == []
        live_ids = {row["id"] for row in client.get("/api/memories").json()}
        assert drop not in live_ids


class TestContradictionResolveViaDashboard:
    def test_resolve_accept_with_actor_wiring(self, client):
        _login(client)
        core = _core()
        core.db.execute(
            "INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
        core.db.execute(
            "INSERT INTO messages(id, conversation_id, role, content, created_at)"
            " VALUES(1,'c1','user','I live in Berlin','2026-01-01')")
        old = core.memory.add("fact", "user_fact",
                              "User lives in Berlin Germany", 0.9)
        new = core.memory.add("fact", "agent_observation",
                              "User lives in Berlin Austria", 0.8,
                              evidence="msg:1")
        assert core.memory.detect_contradictions(new)
        # Candidate quarantined; direct pending-approve must not bypass
        # contradiction review even with step-up.
        assert core.memory.is_quarantined(core.memory.get(new))
        stepped = _stepup(client, "POST",
                          f"/api/memories/pending-review/{new}/approve")
        assert client.post(f"/api/memories/pending-review/{new}/approve",
                           headers=stepped).status_code == 400
        assert core.memory.is_quarantined(core.memory.get(new))

        rows = client.get("/api/memories/contradictions").json()
        assert len(rows) == 1
        cid = rows[0]["id"]
        assert client.post(f"/api/memories/contradictions/{cid}/resolve",
                           json={"accept": True}).status_code == 403
        assert core.memory.get(old)["status"] == "active"
        stepped = _stepup(client, "POST",
                          f"/api/memories/contradictions/{cid}/resolve",
                          params={"accept": True})
        resp = client.post(f"/api/memories/contradictions/{cid}/resolve",
                           headers=stepped, json={"accept": True})
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "accepted"
        assert core.memory.get(old)["status"] == "superseded"
        assert core.memory.get(old)["superseded_by"] == new
        assert core.memory.get(new)["status"] == "active"
        assert client.get("/api/memories/contradictions").json() == []


# ---------------------------------------------------------------- config

class TestConfigEndpointAndUnknownKeys:
    @pytest.mark.parametrize("endpoint", [
        "https://api.example.com/v1?api_key=smuggled",
        "https://api.example.com/v1?",
        "https://api.example.com/v1#fragment",
        "https://exa mple.com/v1",
        "https://api.example.com/v 1",
        " https://api.example.com/v1",
        "https://api.example.com/v1 ",
        "https://api.example.com:99999/v1",
        "https://api.example.com:65536/v1",
        "https://api.example.com:0/v1",
        "https://api.example.com:notaport/v1",
        "https://api_example.com/v1",
        "https://api..example.com/v1",
        "https://-api.example.com/v1",
    ])
    def test_bad_endpoints_rejected(self, endpoint):
        with pytest.raises(ConfigError):
            AgentConfig(endpoint=endpoint)

    @pytest.mark.parametrize("endpoint", [
        "https://api.tokenlab.amd.com/v1",
        "https://api.example.com:65535/v1",
        "http://localhost:11434/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ])
    def test_good_endpoints_accepted(self, endpoint):
        assert AgentConfig(endpoint=endpoint).endpoint == endpoint

    def test_unknown_keys_rejected(self):
        for raw in ({"autonomy_levl": 2}, {"future_option": True},
                    {"weights": {}}, {"endpoint": "https://x.example", "x": 1}):
            with pytest.raises(ConfigError):
                AgentConfig.from_dict(raw)
        # Round-trip of our own serialization stays valid.
        cfg = AgentConfig()
        assert AgentConfig.from_dict(cfg.to_dict()) == cfg


# ---------------------------------------------------------------- event bus

class TestEventBusSyncHandlerBound:
    @pytest.mark.asyncio
    async def test_blocking_sync_handler_bounded_and_isolated(self):
        bus = EventBus(handler_timeout=0.1)
        seen = []

        def slow(payload):
            time.sleep(0.6)
            seen.append("slow")

        bus.subscribe("t", slow)
        bus.subscribe("t", lambda p: seen.append(("fast", p)))
        started = time.monotonic()
        await bus.publish("t", {"x": 1})
        elapsed = time.monotonic() - started
        # Publish is bounded by the timeout, not by the sync handler,
        # and the fast sibling still received the event.
        assert elapsed < 0.4
        assert ("fast", {"x": 1}) in seen
        # The event loop was never stalled by the blocking handler.
        ticks = 0
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks >= 5

    @pytest.mark.asyncio
    async def test_sync_handler_exception_and_awaitable_result(self):
        bus = EventBus(handler_timeout=1.0)
        out = []

        async def later(payload):
            out.append(payload)

        def broken(payload):
            raise RuntimeError("boom")

        bus.subscribe("t", broken)
        bus.subscribe("t", lambda p: later(p))  # sync returning awaitable
        await bus.publish("t", {"y": 2})  # must not raise
        assert out == [{"y": 2}]


# ---------------------------------------------------------------- learning race

class TestTraitDecideRace:
    def test_decide_reloads_and_never_reverts_other_instance(self, tmp_ws):
        db = Database()
        mine = Personality(db)
        other = Personality(db)
        learning = LearningEngine(db, mine)

        other.set_trait("humor", 0.9)
        # Stale instance evolving a different trait must not revert humor.
        mine.evolve_trait("warmth", 0.1)
        persisted = json.loads(db.get_setting("personality_traits"))
        assert persisted["humor"] == pytest.approx(0.9)

        proposal = learning.propose_trait_change("humor", 0.05, "reason")
        other.set_trait("formality", 0.11)  # concurrent persisted change
        out = learning.decide_proposal(proposal["id"], True, actor="user")
        assert out["applied_trait_value"] == pytest.approx(0.95)
        # In-memory traits were reloaded from the DB after the decide:
        # the other instance's change is visible, not reverted.
        assert mine.traits()["formality"] == pytest.approx(0.11)
        assert mine.traits()["humor"] == pytest.approx(0.95)
        persisted = json.loads(db.get_setting("personality_traits"))
        assert persisted["formality"] == pytest.approx(0.11)

        # A failed decide also reloads (no snapshot restore reverting
        # changes persisted in the meantime).
        other.set_trait("verbosity", 0.22)
        with pytest.raises(ValueError):
            learning.decide_proposal("trait:nope", True, actor="user")
        assert mine.traits()["verbosity"] == pytest.approx(0.22)


# ---------------------------------------------------------------- reminders

class TestReminderClaimOutboxAtomicity:
    def _core_with_due(self, tmp_ws):
        core = AgentCore()
        past = (dt.datetime.now(UTC) - dt.timedelta(minutes=5)).isoformat()
        core.scheduler.add_reminder("normal due", past)
        # Legacy naive timestamp: the old string-compare intent query
        # could miss rows the scheduler still claims.
        core.db.execute(
            "INSERT INTO reminders(id, message, due_at, repeat_seconds,"
            " status, created_at) VALUES('legacy1','legacy due',?,NULL,"
            " 'scheduled','2026-01-01')",
            ((dt.datetime.now(UTC) - dt.timedelta(minutes=4))
             .strftime("%Y-%m-%dT%H:%M:%S"),))
        return core

    @pytest.mark.asyncio
    async def test_intent_persisted_for_every_claim_including_legacy(
            self, tmp_ws):
        core = self._core_with_due(tmp_ws)
        delivered = []
        core.event_bus.subscribe("notification", delivered.append)
        fired = await core.deliver_due_reminders()
        assert {f["message"] for f in fired} == {"normal due", "legacy due"}
        pending = core.pending_notifications()
        assert {p["message"] for p in pending} == {"normal due", "legacy due"}
        assert {p["message"] for p in delivered} == {"normal due", "legacy due"}
        rows = core.db.query("SELECT status FROM reminders")
        assert {r["status"] for r in rows} == {"fired"}

    @pytest.mark.asyncio
    async def test_crash_after_commit_before_publish_republishes(self, tmp_ws):
        core = self._core_with_due(tmp_ws)

        async def crashing_publish(topic, payload):
            raise RuntimeError("simulated crash after commit")

        core.event_bus.publish = crashing_publish
        with pytest.raises(RuntimeError):
            await core.deliver_due_reminders()
        # Claim + intent committed together despite the publish crash.
        assert {p["message"] for p in core.pending_notifications()} == {
            "normal due", "legacy due"}
        rows = core.db.query("SELECT status FROM reminders")
        assert {r["status"] for r in rows} == {"fired"}

        # Next pass (post-restart) republishes the durable intents.
        delivered = []
        bus = EventBus()
        bus.subscribe("notification", delivered.append)
        core.event_bus = bus
        fired = await core.deliver_due_reminders()
        assert fired == []  # nothing re-claimed / double-fired
        assert {p["message"] for p in delivered} == {"normal due", "legacy due"}
        # Ack drains the outbox.
        for item in list(core.pending_notifications()):
            assert core.ack_notification(item["delivery_id"])
        assert core.pending_notifications() == []

    @pytest.mark.asyncio
    async def test_claim_failure_rolls_back_intent_and_claim(self, tmp_ws):
        core = self._core_with_due(tmp_ws)

        def exploding_claim(moment=None):
            raise RuntimeError("simulated failure inside claim")

        core.scheduler.due_reminders = exploding_claim
        with pytest.raises(RuntimeError):
            await core.deliver_due_reminders()
        # Atomic: no orphan intent, reminders still scheduled for retry.
        assert core.pending_notifications() == []
        rows = core.db.query("SELECT status FROM reminders")
        assert {r["status"] for r in rows} == {"scheduled"}
