"""Phase 7 developer dashboard tests.

Auth/step-up/CSRF on every dev route, XSS probes (script payloads in diff /
lesson / log / file content stay inert data and the frontend has no
innerHTML sink), approval + curation flows, job submit/cancel, cost
aggregation, explorer jail + allowlist, structured terminal refusal of
shell tricks, pins, demo seed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app
from nova.dev_dashboard import (
    DevPaths, aggregate_costs, compute_backends, parse_unified_diff,
    seed_demo_data)

DASHBOARD_TOKEN = "phase7-test-token-0123456789"
XSS = "<script>alert('xss')</script><img src=x onerror=alert(1)>"


@pytest.fixture()
def seeded_secrets(tmp_ws):
    path = tmp_ws / "config" / "secrets.json"
    store = SecretStore(path)
    data = store._read()
    data["dashboard_token_salt"] = "cd" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    return path


@pytest.fixture()
def client(tmp_ws, seeded_secrets, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


def _login(client) -> None:
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text


def _stepup(client, method: str, resource: str, params=None,
            workspace_id="default", ceiling=None) -> dict:
    resp = client.post("/api/security/stepup", json={
        "token": DASHBOARD_TOKEN, "method": method, "resource": resource,
        "params": params or {}, "workspace_id": workspace_id,
        "ceiling": ceiling})
    assert resp.status_code == 200, resp.text
    return {"X-Nova-Stepup": resp.json()["nonce"]}


def _seed(client) -> dict:
    _login(client)
    resp = client.post("/api/dev/demo/seed",
                       headers=_stepup(client, "POST", "/api/dev/demo/seed"))
    assert resp.status_code == 200, resp.text
    return resp.json()


# -- pure helpers ---------------------------------------------------------------

class TestHelpers:
    def test_parse_diff_counts_and_kinds(self):
        parsed = parse_unified_diff(
            "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
            "@@ -1,2 +1,2 @@\n-old\n+new\n ctx\n")
        assert parsed["file_count"] == 1
        assert parsed["additions"] == 1 and parsed["deletions"] == 1
        kinds = [line["kind"] for line in parsed["files"][0]["lines"]]
        assert kinds == ["meta", "meta", "hunk", "del", "add", "context"]

    def test_parse_diff_json_excerpt(self):
        parsed = parse_unified_diff(json.dumps(
            {"diff": "diff --git a/y b/y\n+++ b/y\n+hi\n"}))
        assert parsed["additions"] == 1

    def test_cost_aggregation_envelopes_and_alerts(self):
        jobs = [
            {"id": "a", "task": "t", "state": "done",
             "finished_at": "2026-12-25T10:00:00+00:00",
             "result": {"budget": {"cost_usd": 4.5},
                        "model_calls": [{"cost_usd": 4.5, "usage":
                                         {"total_tokens": 100}}]}},
            {"id": "b", "task": "u", "state": "done",
             "finished_at": "2026-11-01T10:00:00+00:00",
             "result": {"model_calls": [{"cost_usd": 1.0}]}},
        ]
        out = aggregate_costs(jobs, [], {
            "max_cost_per_job_usd": 1.0, "max_cost_per_day_usd": 5.0,
            "max_cost_per_month_usd": 50.0}, today="2026-12-25")
        assert out["jobs"]["day"]["spent_usd"] == 4.5
        assert out["jobs"]["day"]["alert"] == "warning"  # 90%
        assert out["jobs"]["month"]["spent_usd"] == 4.5
        assert out["jobs"]["all_time_usd"] == 5.5
        assert out["jobs"]["tokens_total"] == 100
        assert out["alerts"][0]["scope"] == "day"

    def test_compute_backends_honest_states(self):
        backends = {b["kind"]: b for b in compute_backends()}
        assert backends["cloud-generic"]["status"] == "not_configured"
        assert backends["termux"]["tier"] == "proot"
        assert backends["local-agent"]["status"] == "available"


# -- auth / step-up / CSRF --------------------------------------------------------

DEV_GETS = ["/api/dev/overview", "/api/dev/jobs", "/api/dev/approvals",
            "/api/dev/policy", "/api/dev/lessons", "/api/dev/routing",
            "/api/dev/costs", "/api/dev/compute", "/api/dev/workspaces",
            "/api/dev/history", "/api/dev/explorer/proposals"]


class TestAuth:
    @pytest.mark.parametrize("path", DEV_GETS)
    def test_dev_gets_require_auth(self, client, path):
        assert client.get(path).status_code == 401

    def test_dev_mutations_require_auth(self, client):
        assert client.post("/api/dev/jobs", json={
            "task": "x", "workspace_root": "/tmp"}).status_code == 401
        assert client.post("/api/dev/demo/seed").status_code == 401
        assert client.post("/api/dev/terminal/run", json={
            "workspace_root": "/tmp", "argv": ["ls"]}).status_code == 401

    def test_sensitive_routes_require_stepup(self, client):
        seeded = _seed(client)
        job_id = seeded["job_id"]
        assert client.post(
            f"/api/dev/jobs/{job_id}/rollback").status_code == 403
        assert client.post(
            f"/api/dev/jobs/{job_id}/evidence").status_code == 403
        lesson_id = next(iter(seeded["lessons"].values()))
        assert client.post(
            f"/api/dev/lessons/{lesson_id}/approve").status_code == 403
        assert client.post("/api/dev/routing/pins", json={
            "scope": "coding", "model": "DeepSeek-V4.1-Flash"}
        ).status_code == 403
        assert client.post("/api/dev/terminal/run", json={
            "workspace_root": seeded["workspace"],
            "argv": ["python3", "--version"]}).status_code == 403
        assert client.post("/api/dev/demo/seed").status_code == 403

    def test_stepup_bound_to_resource(self, client):
        seeded = _seed(client)
        wrong = _stepup(client, "POST", "/api/dev/routing/pins")
        resp = client.post(
            f"/api/dev/jobs/{seeded['job_id']}/evidence", headers=wrong)
        assert resp.status_code == 403

    def test_csrf_origin_rejected(self, client):
        _login(client)
        resp = client.post(
            "/api/dev/jobs",
            json={"task": "x", "workspace_root": "/tmp"},
            headers={"Origin": "https://evil.example"})
        assert resp.status_code == 403

    def test_security_headers_present(self, client):
        _login(client)
        resp = client.get("/api/dev/overview")
        assert "content-security-policy" in resp.headers
        assert "unsafe-inline" not in resp.headers[
            "content-security-policy"].split("script-src")[1].split(";")[0]
        assert resp.headers.get("cache-control") == "no-store"


# -- jobs -------------------------------------------------------------------------

class TestJobs:
    def test_seed_then_list_detail_diff_verdict_costs(self, client):
        seeded = _seed(client)
        jobs = client.get("/api/dev/jobs").json()["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["state"] == "done"
        assert jobs[0]["verdict"] == "pass"
        assert jobs[0]["cost_usd"] == pytest.approx(0.00078)
        detail = client.get(f"/api/dev/jobs/{seeded['job_id']}").json()
        assert detail["plan"]["summary"]
        assert detail["diff"]["file_count"] == 1
        assert detail["diff"]["additions"] == 2
        assert detail["defects_detail"][0]["severity"] == "medium"
        assert len(detail["model_calls"]) == 2
        assert detail["events"]
        events = client.get(
            f"/api/dev/jobs/{seeded['job_id']}/events?after=0").json()
        assert events["last_id"] >= 1
        costs = client.get("/api/dev/costs").json()
        assert costs["jobs"]["all_time_usd"] == pytest.approx(0.00078)
        assert costs["jobs"]["day"]["limit_usd"] == 5.0

    def test_submit_queues_and_cancel(self, client, tmp_ws):
        _login(client)
        ws = tmp_ws / "repo"
        ws.mkdir()
        resp = client.post("/api/dev/jobs", json={
            "task": "Fix the thing", "workspace_root": str(ws),
            "project_id": "demo"})
        assert resp.status_code == 201, resp.text
        job = resp.json()
        assert job["state"] == "queued" and job["autonomy_level"] == 2
        cancelled = client.post(f"/api/dev/jobs/{job['id']}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["state"] == "cancelled"

    def test_submit_rejects_missing_workspace_and_untrusted(self, client,
                                                             tmp_ws):
        _login(client)
        assert client.post("/api/dev/jobs", json={
            "task": "x", "workspace_root": str(tmp_ws / "nope")}
        ).status_code == 400
        ws = tmp_ws / "repo2"
        ws.mkdir()
        assert client.post("/api/dev/jobs", json={
            "task": "x", "workspace_root": str(ws),
            "project_id": "not-trusted", "trusted": True}
        ).status_code == 403

    def test_unknown_job_404(self, client):
        _login(client)
        assert client.get("/api/dev/jobs/nope").status_code in (400, 404)

    def test_evidence_export_redacted(self, client):
        seeded = _seed(client)
        resp = client.post(
            f"/api/dev/jobs/{seeded['job_id']}/evidence",
            headers=_stepup(client, "POST",
                            f"/api/dev/jobs/{seeded['job_id']}/evidence"))
        assert resp.status_code == 200
        assert "attachment" in resp.headers.get("content-disposition", "")
        assert resp.json()["format"] == "nova-evidence-v1"

    def test_stream_once(self, client):
        seeded = _seed(client)
        with client.stream(
                "GET",
                f"/api/dev/jobs/{seeded['job_id']}/stream?once=1") as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "job-event" in body or "heartbeat" in body


# -- curation / approvals / routing -------------------------------------------------

class TestCuration:
    def test_quarantine_approve_and_flagged_unapprovable(self, client):
        seeded = _seed(client)
        queue = client.get(
            "/api/dev/lessons?state=quarantined").json()["lessons"]
        titles = {lesson["title"]: lesson for lesson in queue}
        assert "Guard empty-input division" in titles
        flagged = titles["Speed trick (poisoned demo)"]
        assert flagged["flagged"] and flagged["approvable"] is False
        # Flagged lesson cannot be approved even with step-up.
        resp = client.post(
            f"/api/dev/lessons/{flagged['id']}/approve",
            headers=_stepup(client, "POST",
                            f"/api/dev/lessons/{flagged['id']}/approve"))
        assert resp.status_code == 400
        # Normal quarantined lesson approves with step-up.
        lesson = titles["Guard empty-input division"]
        resp = client.post(
            f"/api/dev/lessons/{lesson['id']}/approve",
            headers=_stepup(client, "POST",
                            f"/api/dev/lessons/{lesson['id']}/approve"))
        assert resp.status_code == 200, resp.text
        assert resp.json()["state"] == "active"
        active = client.get("/api/dev/lessons?state=active").json()["lessons"]
        assert {entry["title"] for entry in active} >= {
            "Off-by-one in tail slicing", "Guard empty-input division"}

    def test_reject_scrubs_and_search(self, client):
        _seed(client)
        found = client.get("/api/dev/lessons?q=off-by-one").json()["lessons"]
        assert found
        queue = client.get(
            "/api/dev/lessons?state=quarantined").json()["lessons"]
        target = queue[0]
        resp = client.post(
            f"/api/dev/lessons/{target['id']}/reject",
            headers=_stepup(client, "POST",
                            f"/api/dev/lessons/{target['id']}/reject"))
        assert resp.status_code == 200
        assert resp.json()["state"] == "deleted"
        assert resp.json()["body"] == ""

    def test_approvals_and_policy_views(self, client):
        _seed(client)
        approvals = client.get("/api/dev/approvals").json()
        assert approvals["operations"] == []
        policy = client.get("/api/dev/policy").json()
        assert policy["approval_policy"]["default_autonomy"] == 2
        assert policy["approval_policy"]["push_enabled"] is False

    def test_routing_shadow_decisions_explain_and_pin(self, client):
        _seed(client)
        routing = client.get("/api/dev/routing").json()
        assert routing["config"]["mode"] == "shadow"
        assert routing["decisions"]
        decision_id = routing["decisions"][0]["id"]
        explain = client.get(
            f"/api/dev/routing/decisions/{decision_id}/explain")
        assert explain.status_code == 200
        assert "demo seed" in explain.json()["explain"] or \
            "shadow" in explain.json()["explain"]
        resp = client.post(
            "/api/dev/routing/pins",
            json={"scope": "coding", "model": "GLM-5.3-Flash"},
            headers=_stepup(client, "POST", "/api/dev/routing/pins",
                            params={"scope": "coding",
                                    "model": "GLM-5.3-Flash"}))
        assert resp.status_code == 200
        assert resp.json()["pins"]["coding"] == "GLM-5.3-Flash"
        # Unknown model refused (with a fresh step-up).
        resp = client.post(
            "/api/dev/routing/pins",
            json={"scope": "coding", "model": "not-a-model"},
            headers=_stepup(client, "POST", "/api/dev/routing/pins",
                            params={"scope": "coding",
                                    "model": "not-a-model"}))
        assert resp.status_code == 400
        # Clear the pin.
        resp = client.post(
            "/api/dev/routing/pins",
            json={"scope": "coding", "model": None},
            headers=_stepup(client, "POST", "/api/dev/routing/pins",
                            params={"scope": "coding", "model": None}))
        assert resp.status_code == 200
        assert "coding" not in resp.json()["pins"]


# -- explorer / terminal -------------------------------------------------------------

class TestExplorerTerminal:
    def test_explorer_allowlist_and_jail(self, client, tmp_ws):
        seeded = _seed(client)
        ws = seeded["workspace"]
        listing = client.get("/api/dev/explorer",
                             params={"workspace_root": ws})
        assert listing.status_code == 200
        paths = {entry["path"] for entry in listing.json()["entries"]}
        assert "calc.py" in paths
        # Arbitrary filesystem roots are refused.
        assert client.get("/api/dev/explorer", params={
            "workspace_root": str(tmp_ws)}).status_code == 403
        # Traversal inside an allowlisted workspace is jailed.
        assert client.get("/api/dev/explorer/file", params={
            "workspace_root": ws, "path": "../secrets.json"}
        ).status_code == 400
        view = client.get("/api/dev/explorer/file", params={
            "workspace_root": ws, "path": "calc.py"})
        assert view.status_code == 200
        assert view.json()["untrusted"] is True
        assert "last_n" in view.json()["content"]

    def test_edit_proposal_flow(self, client):
        seeded = _seed(client)
        ws = seeded["workspace"]
        resp = client.post("/api/dev/explorer/edit-proposal", json={
            "workspace_root": ws, "path": "calc.py",
            "old": "return sum(values) / len(values) if values else 0.0",
            "new": "return sum(values) / len(values) if values else 0"})
        assert resp.status_code == 201, resp.text
        proposal = resp.json()
        assert proposal["status"] == "pending"
        assert "+    return" in proposal["preview_diff"]
        # Not applied until step-up approval.
        before = Path(ws, "calc.py").read_text()
        assert "else 0.0" in before
        resp = client.post(
            f"/api/dev/explorer/proposals/{proposal['id']}/decide"
            "?approve=true",
            headers=_stepup(
                client, "POST",
                f"/api/dev/explorer/proposals/{proposal['id']}/decide",
                params={"approve": True}))
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "applied"
        assert "else 0\n" in Path(ws, "calc.py").read_text()
        # Double-decide refused.
        resp = client.post(
            f"/api/dev/explorer/proposals/{proposal['id']}/decide"
            "?approve=false",
            headers=_stepup(
                client, "POST",
                f"/api/dev/explorer/proposals/{proposal['id']}/decide",
                params={"approve": False}))
        assert resp.status_code == 409

    def test_edit_proposal_requires_unique_match(self, client):
        seeded = _seed(client)
        resp = client.post("/api/dev/explorer/edit-proposal", json={
            "workspace_root": seeded["workspace"], "path": "calc.py",
            "old": "def ", "new": "def "})
        assert resp.status_code == 400

    def test_terminal_structured_only(self, client):
        seeded = _seed(client)
        ws = seeded["workspace"]
        resp = client.post(
            "/api/dev/terminal/run",
            json={"workspace_root": ws, "argv": ["python3", "--version"]},
            headers=_stepup(client, "POST", "/api/dev/terminal/run",
                            params={"workspace_root": ws,
                                    "argv": ["python3", "--version"]},
                            workspace_id=ws))
        assert resp.status_code == 200, resp.text
        assert resp.json()["exit_code"] == 0
        # Shell tricks and inline code are refused by classification.
        for argv in (["sh", "-c", "id"], ["python3", "-c", "import os"],
                     ["ls;id"], ["curl", "https://example.com"]):
            resp = client.post(
                "/api/dev/terminal/run",
                json={"workspace_root": ws, "argv": argv},
                headers=_stepup(client, "POST", "/api/dev/terminal/run",
                                params={"workspace_root": ws,
                                        "argv": argv},
                                workspace_id=ws))
            assert resp.status_code == 400, argv


# -- XSS / redaction ------------------------------------------------------------------

class TestXssRedaction:
    def test_frontend_has_no_innerhtml_sink(self):
        html = (Path(__file__).parent.parent / "nova" / "static"
                / "index.html").read_text(encoding="utf-8")
        assert "innerHTML" not in html
        assert "document.write" not in html
        assert 'id="tab-dev"' in html

    def test_script_payloads_stay_inert_data(self, client, tmp_ws):
        seeded = _seed(client)
        ws = Path(seeded["workspace"])
        (ws / "evil.md").write_text(XSS + "\napi_key=supersecretvalue\n")
        view = client.get("/api/dev/explorer/file", params={
            "workspace_root": str(ws), "path": "evil.md"})
        assert view.status_code == 200
        # Payload is returned as JSON data (frontend renders via
        # textContent); the inline secret is redacted server-side.
        assert "supersecretvalue" not in view.text
        assert "[redacted]" in view.text

    def test_lesson_script_payload_round_trips_as_data(self, client, tmp_ws):
        _seed(client)
        from nova.coding.dev_memory import DeveloperMemoryStore, DevMemoryEntry
        store = DeveloperMemoryStore(tmp_ws / "data" / "dev_memory.db")
        try:
            store.add(DevMemoryEntry(
                project_id="demo", category="convention", title=XSS,
                body=XSS, origin_class="agent_observation"), actor="agent")
        finally:
            store.close()
        lessons = client.get("/api/dev/lessons?state=quarantined").json()
        assert any(XSS in lesson["title"] for lesson in lessons["lessons"])
        # JSON content type: browsers never execute this as HTML.
        resp = client.get("/api/dev/lessons?state=quarantined")
        assert resp.headers["content-type"].startswith("application/json")


# -- misc views --------------------------------------------------------------------------

class TestMiscViews:
    def test_overview_compute_history(self, client):
        _seed(client)
        overview = client.get("/api/dev/overview").json()
        assert overview["jobs_total"] == 1
        assert overview["lessons"]["flagged"] == 1
        compute = client.get("/api/dev/compute").json()
        kinds = {b["kind"] for b in compute["backends"]}
        assert {"qemu-kvm", "virtualbox", "cloud-generic", "termux"} <= kinds
        history = client.get("/api/dev/history").json()
        assert history["benchmark_catalogue"]
        assert history["jobs"][0]["state"] == "done"

    def test_seed_idempotent_lessons(self, tmp_ws):
        paths = DevPaths(tmp_ws / "data")
        first = seed_demo_data(paths)
        second = seed_demo_data(paths)
        assert first["lessons"] == second["lessons"]

    def test_empty_state_views(self, client):
        _login(client)
        assert client.get("/api/dev/jobs").json() == {"jobs": []}
        assert client.get("/api/dev/lessons").json()["lessons"] == []
        assert client.get("/api/dev/routing").json()["decisions"] == []
        assert client.get("/api/dev/costs").json()["jobs"][
            "all_time_usd"] == 0.0
