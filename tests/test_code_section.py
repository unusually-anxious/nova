"""Code section tests (Part A).

Session transcript, plan-first via plan_review (incl. rejected-plan
no-execute), per-file diff approve/reject byte-identical revert,
inline approvals with exact full parameters (push/install/delete),
slash commands, @file mentions + jail, git branch/dirty, real test
panel output, refresh restore, and the static UI contract.

Execution uses a SCRIPTED worker (labelled fake model path) substituted
for ``build_code_worker``; it edits real files and runs the real pytest
suite through Runners, so diffs/tests/git evidence are real.  Auth and
step-up checks are the production ones (login session, not loopback
auto-session).
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.code_dashboard as code_module
import nova.dashboard as dashboard_module
from nova.coding.gitops import GitOps
from nova.coding.jobs import JobStore
from nova.coding.runners import Runners
from nova.coding.workspace import CodingWorkspace, WorkspaceRegistry
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

DASHBOARD_TOKEN = "code-section-test-token"
CALC_BEFORE = b"def add(a, b):\n    return a - b\n"
TEST_CALC = (b"from calc import add\n\n\n"
             b"def test_add():\n    assert add(2, 3) == 5\n")
HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")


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
def workspace(tmp_ws):
    project = tmp_ws / "project"
    ws = CodingWorkspace.init(project)
    (project / "calc.py").write_bytes(CALC_BEFORE)
    (project / "test_calc.py").write_bytes(TEST_CALC)
    git = GitOps(ws)
    git.add(["calc.py", "test_calc.py"])
    git.commit("initial calc")
    registry = WorkspaceRegistry(tmp_ws / "data" / "workspaces.json")
    registry.register("project", project)
    return project


@pytest.fixture()
def client(tmp_ws, seeded_secrets, workspace, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


class ScriptedWorker:
    """Scripted/mock model path for tests: fixes calc.py, adds a note,
    runs the REAL test suite, and finishes the durable job with real
    test evidence + labelled fake usage."""

    def __init__(self, tmp_ws, with_test_evidence=True):
        self.tmp_ws = tmp_ws
        self.with_test_evidence = with_test_evidence

    async def run(self, job_id):
        jobs = JobStore(self.tmp_ws / "data" / "coding-jobs" / "jobs.db")
        try:
            job = jobs.get(job_id)
            root = Path(job.workspace_root)
            calc = root / "calc.py"
            if calc.exists():
                calc.write_bytes(
                    calc.read_bytes().replace(b"a - b", b"a + b"))
            note = root / "notes.txt"
            if not note.exists():
                note.write_text("scripted note\n", encoding="utf-8")
            jobs.record_event(job_id, "edit",
                              {"path": "calc.py", "tool": "replace_block"})
            result = {"success": True,
                      "model_calls": [{
                          "model": "scripted-fake", "cost_usd": 0.001,
                          "usage": {"total_tokens": 123}}],
                      "budget": {"cost_usd": 0.001}}
            if self.with_test_evidence:
                test_result = Runners(
                    CodingWorkspace.open_existing(root)).run_tests(
                        timeout=120)
                jobs.record_event(job_id, "test_run",
                                  {"exit_code": test_result["exit_code"],
                                   "passed": test_result["passed"]})
                result["test_result"] = test_result
            for state in ("understanding", "planning", "implementing",
                          "testing", "verifying", "reporting"):
                jobs.transition(job_id, state)
            return jobs.transition(job_id, "done", result=result)
        finally:
            jobs.close()

    def close(self):
        pass


@pytest.fixture()
def scripted(tmp_ws, monkeypatch):
    monkeypatch.setattr(
        code_module, "build_code_worker",
        lambda core: ScriptedWorker(tmp_ws))


def _login(client) -> None:
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text


def _stepup(client, method, resource, params=None):
    resp = client.post("/api/security/stepup", json={
        "token": DASHBOARD_TOKEN, "method": method, "resource": resource,
        "params": params or {}, "workspace_id": "default",
        "ceiling": None})
    assert resp.status_code == 200, resp.text
    return {"X-Nova-Stepup": resp.json()["nonce"]}


def _session(client, workspace) -> dict:
    _login(client)
    resp = client.post("/api/code/sessions",
                       json={"workspace_root": str(workspace)})
    assert resp.status_code == 201, resp.text
    return resp.json()


def _send(client, sid, text, sensitive=False):
    path = f"/api/code/sessions/{sid}/message"
    headers = _stepup(client, "POST", path, {"text": text}) \
        if sensitive else {}
    return client.post(path, json={"text": text}, headers=headers)


def _decide(client, path, approved=True):
    return client.post(
        path, json={"approved": approved},
        headers=_stepup(client, "POST", path, {"approved": approved}))


def _kinds(session):
    return [e["kind"] for e in session["events"]]


# -- auth / workspace picker ---------------------------------------------------

class TestAuthAndWorkspaces:
    def test_code_routes_require_auth(self, client, workspace):
        assert client.get("/api/code/workspaces").status_code == 401
        assert client.get("/api/code/sessions").status_code == 401
        assert client.post("/api/code/sessions", json={
            "workspace_root": str(workspace)}).status_code == 401

    def test_workspace_picker_branch_dirty_and_session(
            self, client, workspace):
        _login(client)
        data = client.get("/api/code/workspaces").json()
        entry = next(w for w in data["workspaces"]
                     if w["root"] == str(workspace.resolve()))
        assert entry["branch"] == "main"
        assert entry["dirty"] is False
        (workspace / "calc.py").write_bytes(CALC_BEFORE + b"# dirty\n")
        data = client.get("/api/code/workspaces").json()
        entry = next(w for w in data["workspaces"]
                     if w["root"] == str(workspace.resolve()))
        assert entry["dirty"] is True
        session = _session(client, workspace)
        assert session["git"]["branch"] == "main"
        assert session["git"]["dirty"] is True
        assert "session" in _kinds(session)
        assert session["slash_commands"] == [
            "/plan", "/test", "/diff", "/status", "/commit", "/push",
            "/stop"]

    def test_non_allowlisted_workspace_refused(self, client, tmp_ws):
        _login(client)
        resp = client.post("/api/code/sessions",
                           json={"workspace_root": str(tmp_ws)})
        assert resp.status_code == 403

    def test_create_workspace_requires_stepup(self, client):
        _login(client)
        assert client.post("/api/code/workspaces",
                           json={"name": "fresh"}).status_code == 403
        resp = client.post(
            "/api/code/workspaces", json={"name": "fresh"},
            headers=_stepup(client, "POST", "/api/code/workspaces",
                            {"name": "fresh"}))
        assert resp.status_code == 201, resp.text
        assert resp.json()["branch"] == "main"
        session = client.post("/api/code/sessions", json={
            "workspace_root": resp.json()["root"]})
        assert session.status_code == 201, session.text


# -- execution, diffs, tests, usage ---------------------------------------------

class TestExecutionAndDiffs:
    def test_trivial_task_executes_with_real_evidence(
            self, client, workspace, scripted):
        session = _session(client, workspace)
        sid = session["id"]
        # Executing a task is sensitive: no step-up, no run.
        assert _send(client, sid, "fix @calc.py").status_code == 403
        resp = _send(client, sid, "fix @calc.py", sensitive=True)
        assert resp.status_code == 200, resp.text
        out = resp.json()
        assert out["status"] == "done"
        assert out["usage"]["tokens"] == 123
        assert out["usage"]["cost_usd"] == 0.001
        assert out["tests"]["passed"] >= 1
        assert out["tests"]["exit_code"] == 0
        assert "passed" in out["tests"]["output_tail"]
        for kind in ("user", "tool", "diff", "tests", "assistant"):
            assert kind in _kinds(out), kind
        changes = {c["path"]: c for c in out["changes"]}
        assert set(changes) == {"calc.py", "notes.txt"}
        assert changes["calc.py"]["status"] == "pending"
        assert "-    return a - b" in changes["calc.py"]["diff"]
        assert "+    return a + b" in changes["calc.py"]["diff"]
        # Refresh restore: transcript + pending diffs survive a reload.
        again = client.get(f"/api/code/sessions/{sid}").json()
        assert again["status"] == "done"
        assert len(again["changes"]) == 2
        assert again["tests"]["passed"] >= 1

    def test_diff_approve_and_reject_reverts_byte_identical(
            self, client, workspace, scripted):
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid, "fix @calc.py", sensitive=True).json()
        changes = {c["path"]: c for c in out["changes"]}
        # Diff decisions are sensitive too.
        path = f"/api/code/sessions/{sid}/diffs/" \
               f"{changes['calc.py']['id']}/decide"
        assert client.post(path, json={"approved": False}
                           ).status_code == 403
        out = _decide(client, path, approved=False).json()
        assert (workspace / "calc.py").read_bytes() == CALC_BEFORE
        note_path = f"/api/code/sessions/{sid}/diffs/" \
                    f"{changes['notes.txt']['id']}/decide"
        out = _decide(client, note_path, approved=True).json()
        statuses = {c["path"]: c["status"] for c in out["changes"]}
        assert statuses == {"calc.py": "rejected",
                            "notes.txt": "approved"}
        # /commit proposes exact params; approving commits only the
        # approved file.
        out = _send(client, sid, "/commit add scripted note").json()
        approval = next(a for a in out["approvals"]
                        if a["status"] == "pending")
        assert approval["kind"] == "commit"
        assert approval["params"]["files"] == ["notes.txt"]
        # Scoped commit: exactly the approved files, never the
        # whole index (unrelated staged work stays staged).
        assert approval["params"]["commands"][1] == [
            "git", "commit", "-m", "add scripted note",
            "--only", "--", "notes.txt"]
        assert approval["params"]["branch"] == "main"
        assert approval["params"]["head"]
        assert approval["params"]["file_states"][0]["path"] == "notes.txt"
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "approved"
        log = GitOps(CodingWorkspace.open_existing(workspace)).log(1)
        assert log[0]["subject"] == "add scripted note"

    def test_done_requires_test_evidence(
            self, client, workspace, tmp_ws, monkeypatch):
        monkeypatch.setattr(
            code_module, "build_code_worker",
            lambda core: ScriptedWorker(tmp_ws, with_test_evidence=False))
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid, "fix @calc.py", sensitive=True).json()
        assert out["status"] == "needs_test_evidence"
        assert any("not claiming done" in str(e["payload"].get("text", ""))
                   for e in out["events"])
        out = _send(client, sid, "/test", sensitive=True).json()
        assert out["tests"]["passed"] >= 1
        assert out["status"] == "done"


# -- plan-first -------------------------------------------------------------------

class TestPlanFirst:
    TASK = ("Build an expense tracker app with storage, a CLI, "
            "and tests across multiple files")

    def test_nontrivial_plans_first_and_rejected_plan_never_executes(
            self, client, workspace, scripted):
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid, self.TASK, sensitive=True).json()
        assert out["status"] == "plan_review"
        assert out["pending_plan"]["steps"]
        assert out["job_id"] is None
        assert (workspace / "calc.py").read_bytes() == CALC_BEFORE
        assert not (workspace / "notes.txt").exists()
        # Refresh mid-plan restores the pending plan.
        again = client.get(f"/api/code/sessions/{sid}").json()
        assert again["pending_plan"]["goal_id"] == \
            out["pending_plan"]["goal_id"]
        # Plan decision requires step-up.
        path = f"/api/code/sessions/{sid}/plan/decide"
        assert client.post(path, json={"approved": False}
                           ).status_code == 403
        out = _decide(client, path, approved=False).json()
        assert out["status"] == "plan_rejected"
        assert out["pending_plan"] is None
        assert out["job_id"] is None
        assert not (workspace / "notes.txt").exists()
        # M7: the rejected plan's steps are cancelled and cannot be
        # released afterwards.
        goals = client.get("/api/goals").json()
        goal = next(g for g in goals
                    if g["id"] == again["pending_plan"]["goal_id"])
        assert goal["status"] == "active"
        assert goal["tasks"]
        assert all(t["status"] == "cancelled" for t in goal["tasks"])
        assert _decide(client, path, approved=True).status_code == 409
        assert not (workspace / "notes.txt").exists()

    def test_approved_plan_executes(self, client, workspace, scripted):
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid, "/plan " + self.TASK).json()
        assert out["status"] == "plan_review"
        assert not (workspace / "notes.txt").exists()
        out = _decide(client, f"/api/code/sessions/{sid}/plan/decide",
                      approved=True).json()
        assert out["status"] == "done"
        assert out["job_id"]
        assert (workspace / "notes.txt").exists()
        assert out["tests"]["passed"] >= 1


# -- slash commands -----------------------------------------------------------------

class TestSlashCommands:
    def test_status_diff_test_stop_and_unknown(
            self, client, workspace, scripted):
        session = _session(client, workspace)
        sid = session["id"]
        (workspace / "calc.py").write_bytes(CALC_BEFORE + b"# dirty\n")
        out = _send(client, sid, "/status").json()
        status_events = [e for e in out["events"]
                         if e["kind"] == "status"]
        assert "main" in status_events[-1]["payload"]["text"]
        assert "dirty" in status_events[-1]["payload"]["text"]
        out = _send(client, sid, "/diff").json()
        diff_events = [e for e in out["events"] if e["kind"] == "diff"]
        assert "# dirty" in diff_events[-1]["payload"]["text"]
        # /test runs the real suite: the seeded bug fails for real.
        assert _send(client, sid, "/test").status_code == 403
        out = _send(client, sid, "/test test_calc.py",
                    sensitive=True).json()
        assert out["tests"]["exit_code"] != 0
        assert out["tests"]["failed"] == 1
        assert "FAILED" in out["tests"]["output_tail"]
        out = _send(client, sid, "/bogus").json()
        assert any("Unknown command" in str(e["payload"].get("text", ""))
                   for e in out["events"])
        out = _send(client, sid, "/stop").json()
        assert out["status"] == "stopped"

    def test_commit_refused_while_diffs_pending(
            self, client, workspace, scripted):
        session = _session(client, workspace)
        sid = session["id"]
        _send(client, sid, "fix @calc.py", sensitive=True)
        out = _send(client, sid, "/commit too soon").json()
        assert not [a for a in out["approvals"]
                    if a["status"] == "pending"]
        assert any("pending diff" in str(e["payload"].get("text", ""))
                   for e in out["events"])

    def test_push_proposal_exact_params_and_explicit_approval(
            self, client, workspace, tmp_ws):
        ws = CodingWorkspace.open_existing(workspace)
        bare = tmp_ws / "remote.git"
        bare.mkdir()
        import subprocess
        subprocess.run(["git", "init", "--bare", str(bare)],
                       check=True, capture_output=True)
        ws.git("remote", "add", "origin", str(bare))
        ws.git("checkout", "-b", "feature")
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid, "/push origin feature").json()
        approval = next(a for a in out["approvals"]
                        if a["status"] == "pending")
        assert approval["kind"] == "push"
        assert approval["params"]["argv"] == [
            "git", "push", "origin", "feature"]
        assert approval["params"]["force"] is False
        assert approval["params"]["commits"]
        # Nothing pushed before explicit approval + step-up.
        refs = subprocess.run(
            ["git", "-C", str(bare), "branch", "--list"],
            capture_output=True, text=True).stdout
        assert "feature" not in refs
        path = f"/api/code/sessions/{sid}/approvals/" \
               f"{approval['id']}/decide"
        assert client.post(path, json={"approved": True}
                           ).status_code == 403
        out = _decide(client, path, approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "approved"
        refs = subprocess.run(
            ["git", "-C", str(bare), "branch", "--list"],
            capture_output=True, text=True).stdout
        assert "feature" in refs

    def test_push_protected_branch_refused_after_approval(
            self, client, workspace):
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid, "/push").json()
        approval = next(a for a in out["approvals"]
                        if a["status"] == "pending")
        assert approval["params"]["branch"] == "main"
        assert approval["params"]["protected_branch"] is True
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "failed"


# -- inline approvals: exact full parameters ---------------------------------------

class TestInlineApprovals:
    def test_delete_and_install_ops_show_exact_full_params(
            self, client, workspace):
        session = _session(client, workspace)
        sid = session["id"]
        core = dashboard_module._STATE.core
        assert core is not None
        long_path = "projects/demo/" + "x" * 1600 + ".txt"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ops = [
            ("delete_file", {"project_id": "demo", "path": long_path},
             "sensitive"),
            ("run_command",
             {"project_id": "demo",
              "argv": ["pip", "install", "requests==2.32.0"]},
             "sensitive"),
        ]
        op_ids = []
        for tool_name, args, risk in ops:
            op_id = uuid.uuid4().hex
            op_ids.append(op_id)
            core.db.execute(
                "INSERT INTO operations(id, intent_id, tool_name,"
                " args_json, idempotency_key, state, risk_class,"
                " created_at, updated_at) VALUES(?,?,?,?,?,"
                " 'awaiting_approval', ?, ?, ?)",
                (op_id, uuid.uuid4().hex, tool_name, json.dumps(args),
                 uuid.uuid4().hex, risk, now, now))
        out = client.get(f"/api/code/sessions/{sid}").json()
        by_id = {a["id"]: a for a in out["approvals"]}
        delete_op = by_id["op:" + op_ids[0]]
        # Exact full parameters: the 1600-char path is shown whole.
        assert long_path in delete_op["params_text"]
        assert delete_op["params"]["path"] == long_path
        assert delete_op["params_truncated"] is False
        install_op = by_id["op:" + op_ids[1]]
        assert install_op["params"]["argv"] == [
            "pip", "install", "requests==2.32.0"]
        # Denying executes nothing.
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/op:{op_ids[0]}/decide",
            approved=False).json()
        assert "op:" + op_ids[0] not in {
            a["id"] for a in out["approvals"] if a["status"] == "pending"}
        row = core.db.query_one(
            "SELECT state FROM operations WHERE id = ?", (op_ids[0],))
        assert row["state"] == "failed"


# -- jail / mentions / stream ---------------------------------------------------------

class TestJailAndStream:
    def test_mention_escape_refused(self, client, workspace, scripted):
        (workspace.parent / "secret.txt").write_text("nope")
        session = _session(client, workspace)
        sid = session["id"]
        resp = _send(client, sid, "fix @../secret.txt", sensitive=True)
        assert resp.status_code == 400
        out = client.get(f"/api/code/sessions/{sid}").json()
        assert out["job_id"] is None
        assert any("refused" in str(e["payload"].get("text", ""))
                   for e in out["events"])

    def test_test_path_escape_refused(self, client, workspace):
        session = _session(client, workspace)
        resp = _send(client, session["id"], "/test ../outside.py",
                     sensitive=True)
        assert resp.status_code == 400

    def test_stream_replays_transcript(self, client, workspace):
        session = _session(client, workspace)
        sid = session["id"]
        _send(client, sid, "/status")
        resp = client.get(f"/api/code/sessions/{sid}/stream?once=1")
        assert resp.status_code == 200
        assert "code-event" in resp.text
        assert "session" in resp.text


# -- end-to-end + revert/live-row details ----------------------------------------------

class TestEndToEnd:
    def test_plan_execute_diff_commit_flow(
            self, client, workspace, scripted):
        """Acceptance shape (scripted model): plan -> approve -> files
        -> real pytest output -> diff approve -> commit proposal."""
        session = _session(client, workspace)
        sid = session["id"]
        out = _send(client, sid,
                    "Build an expense tracker app with storage and "
                    "tests across multiple files",
                    sensitive=True).json()
        assert out["status"] == "plan_review"
        out = _decide(client, f"/api/code/sessions/{sid}/plan/decide",
                      approved=True).json()
        assert out["status"] == "done"
        assert out["tests"]["passed"] >= 1
        assert "passed" in out["tests"]["output_tail"]
        for change in list(out["changes"]):
            out = _decide(
                client,
                f"/api/code/sessions/{sid}/diffs/{change['id']}/decide",
                approved=True).json()
        out = _send(client, sid, "/commit expense tracker slice").json()
        approval = next(a for a in out["approvals"]
                        if a["status"] == "pending")
        assert set(approval["params"]["files"]) == {
            "calc.py", "notes.txt"}
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        assert next(a for a in out["approvals"]
                    if a["id"] == approval["id"])["status"] == "approved"

    def test_deleted_file_reject_restores_bytes(self, tmp_path):
        from nova.code_dashboard import (
            CodeSessionStore, _record_changes, _revert_change,
            _snapshot)
        root = tmp_path / "ws"
        root.mkdir()
        target = root / "gone.txt"
        original = b"keep me\r\nbyte-identical\x00tail\n"
        target.write_bytes(original)
        before, _ = _snapshot(root)
        target.unlink()
        after, _ = _snapshot(root)
        store = CodeSessionStore(tmp_path / "sessions.db")
        try:
            session = store.create_session(str(root), "ws")
            changes = _record_changes(store, session["id"], before,
                                      after)
            assert len(changes) == 1
            assert changes[0]["change_kind"] == "deleted"
            _revert_change(CodingWorkspace.open_existing(root),
                           changes[0])
            assert target.read_bytes() == original
        finally:
            store.close()

    def test_running_session_surfaces_live_job_rows(
            self, client, workspace, tmp_ws):
        session = _session(client, workspace)
        sid = session["id"]
        jobs = JobStore(tmp_ws / "data" / "coding-jobs" / "jobs.db")
        try:
            job = jobs.create_job("live task", str(workspace))
            jobs.record_event(job.id, "edit", {"path": "calc.py"})
        finally:
            jobs.close()
        store = code_module.CodeSessionStore(
            tmp_ws / "data" / "code_sessions.db")
        try:
            store.update_session(sid, status="running", job_id=job.id)
        finally:
            store.close()
        out = client.get(f"/api/code/sessions/{sid}").json()
        live = [e for e in out["events"] if e["kind"] == "tool"
                and e["payload"].get("name") == "edit"]
        assert live and "calc.py" in live[-1]["payload"]["detail"]


# -- static UI contract -----------------------------------------------------------------

class TestUiContract:
    def test_code_tab_and_panels_present(self):
        assert 'data-tab="code"' in HTML
        for element_id in (
                "tab-code", "code-workspace-select", "code-git-pill",
                "code-model-pill", "code-usage", "code-stop-btn",
                "code-session-select", "code-new-session-btn",
                "code-transcript", "code-input", "code-send-btn",
                "code-changes", "code-tests", "code-approvals",
                "code-mention-box"):
            assert f'id="{element_id}"' in HTML, element_id
        for endpoint in ("/api/code/workspaces", "/api/code/sessions",
                         "/plan/decide", "/diffs/", "/approvals/",
                         "/stop", "/files?q="):
            assert endpoint in HTML, endpoint
        for command in ("/plan", "/test", "/diff", "/status", "/commit",
                        "/push", "/stop"):
            assert command in HTML, command

    def test_one_script_no_forbidden_sinks_mobile_layout(self):
        assert HTML.count("<script>") == 1
        for forbidden in ("innerHTML", "localStorage", "sessionStorage",
                          "document.write", "prompt("):
            assert forbidden not in HTML, forbidden
        # Mobile: single column, composer sticky above the keyboard
        # area with safe-area padding; drawers/composer of the chat
        # section are untouched.
        assert ".code-layout { grid-template-columns: minmax(0, 1fr); }" \
            in HTML
        assert "position: sticky; bottom: 0" in HTML
        assert "env(safe-area-inset-bottom)" in HTML
        assert re.search(r"#tab-code\.page \{ max-width: 1180px; \}",
                         HTML)
