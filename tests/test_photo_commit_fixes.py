"""Regression tests for the external bug report on main f55fe1e.

1. Photo attachments: picker advertised 5 x 2 MiB but the 1 MB body
   cap rejected ~800 KB photos after base64; failures cleared the
   attachments.  Fix: browser resize/compress, chat-endpoint body
   limit sized to the advertised attachments, attachments preserved
   on send failure.
2. Code-tab commit scope: commit approval listed files but committed
   everything staged; diff reject left the staged version in the
   index; post-approval edits / branch switches were not checked.
   Fix: approval binds branch + HEAD + per-file content hash, commit
   is pathspec-scoped (--only) preserving unrelated staged work, and
   reject restores worktree AND index.
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.code_dashboard as code_module
import nova.dashboard as dashboard_module
from nova.coding.gitops import GitOps
from nova.coding.jobs import JobStore
from nova.coding.workspace import CodingWorkspace, WorkspaceRegistry
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

DASHBOARD_TOKEN = "photo-commit-fix-token"
CALC_BEFORE = b"def add(a, b):\n    return a - b\n"
HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")


@pytest.fixture()
def seeded_secrets(tmp_ws):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ef" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)


@pytest.fixture()
def workspace(tmp_ws):
    project = tmp_ws / "project"
    ws = CodingWorkspace.init(project)
    (project / "calc.py").write_bytes(CALC_BEFORE)
    (project / "other.txt").write_text("other base\n", encoding="utf-8")
    git = GitOps(ws)
    git.add(["calc.py", "other.txt"])
    git.commit("initial")
    registry = WorkspaceRegistry(tmp_ws / "data" / "workspaces.json")
    registry.register("project", project)
    return project


@pytest.fixture()
def client(tmp_ws, seeded_secrets, workspace, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


def _login(client):
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text


def _stepup(client, method, resource, params=None):
    resp = client.post("/api/security/stepup", json={
        "token": DASHBOARD_TOKEN, "method": method, "resource": resource,
        "params": params or {}, "workspace_id": "default",
        "ceiling": None})
    assert resp.status_code == 200, resp.text
    return {"X-Nova-Stepup": resp.json()["nonce"]}


def _git(workspace, *args):
    return subprocess.run(["git", *args], cwd=workspace, check=True,
                          capture_output=True, text=True).stdout


class ScriptedWorker:
    """Scripted/mock model: edits calc.py, adds notes.txt, real job."""

    def __init__(self, tmp_ws):
        self.tmp_ws = tmp_ws

    async def run(self, job_id):
        jobs = JobStore(self.tmp_ws / "data" / "coding-jobs" / "jobs.db")
        try:
            job = jobs.get(job_id)
            root = Path(job.workspace_root)
            calc = root / "calc.py"
            calc.write_bytes(calc.read_bytes().replace(b"a - b", b"a + b"))
            (root / "notes.txt").write_text("scripted note\n",
                                            encoding="utf-8")
            result = {"success": True, "model_calls": [],
                      "budget": {"cost_usd": 0.0},
                      "test_result": {"exit_code": 0, "passed": 1,
                                      "failed": 0,
                                      "output_tail": "1 passed"}}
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
    monkeypatch.setattr(code_module, "build_code_worker",
                        lambda core: ScriptedWorker(tmp_ws))


def _session(client, workspace):
    _login(client)
    resp = client.post("/api/code/sessions",
                       json={"workspace_root": str(workspace)})
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _send(client, sid, text, sensitive=False):
    path = f"/api/code/sessions/{sid}/message"
    headers = _stepup(client, "POST", path, {"text": text}) \
        if sensitive else {}
    return client.post(path, json={"text": text}, headers=headers)


def _decide(client, path, approved=True):
    return client.post(
        path, json={"approved": approved},
        headers=_stepup(client, "POST", path, {"approved": approved}))


def _run_job(client, workspace):
    sid = _session(client, workspace)
    out = _send(client, sid, "fix @calc.py", sensitive=True).json()
    changes = {c["path"]: c for c in out["changes"]}
    assert set(changes) == {"calc.py", "notes.txt"}, out
    return sid, changes


def _approve_notes_and_propose_commit(client, sid, changes):
    _decide(client,
            f"/api/code/sessions/{sid}/diffs/{changes['notes.txt']['id']}"
            "/decide", approved=True)
    _decide(client,
            f"/api/code/sessions/{sid}/diffs/{changes['calc.py']['id']}"
            "/decide", approved=False)
    out = _send(client, sid, "/commit add note").json()
    approval = next(a for a in out["approvals"]
                    if a["status"] == "pending")
    assert approval["params"]["files"] == ["notes.txt"]
    return approval


# -- 1. photo attachments ------------------------------------------------

def _photo_attachment(nbytes):
    data = b"\xff\xd8\xff\xe0" + b"\x11" * (nbytes - 4)
    return {"name": "photo.jpg", "mime": "image/jpeg",
            "size": len(data),
            "data_base64": base64.b64encode(data).decode()}


class TestPhotoLimits:
    def test_large_photo_over_1mb_body_accepted(self, client):
        """900 KB photo -> ~1.2 MB base64 body: was 413, must pass."""
        _login(client)
        resp = client.post("/api/chat", json={
            "message": "what is in this photo?",
            "attachments": [_photo_attachment(900_000)]})
        assert resp.status_code == 200, resp.text[:500]

    def test_five_advertised_attachments_fit(self, client):
        """5 x 2 MiB fits easily; advertised photo cap is now
        5 x 20 MiB original (see test_original_photos.py)."""
        _login(client)
        atts = [_photo_attachment(2 * 1024 * 1024) for _ in range(5)]
        resp = client.post("/api/chat", json={
            "message": "five photos", "attachments": atts})
        assert resp.status_code == 200, resp.text[:500]

    def test_oversize_chat_body_still_refused(self, client):
        # Beyond the advertised 5 x 20 MiB original-photo cap the
        # chat body limit still refuses (413 before parsing).
        _login(client)
        resp = client.post("/api/chat", json={
            "message": "x" * 150_000_000, "attachments": []})
        assert resp.status_code == 413

    def test_non_chat_endpoint_keeps_1mb_cap(self, client):
        resp = client.post("/api/login",
                           json={"token": "x" * 1_100_000})
        assert resp.status_code == 413

    def test_picker_sends_original_and_preserves_attachments(self):
        # Kai reversed resize/compress 2027-01-02: original photos,
        # no resizing at all (caps in test_original_photos.py).
        assert "resizeImageFile" not in HTML
        assert "PHOTO_MAX_BYTES = 20 * 1024 * 1024" in HTML
        # HEIC refused honestly in the picker.
        assert "heic" in HTML.lower()
        # Send failure restores attachments for retry, not just text.
        assert "sentAttachments" in HTML
        catch = HTML.split("Degraded/offline: preserve the draft")[1][:600]
        assert "pendingAttachments" in catch
        assert "renderAttachRow" in catch


# -- 2. commit scope -------------------------------------------------------

class TestCommitScope:
    def test_prestaged_unrelated_file_excluded_and_still_staged(
            self, client, workspace, scripted):
        sid, changes = _run_job(client, workspace)
        # User pre-stages an unrelated change before approving commit.
        (workspace / "other.txt").write_text("prestaged\n",
                                             encoding="utf-8")
        _git(workspace, "add", "other.txt")
        approval = _approve_notes_and_propose_commit(client, sid, changes)
        # Approval binds branch, HEAD and content hashes.
        params = approval["params"]
        assert params["branch"] == "main"
        assert params["head"] == _git(
            workspace, "rev-parse", "HEAD").strip()
        assert params["file_states"][0]["path"] == "notes.txt"
        assert len(params["file_states"][0]["sha256"]) == 64
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "approved", out["events"]
        committed = _git(workspace, "show", "--name-only",
                         "--format=", "HEAD").split()
        assert committed == ["notes.txt"]
        # Unrelated pre-staged change is untouched and still staged.
        assert _git(workspace, "diff", "--cached", "--name-only").split() \
            == ["other.txt"]
        assert "prestaged" in _git(workspace, "diff", "--cached")

    def test_staged_rejected_diff_not_in_index(
            self, client, workspace, scripted):
        sid, changes = _run_job(client, workspace)
        # The rejected version gets staged before the reject decision.
        _git(workspace, "add", "calc.py")
        assert "a + b" in _git(workspace, "diff", "--cached")
        _decide(client,
                f"/api/code/sessions/{sid}/diffs/"
                f"{changes['calc.py']['id']}/decide", approved=False)
        assert (workspace / "calc.py").read_bytes() == CALC_BEFORE
        # Index restored too: rejected bytes cannot enter a commit.
        assert _git(workspace, "diff", "--cached", "--", "calc.py") == ""
        assert "calc.py" not in _git(workspace, "status", "--porcelain")

    def test_post_approval_edit_refused(
            self, client, workspace, scripted):
        sid, changes = _run_job(client, workspace)
        approval = _approve_notes_and_propose_commit(client, sid, changes)
        head_before = _git(workspace, "rev-parse", "HEAD").strip()
        (workspace / "notes.txt").write_text("edited after approval\n",
                                             encoding="utf-8")
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "failed"
        assert _git(workspace, "rev-parse", "HEAD").strip() == head_before
        assert any("changed since" in str(e["payload"].get("text", ""))
                   or "changed since" in str(
                       e["payload"].get("error", ""))
                   for e in out["events"])

    def test_branch_switch_refused(self, client, workspace, scripted):
        sid, changes = _run_job(client, workspace)
        approval = _approve_notes_and_propose_commit(client, sid, changes)
        _git(workspace, "checkout", "-b", "elsewhere")
        head_before = _git(workspace, "rev-parse", "HEAD").strip()
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "failed"
        assert _git(workspace, "rev-parse", "HEAD").strip() == head_before
        assert "notes.txt" not in _git(
            workspace, "show", "--name-only", "--format=", "HEAD")

    def test_head_moved_refused(self, client, workspace, scripted):
        sid, changes = _run_job(client, workspace)
        approval = _approve_notes_and_propose_commit(client, sid, changes)
        (workspace / "other.txt").write_text("moved\n", encoding="utf-8")
        _git(workspace, "add", "other.txt")
        _git(workspace, "-c", "user.name=T", "-c", "user.email=t@t",
             "commit", "-qm", "move head")
        head_before = _git(workspace, "rev-parse", "HEAD").strip()
        out = _decide(
            client,
            f"/api/code/sessions/{sid}/approvals/{approval['id']}/decide",
            approved=True).json()
        decided = next(a for a in out["approvals"]
                       if a["id"] == approval["id"])
        assert decided["status"] == "failed"
        assert _git(workspace, "rev-parse", "HEAD").strip() == head_before
