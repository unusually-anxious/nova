"""Phase 4 integration: verification gate in the coding loop + job migration."""
import asyncio
import json
import sqlite3

import pytest

from nova.coding.jobs import JobStore, STATES, TRANSITIONS
from nova.coding.loop import CodingLoop
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy


def _repo(tmp_path, subtract="a - b"):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n"
        "def subtract(a, b):\n    return %s\n" % subtract)
    (repo / "test_calc.py").write_text(
        "from calc import add, subtract\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_subtract():\n    assert subtract(5, 3) == 2\n")
    return repo


def _loop(tmp_path, replies, **kw):
    from nova.core.inference_backend import (
        FakeInferenceBackend, InferenceRouter, ModelAssignment)
    store = JobStore(tmp_path / "jobs.db")
    backend = FakeInferenceBackend(
        replies=[json.dumps(r) for r in replies], default_reply=None)
    router = InferenceRouter()
    router.add_backend(backend)
    for role in ("planning", "coding", "debugging", "review",
                 "structured", "generation", "reasoning"):
        router.assign(ModelAssignment(role=role, provider="fake",
                                      model="fake-model"))
    client = StructuredModelClient(router, budget=JobBudget(
        max_calls=20, max_tokens=100000, max_cost_usd=1.0,
        max_wall_seconds=600))
    loop = CodingLoop(store, client,
                      policy=ApprovalPolicy(trusted_projects=("t",)),
                      state_root=tmp_path / "state", **kw)
    return loop, store


FIX_PLAN = {"plan": {"summary": "fix subtract", "test_target": "test_calc.py",
                     "steps": [{"id": "s1", "description": "fix",
                                "tool": "coding_replace_block",
                                "args": {"path": "calc.py",
                                         "old_text": "return a + b\n",
                                         "new_text": "return a - b\n"}}]}}


def test_verifying_state_in_graph():
    assert "verifying" in STATES
    assert "verifying" in TRANSITIONS["testing"]
    assert "reporting" in TRANSITIONS["verifying"]
    assert "debugging" in TRANSITIONS["verifying"]


def test_old_job_db_migrates_preserving_rows(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
        "INSERT INTO meta VALUES('schema_version','1');"
        "CREATE TABLE jobs(seq INTEGER PRIMARY KEY AUTOINCREMENT,"
        "id TEXT NOT NULL UNIQUE,project_id TEXT,workspace_root TEXT NOT NULL,"
        "task TEXT NOT NULL,state TEXT NOT NULL CHECK(state IN "
        "('queued','understanding','planning','implementing','testing',"
        "'debugging','awaiting_approval','escalated','reporting','done',"
        "'failed','cancelled')),autonomy_level INTEGER NOT NULL,"
        "trusted INTEGER NOT NULL DEFAULT 0,budget_json TEXT NOT NULL "
        "DEFAULT '{}',checkpoint_json TEXT NOT NULL DEFAULT '{}',"
        "result_json TEXT,error TEXT,cancel_requested INTEGER NOT NULL "
        "DEFAULT 0,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,"
        "started_at TEXT,finished_at TEXT);"
        "CREATE TABLE job_events(id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "job_id TEXT NOT NULL REFERENCES jobs(id),kind TEXT NOT NULL,"
        "detail_json TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL);"
        "INSERT INTO jobs(id,workspace_root,task,state,autonomy_level,"
        "created_at,updated_at) VALUES('old1','/tmp','legacy','testing',2,"
        "'2026-01-01','2026-01-01');"
        "INSERT INTO job_events(job_id,kind,created_at) "
        "VALUES('old1','created','2026-01-01');")
    conn.commit()
    conn.close()
    store = JobStore(path)
    assert store.get("old1").state == "testing"
    assert store.transition("old1", "verifying").state == "verifying"
    assert len(store.events("old1")) >= 2
    store.close()


@pytest.mark.asyncio
async def test_loop_done_requires_verification_pass(tmp_path):
    repo = _repo(tmp_path, subtract="a + b")
    # fix only the subtract occurrence: replace_block needs unique text;
    # use full function text instead
    plan = {"plan": {"summary": "fix", "test_target": "test_calc.py",
                     "steps": [{"id": "s1", "description": "fix",
                                "tool": "coding_replace_block",
                                "args": {
                                    "path": "calc.py",
                                    "old_text": "def subtract(a, b):\n"
                                                "    return a + b\n",
                                    "new_text": "def subtract(a, b):\n"
                                                "    return a - b\n"}}]}}
    loop, store = _loop(tmp_path, [plan])
    job = loop.submit("fix subtract", repo, project_id="t")
    done = await loop.run(job.id)
    assert done.state == "done", done.error
    verdict = (done.result or {}).get("verification_verdict") or {}
    assert verdict.get("verdict") == "pass", verdict
    kinds = [e["kind"] for e in store.events(job.id)]
    assert "verification_verdict" in kinds
    store.close()


@pytest.mark.asyncio
async def test_loop_challenge_defect_escalates_after_rounds(tmp_path):
    repo = _repo(tmp_path)  # already correct; tests pass

    class FakeReviewer:
        async def review(self, spec, diff):
            return {"defects": [{"id": "d1", "title": "seeded",
                                 "severity": "high", "reproduced": True,
                                 "artifact": {"test_filename": "test_x.py",
                                              "command": "pytest",
                                              "exit_code": 1,
                                              "output_excerpt": "assert"}}],
                    "unreproduced_claims": [], "tests_run": 1, "calls": 1,
                    "tokens": 10, "cost_usd": 0.0, "metrics": {},
                    "regression_proposals": []}

    plan = {"plan": {"summary": "read", "test_target": "test_calc.py",
                     "steps": [{"id": "s1", "description": "read",
                                "tool": "coding_read",
                                "args": {"path": "calc.py"}}]}}
    debug = {"diagnosis": "cannot fix", "give_up": True, "steps": []}
    loop, store = _loop(tmp_path, [plan, debug],
                        challenge_reviewer=FakeReviewer(),
                        max_verification_rounds=0)
    job = loop.submit("check calc", repo, project_id="t")
    done = await loop.run(job.id)
    assert done.state == "escalated", (done.state, done.error)
    assert "verification" in (done.error or "")
    store.close()
