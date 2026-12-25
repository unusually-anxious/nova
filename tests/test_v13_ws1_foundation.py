"""v1.3 WS1 foundation: F-B5 claiming/leases/CAS, F-B2 production
wiring (router/challenge/dev-memory/stop, claiming worker), F-B6
emergency-stop propagation (fail closed, before verify/challenge/
model spend)."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from nova.coding import job_cli
from nova.coding.jobs import (
    CheckpointConflict, JobStore, LeaseLost)
from nova.coding.loop import CodingLoop, LoopError, _emergency_stop_engaged
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy
from nova.coding.worker import (
    build_production_loop, fresh_client, paths_for_data_dir,
    paths_for_state_dir, scripted_router)
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceRouter, ModelAssignment)
from nova.db import Database

CALC_BUGGY = '''"""Calc."""


def add_numbers(a, b):
    return a + b


def subtract_numbers(a, b):
    return a + b
'''
TEST_CALC = '''from calc import subtract_numbers


def test_subtract():
    assert subtract_numbers(5, 3) == 2
'''
PLAN_FIX = json.dumps({"plan": {
    "summary": "fix subtract", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "fix return",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return a - b"}}]}})
PLAN_WRONG = json.dumps({"plan": {
    "summary": "wrong fix", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "still wrong",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return b + a"}}]}})
DEBUG_FIX = json.dumps({
    "diagnosis": "must subtract", "give_up": False,
    "steps": [{"id": "d1", "description": "fix",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return a - b"}}]})
GIVE_UP = json.dumps({"diagnosis": "cannot fix", "give_up": True,
                      "steps": []})
CHALLENGE_EMPTY = json.dumps({"tests": []})


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "calc.py").write_text(CALC_BUGGY, encoding="utf-8")
    (root / "test_calc.py").write_text(TEST_CALC, encoding="utf-8")
    return root


def make_loop(tmp_path, replies, *, store=None, **kwargs):
    store = store or JobStore(tmp_path / "jobs.db")
    backend = FakeInferenceBackend(replies=list(replies),
                                   default_reply=None)
    router = InferenceRouter()
    router.add_backend(backend)
    for role in ("planning", "coding", "debugging", "review",
                 "structured", "generation", "reasoning"):
        router.assign(ModelAssignment(role=role, provider="fake",
                                      model="fake-model"))
    client = StructuredModelClient(router, budget=JobBudget())
    loop = CodingLoop(
        store, client,
        policy=ApprovalPolicy(trusted_projects=("proj",)),
        state_root=tmp_path / "state", **kwargs)
    return loop, store, backend


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- F-B5

def test_claim_lease_heartbeat_release(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job("t", str(tmp_path))
    claimed = store.claim_next(owner="worker-a", lease_seconds=60)
    assert claimed.id == job.id and claimed.state == "understanding"
    assert claimed.lease_owner == "worker-a"
    assert claimed.lease_expires_at > time.time()
    assert claimed.heartbeat_at is not None
    # Live lease: nobody else claims it, by next or by id.
    assert store.claim_next(owner="worker-b") is None
    assert store.claim_job(job.id, owner="worker-b") is None
    # Heartbeat is owner-fenced.
    assert store.heartbeat(job.id, "worker-b") is False
    assert store.heartbeat(job.id, "worker-a", lease_seconds=60) is True
    # Release by non-owner fails; by owner frees for reclaim.
    assert store.release_lease(job.id, "worker-b") is False
    assert store.release_lease(job.id, "worker-a") is True
    reclaimed = store.claim_job(job.id, owner="worker-b")
    assert reclaimed.lease_owner == "worker-b"
    assert reclaimed.checkpoint["verify_first_recovery"] is True
    store.close()


def test_concurrent_claim_job_exactly_one_winner(tmp_path):
    path = tmp_path / "jobs.db"
    with JobStore(path) as setup:
        job = setup.create_job("t", str(tmp_path))
    barrier = threading.Barrier(8)
    results, errors = [], []

    def claim(i):
        try:
            with JobStore(path) as own:
                barrier.wait(timeout=10)
                results.append(own.claim_job(job.id, owner=f"w{i}"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=claim, args=(i,))
               for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    winners = [r for r in results if r is not None]
    assert len(winners) == 1 and winners[0].id == job.id


def test_concurrent_run_exactly_one_executes(tmp_path, repo):
    loop1, store, backend1 = make_loop(tmp_path, [PLAN_FIX])
    job = loop1.submit("Fix subtract_numbers", repo, project_id="proj")
    loop2, _s2, backend2 = make_loop(tmp_path, [PLAN_FIX], store=store)

    async def both():
        return await asyncio.gather(loop1.run(job.id), loop2.run(job.id))

    results = run(both())
    assert any(r.state == "done" for r in results)
    assert store.get(job.id).state == "done"
    # Exactly one model call across both runners: one executed.
    assert len(backend1.calls) + len(backend2.calls) == 1
    assert "return a - b" in (repo / "calc.py").read_text()
    store.close()


def test_concurrent_run_next_exactly_one_executes(tmp_path, repo):
    loop1, store, backend1 = make_loop(tmp_path, [PLAN_FIX])
    job = loop1.submit("Fix subtract_numbers", repo, project_id="proj")
    loop2, _s2, backend2 = make_loop(tmp_path, [PLAN_FIX], store=store)

    async def both():
        return await asyncio.gather(loop1.run_next(), loop2.run_next())

    results = run(both())
    executed = [r for r in results if r is not None]
    assert len(executed) == 1 and executed[0].id == job.id
    assert executed[0].state == "done"
    assert len(backend1.calls) + len(backend2.calls) == 1
    store.close()


def test_stale_lease_reclaim_fences_old_owner(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job("t", str(tmp_path))
    claimed = store.claim_next(owner="worker-a", lease_seconds=0.05)
    version_a = claimed.checkpoint_version
    time.sleep(0.08)
    assert [j.id for j in store.stale_leases()] == [job.id]
    reclaimed = store.claim_next(owner="worker-b", lease_seconds=60)
    assert reclaimed.id == job.id
    assert reclaimed.lease_owner == "worker-b"
    assert reclaimed.checkpoint["verify_first_recovery"] is True
    assert reclaimed.checkpoint["reclaimed_from"] == "worker-a"
    assert reclaimed.checkpoint_version > version_a
    # Old owner is fenced out of heartbeat/checkpoint/transition.
    assert store.heartbeat(job.id, "worker-a") is False
    with pytest.raises(LeaseLost):
        store.update_checkpoint(job.id, {"x": 1}, lease_owner="worker-a")
    with pytest.raises(LeaseLost):
        store.transition(job.id, "planning", lease_owner="worker-a")
    with pytest.raises(CheckpointConflict):
        store.update_checkpoint(
            job.id, {"x": 1}, expected_version=version_a,
            lease_owner="worker-b")
    # Successor writes with current CAS version.
    updated = store.update_checkpoint(
        job.id, {"x": 1}, expected_version=reclaimed.checkpoint_version,
        lease_owner="worker-b")
    assert updated.checkpoint_version == reclaimed.checkpoint_version + 1
    store.close()


def test_checkpoint_cas_version_increments(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job("t", str(tmp_path))
    assert job.checkpoint_version == 0
    job = store.update_checkpoint(job.id, {"a": 1}, expected_version=0)
    assert job.checkpoint_version == 1
    with pytest.raises(CheckpointConflict):
        store.update_checkpoint(job.id, {"a": 2}, expected_version=0)
    store.close()


def test_old_db_migrates_lease_columns(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE jobs(seq INTEGER PRIMARY KEY AUTOINCREMENT,"
        " id TEXT NOT NULL UNIQUE, project_id TEXT,"
        " workspace_root TEXT NOT NULL, task TEXT NOT NULL,"
        " state TEXT NOT NULL CHECK(state IN ('queued','understanding',"
        "'planning','implementing','testing','verifying','debugging',"
        "'awaiting_approval','escalated','reporting','done','failed',"
        "'cancelled')), autonomy_level INTEGER NOT NULL,"
        " trusted INTEGER NOT NULL DEFAULT 0,"
        " budget_json TEXT NOT NULL DEFAULT '{}',"
        " checkpoint_json TEXT NOT NULL DEFAULT '{}', result_json TEXT,"
        " error TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,"
        " created_at TEXT NOT NULL, updated_at TEXT NOT NULL,"
        " started_at TEXT, finished_at TEXT)")
    conn.execute(
        "INSERT INTO jobs(id, workspace_root, task, state,"
        " autonomy_level, created_at, updated_at) VALUES"
        " ('old1', ?, 'legacy', 'implementing', 2, 't', 't')",
        (str(tmp_path),))
    conn.commit()
    conn.close()
    store = JobStore(path)
    job = store.get("old1")
    assert job.state == "implementing" and job.lease_owner is None
    assert job.checkpoint_version == 0
    claimed = store.claim_next(owner="w")
    assert claimed.id == "old1"
    assert claimed.checkpoint["verify_first_recovery"] is True
    store.close()


def _interrupted_job(tmp_path, repo, *, fixed: bool):
    """Job claimed by a dead worker mid-implementing, lease stale."""
    loop, store, backend = make_loop(tmp_path, [DEBUG_FIX])
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    claimed = store.claim_job(job.id, owner="dead", lease_seconds=0.05)
    checkpoint = dict(claimed.checkpoint)
    checkpoint.update({
        "stage": "implementing", "plan": json.loads(PLAN_FIX)["plan"],
        "step_index": 1, "edits_made": 1})
    store.update_checkpoint(job.id, checkpoint, merge=False,
                            lease_owner="dead")
    store.transition(job.id, "planning", lease_owner="dead")
    store.transition(job.id, "implementing", lease_owner="dead")
    if fixed:
        (repo / "calc.py").write_text(
            CALC_BUGGY.replace("return a + b\n", "return a - b\n", 1)
            .replace("def subtract_numbers(a, b):\n    return a + b",
                     "def subtract_numbers(a, b):\n    return a - b"),
            encoding="utf-8")
    time.sleep(0.08)
    return loop, store, backend, job


def test_verify_first_reclaim_resumes_after_tests_pass(tmp_path, repo):
    loop, store, backend, job = _interrupted_job(
        tmp_path, repo, fixed=True)
    done = run(loop.run(job.id))
    assert done.state == "done", done.error
    assert backend.calls == []  # verified, resumed, no model spend
    kinds = [e["kind"] for e in store.events(job.id)]
    assert "lease_reclaimed" in kinds
    assert "verify_first_recovery" in kinds
    store.close()


def test_verify_first_reclaim_tests_before_model_spend(tmp_path, repo):
    loop, store, backend, job = _interrupted_job(
        tmp_path, repo, fixed=False)
    done = run(loop.run(job.id))
    # Tests re-ran first (failed), only then debugging model spend.
    assert done.state == "done", done.error
    assert [c["role"] for c in backend.calls] == ["debugging"]
    store.close()


# ---------------------------------------------------------------- F-B6

def test_stop_db_fail_closed(tmp_path):
    missing = tmp_path / "missing.db"
    assert _emergency_stop_engaged(missing) is False
    assert _emergency_stop_engaged(missing, required=True) is True
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a database at all" * 10)
    assert _emergency_stop_engaged(corrupt) is True
    assert _emergency_stop_engaged(corrupt, required=True) is True
    no_settings = tmp_path / "empty.db"
    sqlite3.connect(str(no_settings)).close()
    assert _emergency_stop_engaged(no_settings) is True
    weird = tmp_path / "weird.db"
    db = Database(str(weird))
    db.set_setting("emergency_stop", "banana")
    db.close()
    assert _emergency_stop_engaged(weird, required=True) is True
    clear = tmp_path / "clear.db"
    db = Database(str(clear))
    db.set_setting("emergency_stop", "0")
    db.close()
    assert _emergency_stop_engaged(clear, required=True) is False


@pytest.mark.parametrize("core_state", ["missing", "corrupt", "engaged"])
def test_unreadable_or_engaged_stop_halts_job_no_spend(
        tmp_path, repo, core_state):
    core_db = tmp_path / "core.db"
    if core_state == "corrupt":
        core_db.write_bytes(b"garbage" * 20)
    elif core_state == "engaged":
        db = Database(str(core_db))
        db.set_setting("emergency_stop", "1")
        db.close()
    loop, store, backend = make_loop(
        tmp_path, [PLAN_FIX], core_db_path=core_db)
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    done = run(loop.run(job.id))
    assert done.state == "escalated"
    assert "emergency stop" in (done.error or "")
    assert backend.calls == []
    assert "return a + b" in (repo / "calc.py").read_text()
    store.close()


def test_stop_checked_before_verify_and_challenge(tmp_path, repo):
    core_db = tmp_path / "core.db"
    db = Database(str(core_db))
    db.set_setting("emergency_stop", "1")
    db.close()
    calls = []

    class FakeChallenge:
        async def review(self, task, diff):
            calls.append(task)
            return {"defects": []}

    loop, store, backend = make_loop(
        tmp_path, [PLAN_FIX], core_db_path=core_db,
        challenge_reviewer=FakeChallenge())
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    from nova.coding.tools import CodingTools
    coding = CodingTools(repo, state_root=tmp_path / "coding")
    with pytest.raises(LoopError, match="emergency stop"):
        run(loop._verify(job, dict(job.checkpoint), coding))
    assert calls == [] and backend.calls == []
    store.close()


def test_stop_engaged_mid_run_blocks_challenge_spend(tmp_path, repo):
    core_db = tmp_path / "core.db"
    db = Database(str(core_db))
    db.set_setting("emergency_stop", "0")
    db.close()
    challenge_calls = []

    class FakeChallenge:
        async def review(self, task, diff):
            challenge_calls.append(task)
            return {"defects": [], "unreproduced_claims": [],
                    "tests_run": 0, "calls": 1, "tokens": 0,
                    "cost_usd": 0.0, "metrics": {},
                    "regression_proposals": []}

    loop, store, backend = make_loop(
        tmp_path, [PLAN_FIX], core_db_path=core_db,
        challenge_reviewer=FakeChallenge())
    orig_call = loop.model.call_json

    async def call_then_stop(*args, **kwargs):
        result = await orig_call(*args, **kwargs)
        stop = Database(str(core_db))
        stop.set_setting("emergency_stop", "1")
        stop.close()
        return result

    loop.model.call_json = call_then_stop
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    done = run(loop.run(job.id))
    assert done.state == "escalated"
    assert "emergency stop" in (done.error or "")
    assert challenge_calls == []  # no challenge model spend after stop
    store.close()


# ---------------------------------------------------------------- F-B2

def _cli_env(tmp_path, repo):
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "coding-loop.json").write_text(json.dumps(
        {"approval_policy": {"trusted_projects": ["proj"]}}))
    state_dir = tmp_path / "data" / "coding-jobs"
    base = ["--state-dir", str(state_dir),
            "--config-dir", str(config_dir)]
    return base, state_dir


def test_cli_job_routing_outcome_challenge_done(tmp_path, repo, capsys):
    base, state_dir = _cli_env(tmp_path, repo)
    assert job_cli.main(base + [
        "submit", "--workspace", str(repo), "--project", "proj",
        "Fix subtract_numbers"]) == 0
    job = json.loads(capsys.readouterr().out)
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([PLAN_FIX, CHALLENGE_EMPTY]))
    assert job_cli.main(base + [
        "run", job["id"], "--scripted", str(replies)]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["state"] == "done", done["error"]
    assert "return a - b" in (repo / "calc.py").read_text()
    decisions = done["checkpoint"]["routing_decisions"]
    assert decisions and decisions[0]["mode"] == "shadow"
    assert decisions[0]["active"] is False  # shadow retained
    assert decisions[0]["executed"]["model"] == "fake-model"
    assert done["checkpoint"]["verification_verdict"]["verdict"] == "pass"
    assert "challenge_report" in done["checkpoint"]["verification_verdict"]
    paths = paths_for_state_dir(state_dir)
    from nova.coding.routing import PerformanceLedger
    ledger = PerformanceLedger(paths.ledger_db)
    try:
        assert ledger.decisions()
        outcomes = ledger.outcomes()
        assert len(outcomes) == 1
        assert outcomes[0]["success"] in (1, True)
        assert outcomes[0]["grader"] == "verifier"
        assert outcomes[0]["model"] == "fake-model"
    finally:
        ledger.close()
    assert paths.dev_memory_db.exists()
    assert paths.core_db.exists()


def test_cli_failure_postmortem_and_graded_outcome(tmp_path, repo, capsys):
    base, state_dir = _cli_env(tmp_path, repo)
    assert job_cli.main(base + [
        "submit", "--workspace", str(repo), "--project", "proj",
        "Fix subtract_numbers"]) == 0
    job = json.loads(capsys.readouterr().out)
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([PLAN_WRONG, GIVE_UP]))
    assert job_cli.main(base + [
        "run", job["id"], "--scripted", str(replies)]) == 1
    done = json.loads(capsys.readouterr().out)
    assert done["state"] == "escalated"
    assert done["checkpoint"].get("postmortem_id")
    assert len(done["checkpoint"]["routing_decisions"]) >= 2
    paths = paths_for_state_dir(state_dir)
    from nova.coding.dev_memory import DeveloperMemoryStore
    from nova.coding.routing import PerformanceLedger
    memory = DeveloperMemoryStore(paths.dev_memory_db)
    try:
        entries = memory.list_entries("proj")
        assert entries and entries[0].id == \
            done["checkpoint"]["postmortem_id"]
        assert entries[0].state == "quarantined"
    finally:
        memory.close()
    ledger = PerformanceLedger(paths.ledger_db)
    try:
        outcomes = ledger.outcomes()
        assert outcomes and outcomes[0]["success"] in (0, False)
        assert outcomes[0]["grader"] in ("tests", "verifier")
    finally:
        ledger.close()


def test_dashboard_stop_halts_cli_job(tmp_path, repo, capsys):
    base, state_dir = _cli_env(tmp_path, repo)
    assert job_cli.main(base + [
        "submit", "--workspace", str(repo), "--project", "proj",
        "Fix subtract_numbers"]) == 0
    job = json.loads(capsys.readouterr().out)
    # Dashboard emergency stop writes the shared core DB.
    paths = paths_for_state_dir(state_dir)
    db = Database(str(paths.core_db))
    db.set_setting("emergency_stop", "1")
    db.close()
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([PLAN_FIX, CHALLENGE_EMPTY]))
    assert job_cli.main(base + [
        "run-next", "--scripted", str(replies)]) == 1
    done = json.loads(capsys.readouterr().out)
    assert done["state"] == "escalated"
    assert "emergency stop" in (done["error"] or "")
    assert "return a + b" in (repo / "calc.py").read_text()
    from nova.coding.routing import PerformanceLedger
    ledger = PerformanceLedger(paths.ledger_db)
    try:
        assert ledger.decisions() == []  # stopped before model spend
    finally:
        ledger.close()


def test_production_factory_injects_all_dependencies(tmp_path, repo):
    paths = paths_for_data_dir(tmp_path / "data")
    router = scripted_router([PLAN_FIX, CHALLENGE_EMPTY])
    with build_production_loop(
            paths, fresh_client(router), scripted=True,
            config_dir=tmp_path / "no-config") as prod:
        loop = prod.loop
        assert loop.adaptive_router is not None
        assert loop.adaptive_router.config.mode == "shadow"
        assert loop.dev_memory is not None
        assert loop.challenge_reviewer_factory is not None
        assert loop.core_db_path == paths.core_db
        assert loop.performance_ledger is not None
        job = loop.submit("Fix subtract_numbers", repo,
                          project_id="proj")
        # Untrusted by default policy: approve-path aside, the
        # claiming worker must still claim exactly this job.
        claimed = loop.store.claim_next(owner="probe")
        assert claimed.id == job.id
        loop.store.release_lease(job.id, "probe")


def test_dashboard_queue_claiming_worker_executes(tmp_path, repo):
    """Job queued in the dashboard store layout is executed by the
    claiming worker with full production wiring."""
    from nova.dev_dashboard import DevPaths
    dev_paths = DevPaths(tmp_path / "data")
    store = dev_paths.jobs(create=True)
    job = store.create_job(
        "Fix subtract_numbers", str(repo), project_id="proj",
        autonomy_level=3, trusted=True,
        budget={"max_calls": 20, "max_cost_usd": 1.0,
                "max_tokens": 60000, "max_wall_seconds": 1800},
        checkpoint={"stage": "understanding", "iteration": 0,
                    "step_index": 0, "privacy_class": "standard",
                    "risk": "normal", "failure_signatures": [],
                    "edit_signatures": [], "edits_made": 0,
                    "deadline_epoch": time.time() + 1800})
    store.close()
    paths = paths_for_data_dir(tmp_path / "data")
    assert paths.jobs_db == dev_paths.jobs_db
    assert paths.dev_memory_db == dev_paths.dev_memory_db
    assert paths.ledger_db == dev_paths.ledger_db
    router = scripted_router([PLAN_FIX, CHALLENGE_EMPTY])
    with build_production_loop(
            paths, fresh_client(router), scripted=True,
            config_dir=tmp_path / "no-config") as prod:
        done = run(prod.run_next())
        assert done is not None and done.id == job.id
        assert done.state == "done", done.error
        assert run(prod.run_next()) is None  # queue drained
    assert "return a - b" in (repo / "calc.py").read_text()


# ------------------------------------------------------- dashboard route

DASHBOARD_TOKEN = "ws1-test-token-0123456789"


@pytest.fixture()
def dash_client(tmp_ws, monkeypatch):
    from fastapi.testclient import TestClient

    import nova.dashboard as dashboard_module
    from nova.credentials import SecretStore
    from nova.dashboard import AgentState, create_app
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "cd" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as client:
        yield client


def test_dashboard_worker_route_stepup_stop_and_execution(
        dash_client, tmp_ws, repo, monkeypatch):
    import nova.dev_dashboard as dev_dashboard

    (tmp_ws / "config" / "coding-loop.json").write_text(json.dumps(
        {"approval_policy": {"trusted_projects": ["proj"]}}))
    # Substitute scripted production loop (same factory/paths); the
    # route's auth/step-up/stop checks remain the real ones.
    def scripted_worker(core):
        paths = paths_for_data_dir(
            tmp_ws / "data", core_db=tmp_ws / "data" / "nova.db")
        router = scripted_router([PLAN_FIX, CHALLENGE_EMPTY])
        return build_production_loop(
            paths, fresh_client(router), scripted=True,
            config_dir=tmp_ws / "config")

    monkeypatch.setattr(dev_dashboard, "build_worker_loop",
                        scripted_worker)
    client = dash_client
    assert client.post("/api/login",
                       json={"token": DASHBOARD_TOKEN}).status_code == 200
    resp = client.post("/api/dev/jobs", json={
        "task": "Fix subtract_numbers", "workspace_root": str(repo),
        "project_id": "proj", "trusted": True})
    assert resp.status_code == 201, resp.text
    job = resp.json()
    assert job["state"] == "queued"

    def stepup():
        r = client.post("/api/security/stepup", json={
            "token": DASHBOARD_TOKEN, "method": "POST",
            "resource": "/api/dev/worker/run-next", "params": {},
            "ceiling": 1.0})
        assert r.status_code == 200, r.text
        return {"X-Nova-Stepup": r.json()["nonce"]}

    # No step-up: refused, job stays queued.
    assert client.post("/api/dev/worker/run-next").status_code == 403
    # Emergency stop engaged: refused even with step-up.
    db = Database(str(tmp_ws / "data" / "nova.db"))
    db.set_setting("emergency_stop", "1")
    db.close()
    assert client.post("/api/dev/worker/run-next",
                       headers=stepup()).status_code == 403
    db = Database(str(tmp_ws / "data" / "nova.db"))
    db.set_setting("emergency_stop", "0")
    db.close()
    # Step-up worker claims and executes the queued job.
    resp = client.post("/api/dev/worker/run-next", headers=stepup())
    assert resp.status_code == 200, resp.text
    executed = resp.json()["job"]
    assert executed["id"] == job["id"]
    assert executed["state"] == "done", executed
    assert "return a - b" in (repo / "calc.py").read_text()
    # Queue drained.
    resp = client.post("/api/dev/worker/run-next", headers=stepup())
    assert resp.status_code == 200 and resp.json()["job"] is None
