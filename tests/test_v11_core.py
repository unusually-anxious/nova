"""NOVA v1.1 requirement tests: cancellation, schema validation,
contradiction review, interruption-safe migrations, separate budgets,
plus Stage-1 critical regressions."""
from __future__ import annotations

import asyncio
import json
import sqlite3

import httpx
import pytest

import nova.db as db_module
from nova.config import AgentConfig
from nova.credentials import SecretStore
from nova.core.memory import EvidenceError, MemoryError as NovaMemoryError, MemoryStore
from nova.core.model_manager import BudgetExceeded, ModelError, ModelManager
from nova.core.schema_validation import SchemaError, validate_args
from nova.core.tools import (
    ApprovalRequired, EmergencyStopped, InvalidArguments, ToolRegistry,
    ToolSpec,
)
from nova.db import Database, MigrationError


def _registry(tmp_ws, level=3):
    cfg = AgentConfig(autonomy_level=level, notes_dir=str(tmp_ws / "notes"))
    db = Database()
    reg = ToolRegistry(cfg, db)
    reg.register_builtins()
    return reg, db, cfg


# -- 1. Cooperative cancellation ------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_before_effect_is_clean_cancelled(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    started = asyncio.Event()

    async def slow(cancellation_token=None):
        started.set()
        for _ in range(100):
            cancellation_token.mark_no_effect()
            cancellation_token.raise_if_cancelled()
            await asyncio.sleep(0.01)
        return {"done": True}

    reg.register(ToolSpec("slow_tool", "t", slow, risk_class="low"))
    reg.set_permission("slow_tool", True)
    task = asyncio.create_task(reg.execute("agent", "slow_tool", {}))
    await started.wait()
    summary = reg.emergency_stop()
    result = await task
    assert summary["interrupted_running"]
    op = db.query_one("SELECT * FROM operations WHERE tool_name='slow_tool'")
    assert result["state"] == "cancelled"
    assert result["effect_may_have_occurred"] is False
    assert op["state"] == "cancelled" and op["effect_state"] == "none"
    assert op["cancel_requested"] == 1
    db.close()


@pytest.mark.asyncio
async def test_cancel_after_effect_started_needs_review(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    started = asyncio.Event()
    effects = []

    async def effectful(cancellation_token=None):
        cancellation_token.mark_effect_started()
        effects.append("sent")
        started.set()
        for _ in range(100):
            cancellation_token.mark_no_effect()
            cancellation_token.raise_if_cancelled()
            await asyncio.sleep(0.01)
        return {"done": True}

    reg.register(ToolSpec("effect_tool", "t", effectful, risk_class="low"))
    reg.set_permission("effect_tool", True)
    task = asyncio.create_task(reg.execute("agent", "effect_tool", {}))
    await started.wait()
    reg.emergency_stop()
    result = await task
    assert effects == ["sent"]
    assert result["state"] == "interrupted"
    assert result["effect_may_have_occurred"] is True
    op = db.query_one("SELECT * FROM operations WHERE tool_name='effect_tool'")
    assert op["state"] == "interrupted"
    assert op["effect_state"] == "may_have_occurred"
    # Verify-first recovery: no verify callable -> needs_review, not cancelled.
    reg.clear_emergency_stop()
    recovered = await reg.recover()
    assert recovered[0]["resolution"] == "needs_review"
    db.close()


@pytest.mark.asyncio
async def test_emergency_stop_cancels_awaiting_approval(tmp_ws):
    reg, db, _ = _registry(tmp_ws, level=1)
    with pytest.raises(ApprovalRequired) as err:
        await reg.execute("agent", "note_write",
                          {"title": "x", "content": "y"}, intent_id="i1")
    summary = reg.emergency_stop()
    assert err.value.op_id in summary["cancelled_awaiting_approval"]
    op = db.query_one("SELECT * FROM operations WHERE id=?", (err.value.op_id,))
    assert op["state"] == "cancelled" and op["effect_state"] == "none"
    with pytest.raises(Exception):
        await reg.approve_operation(err.value.op_id)
    db.close()


@pytest.mark.asyncio
async def test_approve_under_emergency_stop_blocked(tmp_ws):
    reg, db, _ = _registry(tmp_ws, level=1)
    reg.register(ToolSpec("sens", "t", lambda: {"ok": 1},
                          risk_class="sensitive"))
    reg.set_permission("sens", True)
    with pytest.raises(ApprovalRequired) as err:
        await reg.execute("user", "sens", {}, intent_id="s1")
    # Simulate stop flag without cancelling queue (direct setting).
    db.set_setting("emergency_stop", "1")
    with pytest.raises(EmergencyStopped):
        await reg.approve_operation(err.value.op_id)
    db.close()


@pytest.mark.asyncio
async def test_concurrent_approvals_execute_once(tmp_ws):
    reg, db, _ = _registry(tmp_ws)
    calls = {"n": 0}

    async def handler():
        calls["n"] += 1
        await asyncio.sleep(0.02)
        return {"n": calls["n"]}

    reg.register(ToolSpec("sens2", "t", handler, risk_class="sensitive"))
    reg.set_permission("sens2", True)
    with pytest.raises(ApprovalRequired) as err:
        await reg.execute("user", "sens2", {}, intent_id="s2")
    results = await asyncio.gather(
        reg.approve_operation(err.value.op_id),
        reg.approve_operation(err.value.op_id),
        return_exceptions=True)
    assert calls["n"] == 1
    assert sum(1 for r in results if isinstance(r, dict)) == 1
    db.close()


@pytest.mark.asyncio
async def test_handler_exception_needs_review_not_running(tmp_ws):
    reg, db, _ = _registry(tmp_ws)

    def boom():
        raise RuntimeError("kaboom")

    reg.register(ToolSpec("boom", "t", boom, risk_class="low"))
    reg.set_permission("boom", True)
    with pytest.raises(Exception):
        await reg.execute("agent", "boom", {}, intent_id="b1")
    op = db.query_one("SELECT * FROM operations WHERE tool_name='boom'")
    assert op["state"] == "needs_review"
    db.close()


def test_disabled_builtin_stays_disabled(tmp_ws):
    reg, db, cfg = _registry(tmp_ws)
    reg.set_permission("note_write", False)
    reg2 = ToolRegistry(cfg, db)
    reg2.register_builtins()
    assert reg2.is_allowed("note_write") is False
    db.close()


# -- 2. Schema-based validation ---------------------------------------------------

def test_schema_validator_matrix():
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 1, "maxLength": 5},
            "count": {"type": "integer", "minimum": 0, "maximum": 10},
            "mode": {"enum": ["a", "b"]},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
            "nested": {"type": "object",
                       "properties": {"x": {"type": "number"}},
                       "required": ["x"], "additionalProperties": False},
        },
        "required": ["title"],
        "additionalProperties": False,
    }
    validate_args({"title": "ok", "count": 3, "mode": "a"}, schema)
    for bad in (
        {}, {"title": ""}, {"title": "toolong!"}, {"title": "ok", "count": -1},
        {"title": "ok", "count": 11}, {"title": "ok", "count": True},
        {"title": "ok", "mode": "c"}, {"title": "ok", "extra": 1},
        {"title": "ok", "tags": ["a", "b", "c"]},
        {"title": "ok", "tags": [1]},
        {"title": "ok", "nested": {}},
        {"title": "ok", "nested": {"x": 1, "y": 2}},
        {"title": 42},
    ):
        with pytest.raises(SchemaError):
            validate_args(bad, schema)


@pytest.mark.asyncio
async def test_invalid_args_rejected_before_approval(tmp_ws):
    reg, db, _ = _registry(tmp_ws, level=1)
    with pytest.raises(InvalidArguments):
        await reg.execute("agent", "note_write",
                          {"title": "x", "content": "y", "evil": True})
    with pytest.raises(InvalidArguments):
        await reg.execute("agent", "note_write", {"title": "x"})
    assert db.query("SELECT * FROM operations") == []
    db.close()


# -- 3. Contradiction review, no cosine auto-supersede -----------------------------

def _seeded_store():
    db = Database()
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
    db.execute("INSERT INTO messages(id, conversation_id, role, content, created_at)"
               " VALUES(1,'c1','user','I live in Berlin','2026-01-01')")
    return MemoryStore(db), db


def test_fabricated_evidence_rejected():
    store, db = _seeded_store()
    with pytest.raises(EvidenceError):
        store.add("fact", "agent_observation", "User lives on Mars", 0.9,
                  evidence="msg:999")
    with pytest.raises(EvidenceError):
        store.add("fact", "agent_observation", "User lives on Mars", 0.9)
    db.close()


def test_similarity_flags_not_supersedes():
    store, db = _seeded_store()
    old = store.add("fact", "user_fact", "User lives in Berlin Germany", 0.9)
    new = store.add("fact", "agent_observation", "User lives in Berlin Austria",
                    0.8, evidence="msg:1")
    flagged = store.detect_contradictions(new)
    assert flagged, "similar memory should be flagged for review"
    assert store.get(old)["status"] == "active"  # NOT auto-superseded
    pending = store.list_contradictions()
    assert pending and pending[0]["existing_memory_id"] == old
    # Candidate is quarantined (not live) while awaiting review.
    assert store.is_quarantined(store.get(new))
    # Actor-less / agent resolution is refused (B1).
    with pytest.raises(NovaMemoryError):
        store.resolve_contradiction(pending[0]["id"], accept=False)
    with pytest.raises(NovaMemoryError):
        store.resolve_contradiction(pending[0]["id"], accept=False,
                                    actor="agent")
    # Reject: existing stays live, candidate is deleted (never live).
    store.resolve_contradiction(pending[0]["id"], accept=False, actor="user")
    assert store.get(old)["status"] == "active"
    assert store.get(new)["status"] == "deleted"
    assert store.list_contradictions() == []
    db.close()


def test_contradiction_accept_supersedes_with_user_confirmation():
    store, db = _seeded_store()
    old = store.add("fact", "user_fact", "User lives in Berlin Germany", 0.9)
    new = store.add("fact", "agent_observation", "User lives in Berlin Austria",
                    0.8, evidence="msg:1")
    store.detect_contradictions(new)
    pending = store.list_contradictions()
    assert store.is_quarantined(store.get(new))
    with pytest.raises(NovaMemoryError):
        store.resolve_contradiction(pending[0]["id"], accept=True)
    assert store.get(old)["status"] == "active"  # refusal changed nothing
    store.resolve_contradiction(pending[0]["id"], accept=True, actor="user")
    assert store.get(old)["status"] == "superseded"
    assert store.get(old)["superseded_by"] == new
    assert store.get(new)["status"] == "active"
    db.close()


def test_agent_origin_supersede_flagged_not_applied():
    store, db = _seeded_store()
    old = store.add("fact", "user_fact", "User likes tea", 0.9)
    with pytest.raises(Exception):
        store.supersede(old, "fact", "agent_interpretation",
                        "User likes coffee", 0.8, evidence="msg:1")
    assert store.get(old)["status"] == "active"
    assert store.list_contradictions()
    db.close()


def test_correct_restamps_origin():
    store, db = _seeded_store()
    mid = store.add("fact", "agent_observation", "User likes tea", 0.8,
                    evidence="msg:1")
    # Correction launders origin to confirmed_fact: user actor required.
    with pytest.raises(NovaMemoryError):
        store.correct(mid, "User likes coffee")
    with pytest.raises(NovaMemoryError):
        store.correct(mid, "User likes coffee", actor="agent")
    assert store.get(mid)["origin"] == "agent_observation"
    store.correct(mid, "User likes coffee", actor="user")
    row = store.get(mid)
    assert row["origin"] == "confirmed_fact"
    assert row["evidence"] == "user:correction"
    db.close()


# -- 4. Interruption-safe migrations ------------------------------------------------

_V1_DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE memories(id INTEGER PRIMARY KEY, kind TEXT NOT NULL, origin TEXT NOT NULL,
  content TEXT NOT NULL, importance REAL NOT NULL, confidence REAL NOT NULL DEFAULT 1.0,
  evidence TEXT, conversation_id TEXT, status TEXT NOT NULL DEFAULT 'active',
  superseded_by INTEGER, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE tasks(id TEXT PRIMARY KEY, goal_id TEXT, description TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
  score REAL, result TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE operations(id TEXT PRIMARY KEY, intent_id TEXT NOT NULL,
  tool_name TEXT NOT NULL, args_json TEXT NOT NULL, idempotency_key TEXT NOT NULL UNIQUE,
  state TEXT NOT NULL DEFAULT 'running', outcome TEXT, risk_class TEXT NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE usage_log(id INTEGER PRIMARY KEY, model TEXT NOT NULL,
  prompt_tokens INTEGER, completion_tokens INTEGER, ok INTEGER NOT NULL,
  created_at TEXT NOT NULL);
CREATE TABLE sessions(token_hash TEXT PRIMARY KEY, created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
"""


def _make_v1_db(path):
    conn = sqlite3.connect(str(path))
    conn.executescript(_V1_DDL)
    conn.execute("INSERT INTO meta VALUES('schema_version','1')")
    conn.execute(
        "INSERT INTO memories(kind,origin,content,importance,created_at,updated_at)"
        " VALUES('fact','user_fact','User lives in Berlin',0.9,'2026-01-01','2026-01-01')")
    conn.execute(
        "INSERT INTO tasks(id,description,status,created_at,updated_at)"
        " VALUES('t1','legacy task','pending','2026-01-01','2026-01-01')")
    conn.execute(
        "INSERT INTO operations(id,intent_id,tool_name,args_json,idempotency_key,"
        "state,risk_class,created_at,updated_at)"
        " VALUES('op1','i1','note_write','{}','k1','done','low','2026-01-01','2026-01-01')")
    conn.execute(
        "INSERT INTO usage_log(model,prompt_tokens,completion_tokens,ok,created_at)"
        " VALUES('m',10,5,1,'2026-01-01T00:00:00')")
    conn.commit()
    conn.close()


def test_migration_v1_to_v2_preserves_data(tmp_path):
    path = tmp_path / "nova.db"
    _make_v1_db(path)
    db = Database(path)
    assert db.schema_version() == 4
    assert db.integrity_check() == "ok"
    mem = db.query_one("SELECT * FROM memories")
    assert mem["content"] == "User lives in Berlin" and mem["content_hash"]
    task = db.query_one("SELECT * FROM tasks WHERE id='t1'")
    assert task["description"] == "legacy task" and task["tool_name"] is None
    op = db.query_one("SELECT * FROM operations WHERE id='op1'")
    assert op["state"] == "done"
    usage = db.query_one("SELECT * FROM usage_log")
    assert usage["total_tokens"] == 15
    assert (tmp_path / "nova.db.pre-v2.bak").exists()
    db.close()


def test_migration_interruption_rolls_back_and_recovers(tmp_path, monkeypatch):
    path = tmp_path / "nova.db"
    _make_v1_db(path)
    real_step = db_module._MIGRATIONS[2]

    def exploding_step(conn):
        conn.execute("ALTER TABLE tasks ADD COLUMN tool_name TEXT")
        raise RuntimeError("simulated power loss mid-migration")

    monkeypatch.setitem(db_module._MIGRATIONS, 2, exploding_step)
    with pytest.raises(MigrationError):
        Database(path)
    # Rolled back: still v1, data intact, no partial column.
    conn = sqlite3.connect(str(path))
    assert conn.execute(
        "SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "1"
    cols = {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
    assert "tool_name" not in cols
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    conn.close()
    # Recovery: retry with the real step succeeds.
    monkeypatch.setitem(db_module._MIGRATIONS, 2, real_step)
    db = Database(path)
    assert db.schema_version() == 4
    assert db.query_one("SELECT content FROM memories")["content"] == \
        "User lives in Berlin"
    db.close()


def test_migration_marker_recovery(tmp_path):
    path = tmp_path / "nova.db"
    _make_v1_db(path)
    conn = sqlite3.connect(str(path))
    conn.execute("INSERT INTO meta VALUES('migration_in_progress','2')")
    conn.commit()
    conn.close()
    db = Database(path)  # detects marker, verifies integrity, resumes
    assert db.schema_version() == 4
    assert db.query_one(
        "SELECT value FROM meta WHERE key='migration_in_progress'") is None
    db.close()


# -- 5. Separate model budgets -------------------------------------------------------

def _mgr(handler, tmp_ws, **budget):
    cfg = AgentConfig()
    for key, value in budget.items():
        setattr(cfg, key, value)
    db = Database()
    secrets = SecretStore(tmp_ws / "config" / "secrets.json")
    secrets.secrets_path.write_text('{"api_key": "test-key"}')
    return ModelManager(cfg, db, secrets,
                        transport=httpx.MockTransport(handler))


def _ok_resp(pt=10, ct=5):
    return {"choices": [{"message": {"role": "assistant", "content": "hi"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct},
            "model": "GLM-5.3-Flash"}


@pytest.mark.asyncio
async def test_total_request_budget_counts_failures(tmp_ws):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(500, json={"error": "boom"})

    mgr = _mgr(handler, tmp_ws, daily_model_requests=2,
               daily_successful_model_calls=100, daily_token_budget=10_000_000)
    with pytest.raises(ModelError):
        await mgr.chat([{"role": "user", "content": "hi"}])
    # Primary + fallback = 2 total attempts; budget now exhausted.
    assert calls["n"] == 2
    with pytest.raises(BudgetExceeded):
        await mgr.chat([{"role": "user", "content": "hi"}])
    assert calls["n"] == 2  # no further HTTP attempts
    summary = mgr.usage_summary()
    assert summary["total_requests"] == 2
    assert summary["successful_requests"] == 0


@pytest.mark.asyncio
async def test_successful_budget_separate_from_total(tmp_ws):
    mgr = _mgr(lambda req: httpx.Response(200, json=_ok_resp()), tmp_ws,
               daily_model_requests=100, daily_successful_model_calls=1,
               daily_token_budget=10_000_000)
    await mgr.chat([{"role": "user", "content": "hi"}])
    with pytest.raises(BudgetExceeded):
        await mgr.chat([{"role": "user", "content": "hi"}])
    summary = mgr.usage_summary()
    assert summary["successful_requests"] == 1
    assert summary["total_requests"] == 1
    assert summary["total_tokens"] == 15


@pytest.mark.asyncio
async def test_token_budget_blocks_before_call(tmp_ws):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=_ok_resp())

    mgr = _mgr(handler, tmp_ws, daily_model_requests=100,
               daily_successful_model_calls=100, daily_token_budget=100)
    with pytest.raises(BudgetExceeded):
        await mgr.chat([{"role": "user", "content": "hi"}], max_tokens=1500)
    assert calls["n"] == 0


@pytest.mark.asyncio
async def test_token_usage_estimator_fallback(tmp_ws):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "x" * 40},
                         "finish_reason": "stop"}], "model": "m"})

    mgr = _mgr(handler, tmp_ws, daily_model_requests=100,
               daily_successful_model_calls=100, daily_token_budget=10_000_000)
    await mgr.chat([{"role": "user", "content": "hello world"}])
    row = mgr.db.query_one("SELECT * FROM usage_log")
    assert row["estimated"] == 1 and row["total_tokens"] > 0
    assert mgr.usage_summary()["total_tokens"] == row["total_tokens"]
