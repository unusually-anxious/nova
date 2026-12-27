"""External-review P0/P1 regressions (core stream).

Covers: credentials fchmod/fd-leak/non-ASCII hash/stale-lock inode,
memory evidence sentinel actors + confirmed_by_user + contradiction
cross-resolution, tools caller-cancel token signal /
completed_after_cancel_request persistence / intent retry, event-bus
subscriber CancelledError isolation, model_manager stream_options 400
retry + capped settlement with in-flight reservations, schema
multipleOf/overflow/node budget, conversation latest-N window,
agent_core maintenance enabled flags + MCP shutdown await, and
probe_models redaction order/scope.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from nova.config import AgentConfig
from nova.core.agent_core import AgentCore
from nova.core.cancellation import OperationCancelled
from nova.core.conversation import ConversationEngine
from nova.core.event_bus import EventBus
from nova.core.memory import EvidenceError, MemoryError, MemoryStore
from nova.core.model_manager import BudgetExceeded, ModelError, ModelManager
from nova.core.schema_validation import SchemaError, validate_args, validate_schema
from nova.core.tools import ApprovalRequired, PermissionDenied, ToolError, ToolRegistry, ToolSpec
from nova.credentials import SecretStore
from nova.db import Database


# -- helpers -------------------------------------------------------------------

def mem_env():
    db = Database()
    db.execute("INSERT INTO conversations(id, created_at) VALUES('c1','2026-01-01')")
    db.execute(
        "INSERT INTO messages(id, conversation_id, role, content, created_at)"
        " VALUES(1,'c1','user','I like tea','2026-01-01')")
    return db, MemoryStore(db)


def make_registry(tmp_ws, **config_kwargs):
    db = Database()
    config = AgentConfig(autonomy_level=2, **config_kwargs)
    reg = ToolRegistry(config, db)
    return reg, db


def register(reg, name, handler, **kwargs):
    reg.register(ToolSpec(name, name, handler, **kwargs))
    reg.set_permission(name, True)


# -- 1 credentials ---------------------------------------------------------------

class TestCredentials:
    def test_write_without_fchmod(self, tmp_path, monkeypatch):
        # Windows has no os.fchmod; writing must not crash.
        monkeypatch.delattr(os, "fchmod", raising=False)
        store = SecretStore(tmp_path / "config" / "secrets.json")
        token = store.ensure_dashboard_token()
        assert store.verify_dashboard_token(token)

    def test_fd_closed_on_write_error(self, tmp_path, monkeypatch):
        store = SecretStore(tmp_path / "config" / "secrets.json")
        store.secrets_path.parent.mkdir(parents=True)

        def boom(fd, mode):
            raise OSError("fchmod failed")

        monkeypatch.setattr(os, "fchmod", boom)
        fd_dir = Path("/proc/self/fd")
        before = len(list(fd_dir.iterdir())) if fd_dir.exists() else None
        for _ in range(5):
            with pytest.raises(OSError):
                store._write({"api_key": "x"})
        if before is not None:
            assert len(list(fd_dir.iterdir())) <= before
        assert not list(store.secrets_path.parent.glob(".secrets-*.tmp"))

    def test_non_ascii_stored_hash_returns_false(self, tmp_path):
        store = SecretStore(tmp_path / "secrets.json")
        store.secrets_path.write_text(json.dumps(
            {"dashboard_token_salt": "00" * 16,
             "dashboard_token_hash": "é" * 64}))
        assert store.verify_dashboard_token("anything") is False

    def test_stale_lock_recovered(self, tmp_path):
        store = SecretStore(tmp_path / "config" / "secrets.json")
        store.secrets_path.parent.mkdir(parents=True)
        lock = store.secrets_path.with_name("secrets.json.lock")
        lock.write_text("999 0\n")
        old = time.time() - 60
        os.utime(lock, (old, old))
        token = store.ensure_dashboard_token()
        assert store.verify_dashboard_token(token)
        assert not lock.exists()

    def test_successor_lock_not_unlinked(self, tmp_path, monkeypatch):
        store = SecretStore(tmp_path / "config" / "secrets.json")
        lock = store.secrets_path.with_name("secrets.json.lock")

        def fake_write(data):
            # A successor replaces our lock while we hold it.
            lock.unlink()
            lock.write_text("successor")

        monkeypatch.setattr(store, "_write", fake_write)
        store.ensure_dashboard_token()
        assert lock.read_text() == "successor"

    def test_stale_rename_of_fresh_lock_restored(self, tmp_path, monkeypatch):
        store = SecretStore(tmp_path / "config" / "secrets.json")
        store.secrets_path.parent.mkdir(parents=True)
        lock = store.secrets_path.with_name("secrets.json.lock")
        lock.write_text("stale")
        old = time.time() - 60
        os.utime(lock, (old, old))
        real_rename = os.rename
        raced = {"done": False}

        def racing_rename(src, dst):
            if not raced["done"]:
                raced["done"] = True
                # Competitor releases stale lock, creates a fresh one and
                # the token, all between our stat and rename.
                Path(src).unlink()
                Path(src).write_text("fresh-lock")
                store.secrets_path.write_text(json.dumps(
                    {"dashboard_token_hash": "ab" * 32,
                     "dashboard_token_salt": "00" * 16}))
            return real_rename(src, dst)

        monkeypatch.setattr(os, "rename", racing_rename)
        with pytest.raises(RuntimeError, match="already exists"):
            store.ensure_dashboard_token()
        assert lock.read_text() == "fresh-lock"

    def test_stale_lock_inode_reuse_fresh_lock_restored(
            self, tmp_path, monkeypatch):
        """CI regression: runner filesystems reuse the unlinked stale
        lock's inode for the competitor's fresh lock, so inode equality
        alone misidentified the fresh lock as stale and deleted it
        (FileNotFoundError at lock.read_text() on all CI versions).
        Simulate reuse by forcing the moved file's stat inode/device
        to the stale lock's while keeping its fresh mtime/size."""
        store = SecretStore(tmp_path / "config" / "secrets.json")
        store.secrets_path.parent.mkdir(parents=True)
        lock = store.secrets_path.with_name("secrets.json.lock")
        lock.write_text("stale")
        old = time.time() - 60
        os.utime(lock, (old, old))
        stale_stat = lock.stat()
        real_rename = os.rename
        real_stat = Path.stat
        raced = {"done": False}

        def racing_rename(src, dst):
            if not raced["done"]:
                raced["done"] = True
                Path(src).unlink()
                Path(src).write_text("fresh-lock")
                store.secrets_path.write_text(json.dumps(
                    {"dashboard_token_hash": "ab" * 32,
                     "dashboard_token_salt": "00" * 16}))
            return real_rename(src, dst)

        def reuse_stat(self, *args, **kwargs):
            result = real_stat(self, *args, **kwargs)
            if ".stale-" in self.name:
                return SimpleNamespace(
                    st_ino=stale_stat.st_ino, st_dev=stale_stat.st_dev,
                    st_mtime=result.st_mtime,
                    st_mtime_ns=result.st_mtime_ns, st_size=result.st_size)
            return result

        monkeypatch.setattr(os, "rename", racing_rename)
        monkeypatch.setattr(Path, "stat", reuse_stat)
        with pytest.raises(RuntimeError, match="already exists"):
            store.ensure_dashboard_token()
        assert lock.read_text() == "fresh-lock"


# -- 2 memory --------------------------------------------------------------------

class TestMemoryActors:
    @pytest.mark.parametrize("actor", [None, "agent", "system", "maintenance"])
    def test_sentinel_token_not_honoured_for_untrusted_actor(self, actor):
        db, mem = mem_env()
        with pytest.raises(EvidenceError):
            mem.add("fact", "confirmed_fact", "minted", 0.9,
                    evidence="user:confirmation", actor=actor)
        db.close()

    @pytest.mark.parametrize("actor", ["user", "dashboard"])
    def test_sentinel_token_honoured_for_user_and_dashboard(self, actor):
        db, mem = mem_env()
        mid = mem.add("fact", "confirmed_fact", "confirmed", 0.9,
                      evidence="dashboard:user", actor=actor)
        assert mem.get(mid)["status"] == "active"
        db.close()

    def test_agent_cannot_supersede_with_sentinel(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", "lives in Berlin", 0.9, actor="user")
        with pytest.raises(EvidenceError):
            mem.supersede(old, "fact", "confirmed_fact", "lives in Paris", 0.9,
                          evidence="user:confirmation", actor="agent")
        assert mem.get(old)["status"] == "active"
        db.close()

    @pytest.mark.parametrize("actor", [None, "agent", "system", "maintenance",
                                       "dashboard"])
    def test_confirmed_by_user_only_with_actor_user(self, actor):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", "lives in Berlin", 0.9, actor="user")
        with pytest.raises(MemoryError):
            mem.supersede(old, "fact", "user_fact", "lives in Paris", 0.9,
                          confirmed_by_user=True, actor=actor)
        assert mem.get(old)["status"] == "active"
        db.close()

    def test_confirmed_by_user_with_actor_user_works(self):
        db, mem = mem_env()
        old = mem.add("fact", "user_fact", "lives in Berlin", 0.9, actor="user")
        new = mem.supersede(old, "fact", "user_fact", "lives in Paris", 0.9,
                            confirmed_by_user=True, actor="user")
        assert mem.get(new)["status"] == "active"
        assert mem.get(old)["status"] == "superseded"
        db.close()

    def test_accept_resolves_other_pending_for_candidate(self):
        db, mem = mem_env()
        a = mem.add("fact", "user_fact", "lives in Berlin", 0.9, actor="user")
        b = mem.add("fact", "user_fact", "lives in Munich", 0.9, actor="user")
        cand = mem.add("fact", "agent_observation", "lives in Paris", 0.9,
                       evidence="msg:1", actor="agent", pending_review=True)
        c1 = mem.flag_contradiction(a, cand)
        c2 = mem.flag_contradiction(b, cand)
        mem.resolve_contradiction(c1, accept=True, actor="user")
        assert mem.get(cand)["status"] == "active"
        assert mem.get(a)["status"] == "superseded"
        assert mem.get(b)["status"] == "superseded"
        assert mem.list_contradictions() == []
        # The second contradiction is already resolved; rejecting it now
        # must not delete the accepted candidate.
        with pytest.raises(MemoryError):
            mem.resolve_contradiction(c2, accept=False, actor="user")
        assert mem.get(cand)["status"] == "active"
        db.close()

    def test_reject_never_deletes_active_candidate(self):
        db, mem = mem_env()
        existing = mem.add("fact", "user_fact", "lives in Berlin", 0.9,
                           actor="user")
        cand = mem.add("fact", "user_fact", "lives in Paris", 0.9, actor="user")
        cur = db.execute(
            "INSERT INTO memory_contradictions(existing_memory_id,"
            " candidate_memory_id, status, created_at)"
            " VALUES(?,?,'pending','2026-01-01')", (existing, cand))
        result = mem.resolve_contradiction(int(cur.lastrowid), accept=False,
                                           actor="user")
        assert result["reason"] == "candidate_active_kept"
        assert mem.get(cand)["status"] == "active"
        db.close()


# -- 3 tools ---------------------------------------------------------------------

class TestTools:
    async def test_caller_cancel_signals_token(self, tmp_ws):
        reg, db = make_registry(tmp_ws)
        saw_cancel = threading.Event()
        started = threading.Event()

        def handler(cancellation_token=None):
            started.set()
            if cancellation_token.wait(timeout=5):
                saw_cancel.set()
            return {"ok": True}

        register(reg, "slow", handler)
        task = asyncio.create_task(
            reg.execute("user", "slow", {}, intent_id="cancel-1"))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(saw_cancel.wait, 5)
        row = db.query_one("SELECT state FROM operations")
        # Batch3: declaring/waiting on the token without checkpoint()/
        # mark_no_effect() is not proof of no effect, so this is
        # interrupted (verify-first), not clean-cancelled.
        assert row["state"] == "interrupted"
        db.close()

    async def test_completed_after_cancel_flag_persisted_and_returned(self, tmp_ws):
        reg, db = make_registry(tmp_ws)
        calls = {"n": 0}

        def handler(cancellation_token=None):
            calls["n"] += 1
            cancellation_token.cancel("test cancel")
            return {"ok": 1}

        register(reg, "ignores_cancel", handler)
        result = await reg.execute("user", "ignores_cancel", {},
                                   intent_id="cac-1")
        assert result["state"] == "done"
        assert result["completed_after_cancel_request"] is True
        assert result["result"] == {"ok": 1}
        outcome = json.loads(db.query_one("SELECT outcome FROM operations")
                             ["outcome"])
        assert outcome["completed_after_cancel_request"] is True
        assert outcome["result"] == {"ok": 1}
        # Duplicate under same intent: exactly-once, flag + result unwrapped.
        dup = await reg.execute("user", "ignores_cancel", {}, intent_id="cac-1")
        assert dup["duplicate"] is True
        assert dup["completed_after_cancel_request"] is True
        assert dup["result"] == {"ok": 1}
        assert calls["n"] == 1
        db.close()

    async def test_failed_intent_can_retry(self, tmp_ws):
        reg, db = make_registry(tmp_ws)
        calls = {"n": 0}

        def handler():
            calls["n"] += 1
            if calls["n"] == 1:
                raise ToolError("transient failure")
            return {"ok": True}

        register(reg, "flaky", handler)
        with pytest.raises(ToolError):
            await reg.execute("agent", "flaky", {}, intent_id="task:1")
        result = await reg.execute("agent", "flaky", {}, intent_id="task:1")
        assert result["state"] == "done"
        assert calls["n"] == 2
        states = [r["state"] for r in db.query(
            "SELECT state FROM operations ORDER BY created_at, rowid")]
        assert states == ["failed", "done"]
        db.close()

    async def test_cancelled_intent_can_retry(self, tmp_ws):
        reg, db = make_registry(tmp_ws)
        calls = {"n": 0}

        def handler(cancellation_token=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OperationCancelled("stopped",
                                         effect_may_have_occurred=False)
            return {"ok": True}

        register(reg, "stoppable", handler)
        first = await reg.execute("agent", "stoppable", {}, intent_id="task:2")
        assert first["state"] == "cancelled"
        result = await reg.execute("agent", "stoppable", {}, intent_id="task:2")
        assert result["state"] == "done"
        assert calls["n"] == 2
        db.close()

    async def test_awaiting_approval_intent_not_reexecuted(self, tmp_ws):
        reg, db = make_registry(tmp_ws)
        calls = {"n": 0}

        def handler():
            calls["n"] += 1
            return {"ok": True}

        register(reg, "medium_tool", handler, risk_class="medium")
        with pytest.raises(ApprovalRequired) as first:
            await reg.execute("agent", "medium_tool", {}, intent_id="task:3")
        with pytest.raises(ApprovalRequired) as second:
            await reg.execute("agent", "medium_tool", {}, intent_id="task:3")
        assert first.value.op_id == second.value.op_id
        assert calls["n"] == 0
        db.close()

    async def test_retry_counts_against_daily_budget(self, tmp_ws):
        reg, db = make_registry(tmp_ws, daily_autonomous_actions=1)
        calls = {"n": 0}

        def handler():
            calls["n"] += 1
            raise ToolError("always fails")

        register(reg, "failing", handler)
        with pytest.raises(ToolError):
            await reg.execute("agent", "failing", {}, intent_id="task:4")
        with pytest.raises(PermissionDenied):
            await reg.execute("agent", "failing", {}, intent_id="task:4")
        assert calls["n"] == 1
        db.close()


# -- 4 event bus -----------------------------------------------------------------

class TestEventBus:
    async def test_subscriber_cancelled_error_isolated(self):
        bus = EventBus()
        ran = []

        async def bad(payload):
            raise asyncio.CancelledError()

        async def good(payload):
            ran.append(payload)

        bus.subscribe("topic", bad)
        bus.subscribe("topic", good)
        await bus.publish("topic", {"x": 1})  # must not raise
        assert ran == [{"x": 1}]

    async def test_publisher_cancellation_propagates(self):
        bus = EventBus(handler_timeout=30)

        async def slow(payload):
            await asyncio.sleep(30)

        bus.subscribe("topic", slow)
        task = asyncio.create_task(bus.publish("topic", {}))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


# -- 5 model manager -------------------------------------------------------------

def make_manager(tmp_ws, handler=None, **config_kwargs):
    (tmp_ws / "config" / "secrets.json").write_text('{"api_key": "test-key"}')
    config = AgentConfig(daily_model_calls=100, **config_kwargs)
    transport = httpx.MockTransport(handler) if handler else None
    return ModelManager(config, Database(),
                        SecretStore("config/secrets.json"),
                        transport=transport)


class TestModelManager:
    def test_capped_settlement_preserves_other_reservations(self, tmp_ws):
        mgr = make_manager(tmp_ws, daily_token_budget=100)
        a = mgr._reserve_full(60)
        b = mgr._reserve_full(40)
        mgr._settle_reservation(a, "m", True, 80, 80, 0, False)
        # B's 40-token reservation is still accounted in flight.
        assert mgr.usage_summary()["reserved_tokens"] == 40
        mgr._settle_reservation(b, "m", True, 0, 0, 0, False)
        assert mgr.usage_summary()["total_tokens"] == 80
        # 80 already spent: a fresh 40-token reservation must be denied.
        with pytest.raises(BudgetExceeded):
            mgr._reserve_full(40)
        c = mgr._reserve_full(20)
        mgr._settle_reservation(c, "m", True, 0, 0, 0, False)
        assert mgr.usage_summary()["total_tokens"] == 80

    async def test_stream_options_400_retried_once_without(self, tmp_ws):
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            if "stream_options" in bodies[-1]:
                return httpx.Response(400, json={"error": "stream_options?"})
            sse = ('data: {"choices":[{"delta":{"content":"hi"},'
                   '"finish_reason":null}]}\n\n'
                   'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                   '"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
                   "data: [DONE]\n\n")
            return httpx.Response(200, text=sse,
                                  headers={"content-type": "text/event-stream"})

        mgr = make_manager(tmp_ws, handler)
        chunks = [c async for c in mgr.stream_chat(
            [{"role": "user", "content": "hi"}], max_tokens=50)]
        assert {"delta": "hi"} in chunks
        assert len(bodies) == 2
        assert "stream_options" in bodies[0]
        assert "stream_options" not in bodies[1]
        assert bodies[0]["model"] == bodies[1]["model"]
        await mgr.aclose()

    async def test_stream_400_twice_gives_up(self, tmp_ws):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(400, json={"error": "bad request"})

        mgr = make_manager(tmp_ws, handler)
        with pytest.raises(ModelError):
            [c async for c in mgr.stream_chat(
                [{"role": "user", "content": "hi"}], max_tokens=50)]
        assert calls["n"] == 2  # with stream_options, then once without
        await mgr.aclose()


# -- 6 schema validation ---------------------------------------------------------

class TestSchema:
    @pytest.mark.parametrize("divisor", [0, -1, float("inf"), float("nan"),
                                         10 ** 400, "2", True])
    def test_validate_schema_rejects_bad_multiple_of(self, divisor):
        with pytest.raises(SchemaError):
            validate_schema({"type": "number", "multipleOf": divisor})

    @pytest.mark.parametrize("divisor", [0, -2, float("inf")])
    def test_validate_args_rejects_bad_multiple_of_without_schema_check(
            self, divisor):
        with pytest.raises(SchemaError):
            validate_args(10, {"type": "number", "multipleOf": divisor})

    def test_multiple_of_normal_and_large(self):
        validate_args(0.3, {"type": "number", "multipleOf": 0.1})
        validate_args(10 ** 16, {"type": "number", "multipleOf": 2})
        with pytest.raises(SchemaError):
            validate_args(10, {"type": "number", "multipleOf": 3})

    def test_huge_int_value_no_overflow_error(self):
        with pytest.raises(SchemaError):
            validate_args(10 ** 400, {"type": "number"})
        with pytest.raises(SchemaError):
            validate_args(10 ** 400, {"type": "integer",
                                       "multipleOf": 2})

    def test_tiny_divisor_no_overflow_error(self):
        with pytest.raises(SchemaError):
            validate_args(1e308, {"type": "number", "multipleOf": 1e-308})

    def test_combiner_node_budget_bounds_exponential(self):
        schema = {"type": "string"}
        for _ in range(20):
            schema = {"anyOf": [schema, schema]}
        with pytest.raises(SchemaError, match="node budget"):
            validate_args(123, schema)

    def test_legit_combiner_still_validates(self):
        schema = {"allOf": [{"type": "integer", "minimum": 0},
                            {"multipleOf": 2}]}
        validate_args(4, schema)
        with pytest.raises(SchemaError):
            validate_args(3, schema)


# -- 7 conversation --------------------------------------------------------------

class TestGetMessages:
    def _engine(self):
        db = Database()
        db.execute("INSERT INTO conversations(id, created_at)"
                   " VALUES('c1','2026-01-01')")
        for i in range(1, 11):
            db.execute(
                "INSERT INTO messages(conversation_id, role, content,"
                " created_at) VALUES('c1','user',?,'2026-01-01')",
                (f"msg-{i}",))
        engine = object.__new__(ConversationEngine)
        engine.db = db
        return db, engine

    def test_latest_window_chronological(self):
        db, engine = self._engine()
        msgs = engine.get_messages("c1", limit=3)
        assert [m["content"] for m in msgs] == ["msg-8", "msg-9", "msg-10"]
        older = engine.get_messages("c1", limit=3, offset=3)
        assert [m["content"] for m in older] == ["msg-5", "msg-6", "msg-7"]
        db.close()

    def test_legacy_oldest_window(self):
        db, engine = self._engine()
        msgs = engine.get_messages("c1", limit=3, latest=False)
        assert [m["content"] for m in msgs] == ["msg-1", "msg-2", "msg-3"]
        db.close()


# -- 8 agent core ----------------------------------------------------------------

class TestAgentCoreMaintenance:
    async def test_maintenance_passes_enabled_true(self):
        core = object.__new__(AgentCore)
        core._stopping = asyncio.Event()
        settings = {"maintenance_decay_enabled": "1",
                    "maintenance_prune_enabled": "1"}
        core.db = SimpleNamespace(get_setting=settings.get)
        core.config = SimpleNamespace(autonomy_level=0)
        calls = {}
        core.learning = SimpleNamespace(
            apply_decay=lambda **kw: calls.setdefault("decay", kw))
        core.memory = SimpleNamespace(
            prune=lambda **kw: calls.setdefault("prune", kw) or 0)
        core.autonomy = SimpleNamespace(review_stale_goals=lambda: None)

        async def stop_after_first(seconds):
            return True

        core._sleep = stop_after_first
        await core._maintenance_loop()
        assert calls["decay"] == {"enabled": True}
        assert calls["prune"]["enabled"] is True

    async def test_shutdown_awaits_mcp_disconnect_async(self):
        core = object.__new__(AgentCore)
        core._stopping = asyncio.Event()
        core._background_tasks = []
        done = []

        async def disconnect_async(name):
            await asyncio.sleep(0.01)
            done.append(name)

        def disconnect(name):  # sync path must not be used
            raise AssertionError("sync disconnect used")

        core.mcp = SimpleNamespace(
            _clients={"srv": object()},
            disconnect_async=disconnect_async, disconnect=disconnect)

        async def aclose():
            done.append("model")

        core.model = SimpleNamespace(aclose=aclose)
        core.db = SimpleNamespace(close=lambda: done.append("db"))
        await core.shutdown()
        assert done == ["srv", "model", "db"]


# -- 9 probe_models --------------------------------------------------------------

def load_probe_models():
    path = Path(__file__).resolve().parents[1] / "tools" / "probe_models.py"
    spec = importlib.util.spec_from_file_location("probe_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestProbeModels:
    def test_redacts_env_and_secrets_file_keys_before_truncate(
            self, tmp_ws, monkeypatch):
        file_key = "file-secret-key-1234567890"
        env_key = "env-secret-key-0987654321"
        (tmp_ws / "config" / "secrets.json").write_text(
            json.dumps({"api_key": file_key}))
        monkeypatch.setenv("NOVA_API_KEY", env_key)
        probe = load_probe_models()
        # Keys straddling the 300-char truncation boundary.
        text = "x" * 280 + file_key + " y " + env_key
        safe = probe._safe_error(RuntimeError(text))
        assert file_key not in safe
        assert env_key not in safe
        assert "file-secret" not in safe
        assert len(safe) <= 300
        short = probe._safe_error(RuntimeError(f"{file_key} {env_key}"))
        assert short.count("[redacted]") == 2
