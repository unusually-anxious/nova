"""Phase 1 workstream tests: inference backend, evidence/failure records,
benchmark harness, compute tools integration through the real registry."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from nova.compute.benchmark import (
    BenchmarkRunner, BenchmarkTask, fixture_tasks, load_results,
    local_agent_stub,
)
from nova.compute.evidence import (
    EvidenceLedger, FailureRecord, FailureStore, artifact_ref,
    redact_secrets,
)
from nova.compute.tools_integration import (
    deterministic_idempotency_key, propagate_emergency_stop,
    register_compute_tools,
)
from nova.config import AgentConfig
from nova.core.inference_backend import (
    BudgetDenied, FakeInferenceBackend, InferenceRouter,
    InferenceUnavailable, ModelAssignment, ModelManagerBackend, UnknownRole,
)
from nova.core.tools import ApprovalRequired, InvalidArguments, ToolRegistry
from nova.db import Database

MSGS = [{"role": "user", "content": "hi"}]


# --------------------------------------------------------------------------
# Evidence ledger
# --------------------------------------------------------------------------

class TestEvidenceLedger:
    def test_chain_and_entries(self, tmp_path):
        ledger = EvidenceLedger(tmp_path / "evidence.jsonl")
        first = ledger.record("tests passed", commands=[["pytest", "-q"]],
                              outputs_excerpt="10 passed", actor="agent",
                              job_id="job-1", cost={"tokens": 5})
        second = ledger.record("second claim", artifacts=[
            {"kind": "file", "path": "out.txt", "sha256": "ab" * 32, "bytes": 3}])
        entries = ledger.entries()
        assert [e["id"] for e in entries] == [first, second]
        assert entries[0]["prev_hash"] == "0" * 64
        assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
        result = ledger.verify_chain()
        assert result.ok and result.entries == 2 and bool(result)

    def test_append_from_new_instance_continues_chain(self, tmp_path):
        path = tmp_path / "evidence.jsonl"
        EvidenceLedger(path).record("one")
        EvidenceLedger(path).record("two")
        assert EvidenceLedger(path).verify_chain().ok

    def test_tamper_detected(self, tmp_path):
        path = tmp_path / "evidence.jsonl"
        ledger = EvidenceLedger(path)
        ledger.record("original claim")
        ledger.record("second")
        lines = path.read_text().splitlines()
        entry = json.loads(lines[0])
        entry["claim"] = "forged claim"
        lines[0] = json.dumps(entry, sort_keys=True)
        path.write_text("\n".join(lines) + "\n")
        result = EvidenceLedger(path).verify_chain()
        assert not result.ok
        assert any("entry_hash" in e for e in result.errors)

    def test_deleted_entry_detected(self, tmp_path):
        path = tmp_path / "evidence.jsonl"
        ledger = EvidenceLedger(path)
        for claim in ("a", "b", "c"):
            ledger.record(claim)
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0], lines[2]]) + "\n")
        assert not EvidenceLedger(path).verify_chain().ok

    def test_excerpt_capped_and_redacted(self, tmp_path):
        ledger = EvidenceLedger(tmp_path / "e.jsonl", excerpt_cap=50)
        ledger.record("claim", outputs_excerpt="api_key=supersecretvalue " + "x" * 200,
                      commands=["curl -H 'Authorization: Bearer abcdefgh12345678'"])
        entry = ledger.entries()[0]
        assert "supersecretvalue" not in entry["outputs_excerpt"]
        assert "[REDACTED]" in entry["outputs_excerpt"]
        assert "truncated" in entry["outputs_excerpt"]
        assert "abcdefgh12345678" not in entry["commands"][0]

    def test_artifact_ref_hashes_real_file(self, tmp_path):
        target = tmp_path / "out.txt"
        target.write_text("hello")
        ref = artifact_ref(target)
        assert ref["bytes"] == 5 and len(ref["sha256"]) == 64

    def test_empty_claim_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            EvidenceLedger(tmp_path / "e.jsonl").record("  ")


@pytest.mark.parametrize("text", [
    "api_key=abc123secret", "API-KEY: abc123secret",
    "Authorization: Bearer abcdefgh12345678",
    "token sk-abcdefgh12345678", "ghp_abcdefgh12345678",
    "password=hunter2hunter2", "AKIAIOSFODNN7EXAMPLE",
    "eyJabcdefghij.klmnopqrst.uvwxyz1234",
])
def test_redaction_patterns(text):
    out = redact_secrets(text)
    assert "[REDACTED]" in out
    for secret in ("abc123secret", "abcdefgh12345678", "hunter2hunter2",
                   "AKIAIOSFODNN7EXAMPLE"):
        assert secret not in out


def test_redaction_leaves_plain_text():
    assert redact_secrets("pytest: 10 passed in 0.5s") == "pytest: 10 passed in 0.5s"


# --------------------------------------------------------------------------
# Failure records
# --------------------------------------------------------------------------

class TestFailureRecords:
    def test_verified_claim_without_evidence_downgraded(self):
        record = FailureRecord(attempt="ran tests", root_cause="bad import",
                               fix="fixed import", status="verified")
        problems = record.validate()
        assert problems
        assert record.status == "hypothesis"  # never silently upgraded

    def test_verified_with_evidence_ok(self):
        record = FailureRecord(attempt="ran tests", root_cause="bad import",
                               fix="fixed import", status="verified",
                               evidence_refs=["ledger-entry-1"])
        assert record.validate() == []
        assert record.status == "verified"

    def test_hypothesis_without_evidence_is_honest_label(self):
        record = FailureRecord(attempt="ran tests", root_cause="maybe cache")
        assert record.validate() == []
        assert record.status == "hypothesis"

    def test_store_quarantines_invalid_and_search_excludes(self, tmp_path):
        store = FailureStore(tmp_path / "failures.jsonl")
        store.append(FailureRecord(
            attempt="import error in worker", root_cause="missing module",
            recognition_signature="ModuleNotFoundError worker import",
            tags=["import"], status="verified",
            evidence_refs=["ev-1"]))
        bad = store.append(FailureRecord(attempt=""))  # invalid -> quarantine
        assert bad.status == "quarantined"
        assert len(store.all()) == 1
        assert len(store.all(include_quarantined=True)) == 2
        hits = store.search("modulenotfounderror import")
        assert len(hits) == 1 and hits[0].root_cause == "missing module"
        assert store.search("nonexistent-keyword") == []

    def test_store_roundtrip_redacts(self, tmp_path):
        store = FailureStore(tmp_path / "failures.jsonl")
        store.append(FailureRecord(attempt="call failed api_key=supersecretvalue"))
        assert "supersecretvalue" not in (tmp_path / "failures.jsonl").read_text()


# --------------------------------------------------------------------------
# Benchmark harness
# --------------------------------------------------------------------------

class TestBenchmark:
    async def test_fixture_tasks_pass_with_stub_and_record(self, tmp_path):
        ledger = EvidenceLedger(tmp_path / "evidence.jsonl")
        runner = BenchmarkRunner(local_agent_stub,
                                 results_path=tmp_path / "results.jsonl",
                                 ledger=ledger, model_label="stub",
                                 backend_label="local")
        results = await runner.run_all(fixture_tasks())
        assert [r.passed for r in results] == [True, True]
        assert all(r.evidence_refs for r in results)
        assert all(r.model_label == "stub" and r.backend_label == "local"
                   for r in results)
        assert ledger.verify_chain().ok
        summary = runner.summary()
        assert summary["total"] == 2 and summary["passed"] == 2
        assert summary["failed"] == 0
        recorded = load_results(tmp_path / "results.jsonl")
        assert [r.task_id for r in recorded] == [r.task_id for r in results]

    async def test_failure_recorded_not_hidden(self, tmp_path):
        def failing(task, workdir):
            return {"exit_code": 1, "output": "boom"}
        runner = BenchmarkRunner(failing, results_path=tmp_path / "r.jsonl")
        results = await runner.run_all(fixture_tasks())
        assert [r.passed for r in results] == [False, False]
        assert runner.summary()["failed"] == 2
        assert all(r.check_results for r in results)

    async def test_exception_and_no_checks_are_failures(self):
        def exploding(task, workdir):
            raise RuntimeError("agent died")
        runner = BenchmarkRunner(exploding)
        result = await runner.run_task(fixture_tasks()[0])
        assert not result.passed and "agent died" in result.error

        unchecked = BenchmarkTask(id="no-checks", category="fixture")
        result = await BenchmarkRunner(local_agent_stub).run_task(unchecked)
        assert not result.passed and "ungraded" in result.error

    async def test_timeout_recorded(self):
        async def slow(task, workdir):
            await asyncio.sleep(5)
            return {"exit_code": 0, "output": "ready"}
        task = BenchmarkTask(id="slow", category="fixture", timeout=0.05,
                             checks=[{"kind": "exit_code", "equals": 0}])
        result = await BenchmarkRunner(slow).run_task(task)
        assert not result.passed and "timeout" in result.error

    def test_summary_of_no_runs_is_zero_not_invented(self):
        summary = BenchmarkRunner(local_agent_stub).summary()
        assert summary["total"] == 0 and summary["passed"] == 0

    def test_invalid_check_rejected(self):
        with pytest.raises(ValueError):
            BenchmarkTask(id="x", category="c", checks=[{"kind": "vibes"}])


# --------------------------------------------------------------------------
# Inference backend / router
# --------------------------------------------------------------------------

def _router(**kwargs):
    primary = FakeInferenceBackend("provider-a", replies=["primary reply"],
                                   model="model-a")
    fallback = FakeInferenceBackend("provider-b", replies=["fallback reply"],
                                    model="model-b")
    router = InferenceRouter(
        backends=[primary, fallback],
        assignments=[ModelAssignment(
            role="coding", provider="provider-a", model="model-a",
            fallback_provider="provider-b", fallback_model="model-b")],
        **kwargs)
    return router, primary, fallback


class TestInferenceRouter:
    async def test_route_and_chat(self):
        router, primary, _ = _router()
        assert router.route("coding").provider == "provider-a"
        result = await router.chat(MSGS, role="coding", max_tokens=100)
        assert result["content"] == "primary reply"
        assert result["model"] == "model-a"
        assert result["usage"]["total_tokens"] > 0
        assert result["metadata"]["fallback_used"] is False
        assert primary.calls[0]["max_tokens"] == 100

    async def test_fallback_is_announced_never_silent(self):
        router, primary, _ = _router()
        primary._replies = [RuntimeError("provider down")]
        result = await router.chat(MSGS, role="coding")
        assert result["content"] == "fallback reply"
        meta = result["metadata"]
        assert meta["fallback_used"] is True and meta["degraded"] is True
        assert meta["provider"] == "provider-b"
        assert "provider down" in meta["primary_error"]

    async def test_all_backends_fail_raises(self):
        router, primary, fallback = _router()
        primary._replies = [RuntimeError("a down")]
        fallback._replies = [RuntimeError("b down")]
        with pytest.raises(InferenceUnavailable, match="a down"):
            await router.chat(MSGS, role="coding")

    async def test_pin_beats_assignment_and_disables_fallback(self):
        router, primary, fallback = _router()
        router.pin("coding", "provider-b", "pinned-model")
        assert router.route("coding").model == "pinned-model"
        result = await router.chat(MSGS, role="coding")
        assert result["metadata"]["pinned"] is True
        assert result["metadata"]["provider"] == "provider-b"
        assert primary.calls == []
        # Pinned backend failing must not silently fall back.
        fallback._replies = [RuntimeError("pinned down")]
        with pytest.raises(InferenceUnavailable):
            await router.chat(MSGS, role="coding")
        assert router.unpin("coding") is True
        assert router.route("coding").provider == "provider-a"

    async def test_budget_hook_denies_before_any_call(self):
        router, primary, fallback = _router(
            budget_hook=lambda ctx: "daily envelope exhausted")
        with pytest.raises(BudgetDenied, match="daily envelope"):
            await router.chat(MSGS, role="coding")
        assert primary.calls == [] and fallback.calls == []

    async def test_budget_hook_allows(self):
        seen = []
        router, _, _ = _router(
            budget_hook=lambda ctx: seen.append(ctx) or True)
        result = await router.chat(MSGS, role="coding", max_tokens=10)
        assert result["content"] == "primary reply"
        assert seen[0]["role"] == "coding" and seen[0]["max_tokens"] == 10

    def test_unknown_role(self):
        router, _, _ = _router()
        with pytest.raises(UnknownRole):
            router.route("nope")

    async def test_provider_switch_leaves_compute_config_unchanged(self):
        compute_config = {"backend": "qemu-kvm", "image": "nova-linux-v1",
                          "workspace": "/workspace", "limits": {"cpu": 2}}
        before = copy.deepcopy(compute_config)
        router, _, _ = _router()
        await router.chat(MSGS, role="coding")
        # Config-only provider/model switch (blueprint 3.4).
        router.add_backend(FakeInferenceBackend("provider-c",
                                                replies=["c reply"]))
        router.assign(ModelAssignment(role="coding", provider="provider-c",
                                      model="model-c"))
        result = await router.chat(MSGS, role="coding")
        assert result["content"] == "c reply"
        assert compute_config == before

    async def test_model_manager_adapter(self):
        class FakeManager:
            def __init__(self):
                self.calls = []

            async def chat(self, messages, *, model=None, max_tokens=None, **kw):
                self.calls.append((messages, model, max_tokens))
                return {"content": "managed", "model": model or "primary",
                        "usage": {"total_tokens": 3}, "tool_calls": []}

        manager = FakeManager()
        backend = ModelManagerBackend(manager)
        result = await backend.chat(MSGS, role="coding", model="m1",
                                    max_tokens=50)
        assert result["content"] == "managed" and result["model"] == "m1"
        assert manager.calls[0][1:] == ("m1", 50)


# --------------------------------------------------------------------------
# Compute tools integration (real ToolRegistry, temp DB)
# --------------------------------------------------------------------------

class FakeComputeClient:
    def __init__(self):
        self.calls = []
        self.stopped = False

    def call(self, method, params, idempotency_key=None, approval_token=None):
        self.calls.append({"method": method, "params": params,
                           "idempotency_key": idempotency_key})
        return {"ok": True, "method": method, "params": params}

    def emergency_stop(self):
        self.stopped = True
        return {"stopped": True}


@pytest.fixture()
def compute_registry(tmp_ws, tmp_path):
    db = Database(str(tmp_path / "nova.db"))
    registry = ToolRegistry(AgentConfig(autonomy_level=2), db)
    client = FakeComputeClient()
    names = register_compute_tools(registry, client)
    yield registry, db, client, names
    db.close()


class TestComputeTools:
    def test_registered_names_and_shell_absent_by_default(self, compute_registry):
        registry, _, _, names = compute_registry
        assert names == ["compute_health", "compute_fs_read",
                         "compute_fs_write", "compute_fs_delete",
                         "compute_exec"]
        assert registry.get("compute_shell") is None
        risks = {n: registry.get(n).risk_class for n in names}
        assert risks == {"compute_health": "low", "compute_fs_read": "low",
                         "compute_fs_write": "medium",
                         "compute_fs_delete": "sensitive",
                         "compute_exec": "medium"}

    def test_shell_only_when_enabled(self, tmp_ws, tmp_path):
        db = Database(str(tmp_path / "nova.db"))
        registry = ToolRegistry(AgentConfig(autonomy_level=2), db)
        names = register_compute_tools(registry, FakeComputeClient(),
                                       enable_shell=True)
        assert "compute_shell" in names
        assert registry.get("compute_shell").risk_class == "sensitive"
        db.close()

    async def test_low_tool_executes_via_registry(self, compute_registry):
        registry, _, client, _ = compute_registry
        result = await registry.execute("agent", "compute_health", {})
        assert result["state"] == "done"
        assert result["result"]["method"] == "health.ping"
        read = await registry.execute("agent", "compute_fs_read",
                                      {"path": "notes.txt"})
        assert read["state"] == "done"
        assert client.calls[-1]["method"] == "fs.read"
        assert client.calls[-1]["idempotency_key"] is None  # read-only

    async def test_mutating_tool_passes_deterministic_idempotency_key(
            self, compute_registry):
        registry, _, client, _ = compute_registry
        args = {"path": "a.txt", "content": "hello"}
        await registry.execute("user", "compute_fs_write", args)
        await registry.execute("user", "compute_fs_write", args)
        keys = [c["idempotency_key"] for c in client.calls]
        assert keys[0] == keys[1] == deterministic_idempotency_key(
            "compute_fs_write", {"path": "a.txt", "content": "hello",
                                 "append": False})

    async def test_sensitive_delete_requires_approval_at_autonomy_0(
            self, tmp_ws, tmp_path):
        db = Database(str(tmp_path / "nova.db"))
        registry = ToolRegistry(AgentConfig(autonomy_level=0), db)
        client = FakeComputeClient()
        register_compute_tools(registry, client)
        with pytest.raises(ApprovalRequired):
            await registry.execute("agent", "compute_fs_delete",
                                   {"path": "important.txt"})
        assert client.calls == []  # handler never ran
        db.close()

    async def test_schema_rejects_bad_argv_type(self, compute_registry):
        registry, _, client, _ = compute_registry
        with pytest.raises(InvalidArguments):
            await registry.execute("user", "compute_exec",
                                   {"argv": "ls -la"})  # string, not argv list
        with pytest.raises(InvalidArguments):
            await registry.execute("user", "compute_exec", {"argv": [42]})
        assert client.calls == []

    async def test_exec_argv_passes_through(self, compute_registry):
        registry, _, client, _ = compute_registry
        result = await registry.execute(
            "user", "compute_exec", {"argv": ["echo", "hi"]})
        assert result["state"] == "done"
        assert client.calls[-1]["method"] == "proc.exec"
        assert client.calls[-1]["params"]["argv"] == ["echo", "hi"]

    def test_emergency_stop_propagation(self, compute_registry):
        registry, _, client, _ = compute_registry
        status = propagate_emergency_stop(registry)
        assert status["registry_stopped"] is True
        assert status["client_stopped"] is True and client.stopped
        # Client-only form also works.
        other = FakeComputeClient()
        assert propagate_emergency_stop(other)["client_stopped"] is True
        assert other.stopped
