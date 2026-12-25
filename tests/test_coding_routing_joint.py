"""Phase 6: joint compute+model routing, tools, CLI, local backend."""
from __future__ import annotations

import asyncio
import json

import pytest

from nova.coding.routing import (
    AdaptiveRouter, LocalModelBackend, PerformanceLedger, RoutingConfig,
    RoutingError, default_candidates, joint_decide)
from nova.coding.routing_cli import main as routing_cli_main
from nova.coding.routing_tools import register_routing_tools
from nova.compute.policy import Candidate as ComputeCandidate
from nova.compute.types import BackendKind, CostEstimate, IsolationTier
from nova.core.inference_backend import InferenceUnavailable
from nova.config import AgentConfig
from nova.core.tools import ToolRegistry
from nova.db import Database


def _compute():
    return [
        ComputeCandidate(name="home-qemu", kind=BackendKind.QEMU_KVM,
                         tier=IsolationTier.VM, performance_score=0.8),
        ComputeCandidate(name="cloud-vm", kind=BackendKind.CLOUD,
                         tier=IsolationTier.CLOUD_VM, billable=True,
                         estimate=CostEstimate(low=0.1, high=0.5,
                                               price_source="fake"),
                         performance_score=0.9),
    ]


def _router(tmp_path, config=None):
    ledger = PerformanceLedger(tmp_path / "routing.db")
    return AdaptiveRouter(ledger, default_candidates(), config), ledger


class TestJointRouting:
    def test_local_compute_cloud_model_default(self, tmp_path):
        router, ledger = _router(tmp_path)
        record = joint_decide(router, compute_candidates=_compute(),
                              task_type="coding", job_id="j1")
        assert record["compute"]["chosen"] == "home-qemu"
        assert record["combination"] == "local compute + cloud model"
        assert record["joint_record_hash"]
        ledger.close()

    def test_privacy_forces_local_both_layers(self, tmp_path):
        router, ledger = _router(tmp_path)
        record = joint_decide(router, compute_candidates=_compute(),
                              task_type="coding", job_id="j2",
                              privacy_class="personal")
        assert record["compute"]["chosen"] == "home-qemu"
        assert record["model"]["chosen"]["location"] == "local"
        assert record["combination"] == "local compute + local model"
        eliminated = dict(record["model"]["eliminated"])
        assert any("privacy" in why for why in eliminated.values())
        ledger.close()

    def test_cloud_compute_cloud_model(self, tmp_path):
        router, ledger = _router(tmp_path)
        record = joint_decide(
            router, compute_candidates=_compute(),
            placement_policy="CLOUD_PREFERRED",
            task_type="planning", job_id="j3")
        assert record["compute"]["chosen"] == "cloud-vm"
        assert record["combination"] == "cloud compute + cloud model"
        ledger.close()

    def test_no_compute_candidate_refuses(self, tmp_path):
        router, ledger = _router(tmp_path)
        with pytest.raises(RoutingError, match="no eligible compute"):
            joint_decide(router, compute_candidates=[],
                         task_type="coding", job_id="j4")
        ledger.close()


class TestLocalBackend:
    def test_stub_never_contacts_network(self):
        backend = LocalModelBackend()
        with pytest.raises(InferenceUnavailable, match="not contacted"):
            asyncio.run(backend.chat([{"role": "user", "content": "hi"}]))

    def test_fake_transport_roundtrip(self):
        seen = {}

        def transport(payload):
            seen.update(payload)
            return {"model": payload["model"],
                    "message": {"content": "hello"},
                    "prompt_eval_count": 3, "eval_count": 2}

        backend = LocalModelBackend(transport=transport)
        result = asyncio.run(backend.chat(
            [{"role": "user", "content": "hi"}], max_tokens=16))
        assert result["content"] == "hello"
        assert result["usage"]["total_tokens"] == 5
        assert result["usage"]["cost"] == 0.0
        assert seen["options"] == {"num_predict": 16}
        assert seen["stream"] is False


class TestToolsAndCli:
    def test_tools_through_registry(self, tmp_path):
        router, ledger = _router(tmp_path)
        db = Database(tmp_path / "nova.db")
        registry = ToolRegistry(AgentConfig(), db)
        register_routing_tools(registry, router)
        names = {s.name for s in registry._tools.values()} \
            if hasattr(registry, "_tools") else set()
        assert "model_route_explain" in names
        tools = register_routing_tools.__wrapped__ \
            if hasattr(register_routing_tools, "__wrapped__") else None
        assert tools is None  # plain function; handlers tested below
        from nova.coding.routing_tools import RoutingTools
        handlers = RoutingTools(router)
        decided = handlers.decide(task_type="coding", job_id="jt")
        decision_id = decided["decision"]["decision_id"]
        assert "chosen" in handlers.explain(decision_id=decision_id)[
            "explanation"]
        recorded = handlers.record_outcome(
            provider="amd-tokenlab", model="DeepSeek-V4.1-Flash",
            version="tokenlab-2026-12", task_type="coding", success=True,
            grader="tests", evidence_ref="job:jt", decision_id=decision_id)
        assert recorded["recorded"]
        with pytest.raises(RoutingError, match="self-graded|refused"):
            handlers.record_outcome(
                provider="x", model="y", version="v1", task_type="coding",
                success=True, grader="model", evidence_ref="ev")
        pin = handlers.request_pin(scope="coding", model="GLM-5.3-Flash")
        assert pin["pin_request"]["status"] == "awaiting_kai_config"
        db.close()
        ledger.close()

    def test_cli_decide_stats_explain(self, tmp_path, capsys):
        db = str(tmp_path / "routing.db")
        assert routing_cli_main(
            ["--db", db, "decide", "implement feature",
             "--task-type", "coding"]) == 0
        out = capsys.readouterr().out
        assert "shadow" in out and "DeepSeek" in out
        assert routing_cli_main(["--db", db, "stats"]) == 0
        stats = json.loads(capsys.readouterr().out)
        assert stats["mode"] == "shadow" and stats["chain"]["ok"]
        assert routing_cli_main(["--db", db, "verify-chain"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"]

    def test_config_example_loads(self):
        from pathlib import Path
        path = Path(__file__).resolve().parent.parent / "config" / \
            "model-routing.example.json"
        config = RoutingConfig.from_dict(
            json.loads(path.read_text(encoding="utf-8")))
        assert config.mode == "shadow"
        assert config.exploration_cap == 0.1
        assert config.min_samples == 20
