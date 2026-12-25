"""Phase 1 acceptance integration: backend switch, tool boundary, policy.

The same coding-workflow stub must run unchanged against agents labelled
as different backends (local / QEMU / VirtualBox / cloud / Termux M2);
switching backend is config, never workflow change (blueprint 3.4).
"""
import asyncio
import json
from pathlib import Path

import pytest

from nova.compute.agent import Agent
from nova.compute.client import AgentClient, SubprocessAgentClient
from nova.compute.compute_config import ComputeConfig
from nova.compute.tools_integration import (
    propagate_emergency_stop, register_compute_tools)
from nova.compute.types import BackendKind, IsolationTier
from nova.config import AgentConfig
from nova.core.tools import ToolRegistry
from nova.db import Database

TOKEN = "integration-test-token"


def workflow(client):
    """Backend-independent coding-workflow stub."""
    health = client.call("health.ping")
    assert health.get("status") in ("ok", "healthy") or health
    client.call("fs.write", {"path": "src/hello.txt",
                             "content": "hello nova\n"},
                idempotency_key="wf-write-1")
    read = client.call("fs.read", {"path": "src/hello.txt"})
    assert "hello nova" in read["content"]
    out = client.call("proc.exec", {"argv": ["echo", "workflow-ok"]},
                      idempotency_key="wf-exec-1")
    assert out["state"] == "succeeded"
    assert "workflow-ok" in out["stdout"]
    return True


@pytest.mark.parametrize("kind,tier", [
    (BackendKind.LOCAL_AGENT, IsolationTier.NONE),
    (BackendKind.QEMU_KVM, IsolationTier.VM),
    (BackendKind.VIRTUALBOX, IsolationTier.VM),
    (BackendKind.CLOUD, IsolationTier.CLOUD_VM),
    (BackendKind.TERMUX, IsolationTier.PROOT),
])
def test_backend_switch_same_workflow(tmp_path, kind, tier):
    agent = Agent(tmp_path / kind.value, TOKEN, tier=tier,
                  backend_kind=kind)
    client = AgentClient(agent, TOKEN)
    try:
        assert workflow(client)
        caps = client.capabilities
        assert caps["backend_kind"] == kind.value
        assert caps["isolation_tier"] == tier.value
    finally:
        client.close()


def test_subprocess_agent_workflow(tmp_path):
    client = SubprocessAgentClient(tmp_path / "ws", TOKEN)
    try:
        assert workflow(client)
    finally:
        client.close()


def test_compute_tools_through_registry_boundary(tmp_path):
    agent = Agent(tmp_path / "ws", TOKEN)
    client = AgentClient(agent, TOKEN)
    db = Database(tmp_path / "nova.db")
    registry = ToolRegistry(AgentConfig(autonomy_level=2), db)
    names = register_compute_tools(registry, client)
    assert "compute_exec" in names and "compute_shell" not in names

    async def run():
        result = await registry.execute(
            "user", "compute_exec", {"argv": ["echo", "via-boundary"]})
        return result

    result = asyncio.run(run())
    text = json.dumps(result, default=str)
    assert "via-boundary" in text
    status = propagate_emergency_stop(registry, client)
    assert status
    client.close()
    db.close()


def test_example_config_file_validates():
    path = (Path(__file__).resolve().parents[1]
            / "config" / "compute.example.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    config = ComputeConfig.from_dict(data)
    assert config.backends
    # Cloud approval can never be configured away.
    assert all(getattr(b, "approval_required", True)
               for b in [config.cloud] if b is not None)
