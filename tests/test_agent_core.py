"""End-to-end smoke tests for the assembled AgentCore."""

from __future__ import annotations

import pytest
import pytest_asyncio

from nova.config import AgentConfig
from nova.core.agent_core import AgentCore
from nova.credentials import SecretStore


@pytest_asyncio.fixture()
async def core(tmp_ws):
    c = AgentCore(AgentConfig(), base_dir=tmp_ws)
    await c.startup()
    yield c
    await c.shutdown()


@pytest.mark.asyncio
class TestAgentCore:
    async def test_boot_generates_dashboard_token_once(self, core, tmp_ws):
        path = tmp_ws / "config" / "secrets.json"
        data = path.read_text()
        assert "dashboard_token_hash" in data
        # A second boot must not regenerate.
        from nova.core.personality import Personality  # noqa: F401 — ensure imports fine
        again = AgentCore(AgentConfig(), base_dir=tmp_ws)
        await again.startup()
        again.db.close()
        assert path.read_text() == data

    async def test_recovery_pass_empty_on_fresh_boot(self, core):
        assert await core.startup() == []

    async def test_chat_reports_missing_key(self, core):
        out = await core.conversation.handle_user_message("hello")
        assert out.get("no_model") is True

    async def test_emergency_stop_blocks_tool_execution(self, core):
        core.tools.emergency_stop()
        from nova.core.tools import EmergencyStopped
        with pytest.raises(EmergencyStopped):
            await core.tools.execute(
                "user", "note_list", {},
                actor_token=core.actor_authority.mint("user", "test"))
        core.db.close()

    async def test_memory_write_and_retrieval_wiring(self, core):
        core.memory.add("fact", "user_fact", "user's favorite tea is jasmine green tea", 0.9)
        hits = core.retriever.relevant("what tea do I like?")
        assert hits and "jasmine" in hits[0]["content"]

    async def test_autonomy_gate_wiring_level2(self, tmp_ws):
        core = AgentCore(AgentConfig(autonomy_level=2), base_dir=tmp_ws)
        await core.startup()
        result = await core.tools.execute("agent", "note_list", {}, source="autonomy")
        assert result["state"] == "done"
        await core.shutdown()
