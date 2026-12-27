"""Extensions (custom tools/skills/MCP) + mobile UI regression tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.config import AgentConfig
from nova.core.mcp_client import McpBridge
from nova.core.tools import ApprovalRequired, ToolError, ToolRegistry
from nova.dashboard import AgentState, create_app
from nova.db import Database
from nova.extensions import ExtensionManager
from tests.test_mcp_client import SERVER_SCRIPT

HTML = (Path(__file__).parent.parent / "nova" / "static"
        / "index.html").read_text(encoding="utf-8")


@pytest.fixture()
def ext(tmp_ws):
    db = Database()
    reg = ToolRegistry(AgentConfig(), db)
    reg.register_builtins()
    bridge = McpBridge(reg)
    mgr = ExtensionManager(tmp_ws, reg, bridge)
    yield mgr, reg, db
    db.close()


class TestCustomTools:
    @pytest.mark.asyncio
    async def test_template_tool_disabled_then_enabled(self, ext):
        mgr, reg, _ = ext
        out = mgr.add_custom_tool({
            "name": "greet", "type": "template", "description": "greet",
            "template": "Hello {name}!",
            "input_schema": {"type": "object",
                             "properties": {"name": {"type": "string"}},
                             "required": ["name"],
                             "additionalProperties": False}})
        assert out["name"] == "custom_greet" and out["allowed"] is False
        assert out["risk_class"] == "low"
        with pytest.raises(Exception):
            await reg.execute("user", "custom_greet", {"name": "Kai"})
        reg.set_permission("custom_greet", True)
        result = await reg.execute("user", "custom_greet", {"name": "Kai"})
        assert result["result"] == {"text": "Hello Kai!"}
        # persisted + reloadable
        assert (mgr.custom_tools_path).exists()
        mgr.remove_custom_tool("custom_greet")
        assert "custom_greet" not in {t["name"] for t in reg.list_tools()}

    def test_webhook_ssrf_guards(self, ext):
        mgr, _, _ = ext
        for url in ("http://example.com/hook", "https://127.0.0.1/hook",
                    "https://10.0.0.5/hook", "https://localhost/hook",
                    "https://user:pw@example.com/hook"):
            with pytest.raises(ToolError):
                mgr.add_custom_tool({"name": "hook", "type": "webhook",
                                     "url": url})

    @pytest.mark.asyncio
    async def test_command_tool_sensitive_approval_and_no_shell(self, ext):
        mgr, reg, _ = ext
        out = mgr.add_custom_tool({
            "name": "echoer", "type": "command",
            "argv": [sys.executable, "-c",
                     "import sys; print(sys.argv[1])", "{text}"],
            "input_schema": {"type": "object",
                             "properties": {"text": {"type": "string"}},
                             "required": ["text"]}})
        assert out["risk_class"] == "sensitive" and out["allowed"] is False
        reg.set_permission("custom_echoer", True)
        with pytest.raises(ApprovalRequired) as err:
            await reg.execute("user", "custom_echoer",
                              {"text": "hi; rm -rf /"})
        result = await reg.approve_operation(err.value.op_id)
        # placeholder is one argv element: shell metachars are inert text
        assert result["result"]["stdout"].strip() == "hi; rm -rf /"

    def test_name_collision_and_bad_schema_rejected(self, ext):
        mgr, _, _ = ext
        mgr.add_custom_tool({"name": "dup", "type": "template",
                             "template": "x"})
        with pytest.raises(ToolError):
            mgr.add_custom_tool({"name": "dup", "type": "template",
                                 "template": "y"})
        with pytest.raises(ToolError):
            mgr.add_custom_tool({"name": "bad name!", "type": "template",
                                 "template": "y"})


class TestSkills:
    def test_skill_lifecycle_and_prompt_block(self, ext):
        mgr, _, _ = ext
        skill = mgr.add_skill("Reviewer", "reviews code",
                              "Always check error handling first.")
        assert skill["enabled"] is False
        assert mgr.skills_prompt_block() == ""
        mgr.update_skill(skill["id"], enabled=True)
        block = mgr.skills_prompt_block()
        assert "enabled_skills" in block
        assert "Always check error handling" in block
        assert "cannot grant permissions" in block
        mgr.update_skill(skill["id"],
                         instructions="Check tests first.")
        assert "Check tests first" in mgr.skills_prompt_block()
        mgr.remove_skill(skill["id"])
        assert mgr.list_skills() == []
        assert json.loads(mgr.skills_path.read_text()) == []


class TestMcpConfig:
    @pytest.mark.asyncio
    async def test_add_never_executes_test_connects_env_names_only(
            self, ext, tmp_ws, monkeypatch):
        mgr, reg, _ = ext
        script = tmp_ws / "srv.py"
        script.write_text(SERVER_SCRIPT)
        monkeypatch.setenv("MY_SECRET_VALUE", "shh-do-not-leak")
        added = mgr.add_mcp_server({
            "name": "tester", "command": sys.executable,
            "args": [str(script)], "env_names": ["MY_SECRET_VALUE"],
            "enabled": False})
        assert added["connected"] is False
        assert mgr.connected_mcp() == []          # add did not execute
        assert mgr.startup_mcp_entries() == []    # disabled: no boot connect
        listed = mgr.list_mcp_servers()
        assert listed[0]["env_names"] == ["MY_SECRET_VALUE"]
        assert "shh-do-not-leak" not in json.dumps(listed)
        out = await mgr.connect_mcp("tester", persist_enabled=False)
        assert out["connected"] is True
        assert out["tools"][0]["name"] == "mcp_tester_echo"
        entry = next(t for t in reg.list_tools()
                     if t["name"] == "mcp_tester_echo")
        assert entry["allowed"] is False and entry["risk_class"] == "sensitive"
        await mgr.disable_mcp("tester")
        assert mgr.connected_mcp() == []
        assert mgr.list_mcp_servers()[0]["enabled"] is False
        await mgr.remove_mcp("tester")
        assert mgr.list_mcp_servers() == []

    def test_legacy_env_values_never_listed(self, ext):
        mgr, _, _ = ext
        mgr.mcp_path.parent.mkdir(parents=True, exist_ok=True)
        mgr.mcp_path.write_text(json.dumps([{
            "name": "legacy", "command": "python3", "args": [],
            "env": {"API_KEY": "secret-value"}}]))
        listed = mgr.list_mcp_servers()
        assert listed[0]["env_names"] == ["API_KEY"]
        assert "secret-value" not in json.dumps(listed)
        assert listed[0]["enabled"] is True  # legacy default preserved


@pytest.fixture()
def client(tmp_ws, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    monkeypatch.delenv("NOVA_REQUIRE_LOGIN", raising=False)
    monkeypatch.delenv("NOVA_BIND_HOST", raising=False)
    with TestClient(create_app(), client=("127.0.0.1", 54321),
                    raise_server_exceptions=False) as c:
        yield c


class TestExtensionsApi:
    def test_overview_and_skill_flow_loopback(self, client):
        resp = client.get("/api/extensions")
        assert resp.status_code == 200
        data = resp.json()
        assert {"tools", "custom_tools", "skills", "mcp_servers"} <= set(data)
        resp = client.post("/api/extensions/skills", json={
            "name": "Concise", "description": "",
            "instructions": "Answer in at most three sentences."})
        assert resp.status_code == 200, resp.text
        skill = resp.json()
        resp = client.patch(f"/api/extensions/skills/{skill['id']}",
                            json={"enabled": True})
        assert resp.json()["enabled"] is True
        resp = client.delete(f"/api/extensions/skills/{skill['id']}")
        assert resp.status_code == 200

    def test_custom_tool_and_mcp_add_via_api(self, client):
        resp = client.post("/api/extensions/custom-tools", json={
            "name": "greet", "type": "template", "template": "Hi {name}"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["allowed"] is False
        resp = client.post("/api/extensions/mcp-servers", json={
            "name": "demo", "command": "python3", "args": ["-V"],
            "env_names": ["SOME_KEY"]})
        assert resp.status_code == 200, resp.text
        assert resp.json()["connected"] is False
        overview = client.get("/api/extensions").json()
        assert overview["mcp_servers"][0]["connected"] is False

    def test_health_detail_on_loopback_without_cookie(self, client):
        # Regression: status stuck on "Connecting…" because the first
        # health call (no cookie yet) returned no initialized detail.
        client.cookies.clear()
        data = client.get("/api/health").json()
        assert data.get("initialized") is True
        assert "model_configured" in data


class TestMobileUi:
    def test_drawer_single_scroll(self):
        assert 'class="sidebar-scroll"' in HTML
        assert "#conv-history { overflow-y: auto" not in HTML
        assert "scrollbar-width: thin" in HTML

    def test_chat_actions_compact_not_stacked_row(self):
        assert 'class="chat-actions"' in HTML
        assert ".chat-actions { flex-direction: row; }" in HTML
        # old full-width stacked actions row is gone
        assert 'style="flex-wrap:wrap;margin-top:6px"' not in HTML

    def test_activity_hidden_when_empty_and_latest_floating(self):
        assert 'class="activity-panel hidden"' in HTML
        assert 'panel.classList.toggle("hidden", !shown)' in HTML
        assert "#scroll-bottom-btn { position: absolute" in HTML

    def test_status_resolves_and_polls(self):
        assert 'setAgentStatus("ready", "Ready")' in HTML
        assert "setInterval(loadHealth, 20000)" in HTML
        assert "Connection problem" in HTML

    def test_extensions_section_present(self):
        for marker in ("Extensions", "ext-tool-add", "ext-skill-add",
                       "ext-mcp-add", "custom-tools-list", "skills-list",
                       "mcp-servers-list", "/api/extensions"):
            assert marker in HTML, marker
        assert "innerHTML" not in HTML
        assert "localStorage" not in HTML


    def test_desktop_layout_preserved_breakpoint_only(self):
        # Breakpoints remain; conversation-first layout applies on desktop too.
        assert "@media (min-width: 861px)" in HTML
        assert "@media (max-width: 860px)" in HTML
        assert 'id="new-chat-btn"' in HTML
        assert 'id="conv-history"' in HTML
