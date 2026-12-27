"""Dashboard UI/UX redesign regression tests.

Static contract checks on the single-file frontend: design system,
sidebar/drawer navigation, chat composer, safe markdown, real-data
overview/activity surfaces, accessibility/responsive hooks — and that
every pre-redesign element id and security property survives.
"""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")

# Element ids that existed before the redesign (behaviour wiring).
LEGACY_IDS = {
    "login-view", "login-token", "login-btn", "login-error",
    "stepup-overlay", "stepup-title", "stepup-action", "stepup-token",
    "stepup-error", "stepup-cancel", "stepup-confirm", "app-view",
    "status-autonomy", "status-model", "status-stop", "logout-btn",
    "tabs", "tab-chat", "chat-log", "chat-input", "mic-btn", "send-btn",
    "speak-replies", "tab-dash", "briefing", "briefing-refresh",
    "run-cycle-btn", "cycle-result", "curiosity", "curiosity-generate-btn",
    "topic-input", "topic-add-btn", "topic-list", "tab-memory",
    "mem-origin", "mem-kind", "mem-importance", "mem-content",
    "mem-add-btn", "mem-query", "mem-list", "contradiction-list",
    "contradictions-refresh", "mem-export-btn", "mem-purge-btn",
    "tab-goals", "goal-title", "goal-desc", "goal-propose-btn",
    "goal-list", "goals-refresh", "tab-proposals", "proposal-list",
    "proposals-refresh", "preference-list", "pref-key", "pref-value",
    "pref-save-btn", "tab-reminders", "rem-msg", "rem-due", "rem-repeat",
    "rem-add-btn", "rem-fire-btn", "reminder-list", "tab-activity",
    "activity-list", "activity-refresh", "tab-ops", "approval-list",
    "review-list", "ops-refresh", "tab-tools", "tools-list", "tab-dev",
    "dev-overview", "dev-refresh", "dev-seed-btn", "dev-job-task",
    "dev-job-workspace", "dev-job-project", "dev-job-submit",
    "dev-job-list", "dev-job-detail", "dev-approvals", "dev-policy",
    "dev-lesson-state", "dev-lesson-q", "dev-lesson-list", "dev-routing",
    "dev-pin-scope", "dev-pin-model", "dev-pin-btn", "dev-costs",
    "dev-compute", "dev-ws-select", "dev-ws-load", "dev-file-list",
    "dev-file-view", "dev-edit-path", "dev-edit-old", "dev-edit-new",
    "dev-edit-propose", "dev-proposal-list", "dev-term-argv",
    "dev-term-run", "dev-term-out", "dev-history", "tab-settings",
    "autonomy-select", "autonomy-apply-btn", "traits",
    "emergency-stop-btn", "emergency-clear-btn",
}


class TestDesignSystem:
    def test_palette_and_tokens(self):
        for token in ("#F4F5F7", "#ECEEF1", "#FFFFFF", "#E6E8EC",
                      "#2F343A", "#1C2128", "#4B5563", "#D5D9E0",
                      "#0F7A4A"):
            assert token in HTML, token
        assert "#090D16" not in HTML
        assert "radial-gradient" not in HTML

    def test_no_oversized_blue_bubbles(self):
        assert ".bubble.user" not in HTML
        assert "#2b4a7d" not in HTML

    def test_responsive_and_a11y_hooks(self):
        assert "viewport-fit=cover" in HTML
        assert "env(safe-area-inset-bottom)" in HTML
        assert "prefers-reduced-motion" in HTML
        assert "focus-visible" in HTML
        assert 'aria-label="Open navigation"' in HTML
        assert 'role="log"' in HTML
        assert "overflow-x: hidden" in HTML


class TestStructure:
    def test_all_legacy_ids_preserved(self):
        ids = set(re.findall(r'id="([^"]+)"', HTML))
        assert LEGACY_IDS <= ids, sorted(LEGACY_IDS - ids)

    def test_sidebar_navigation_replaces_tabs(self):
        assert 'id="sidebar"' in HTML
        assert 'id="new-chat-btn"' in HTML
        assert 'id="conv-history"' in HTML
        assert 'id="menu-btn"' in HTML
        assert 'id="collapse-btn"' in HTML
        for tab in ("chat", "dash", "memory", "goals", "proposals",
                    "reminders", "activity", "ops", "tools", "dev",
                    "settings"):
            assert f'data-tab="{tab}"' in HTML
            assert f'id="tab-{tab}"' in HTML

    def test_chat_composer(self):
        assert '<textarea id="chat-input"' in HTML
        assert 'id="stop-btn"' in HTML
        assert 'id="scroll-bottom-btn"' in HTML
        assert 'id="chat-empty"' in HTML
        assert "Shift+Enter" in HTML
        assert "autoExpand" in HTML

    def test_agent_identity_and_real_status(self):
        assert 'id="agent-status"' in HTML
        assert 'id="status-model-name"' in HTML
        assert "setAgentStatus" in HTML
        assert "Thinking" in HTML

    def test_overview_and_activity_surfaces(self):
        assert 'id="overview-grid"' in HTML
        assert 'id="activity-panel"' in HTML
        for endpoint in ("/api/conversations", "/api/goals",
                         "/api/proposals", "/api/memories",
                         "/api/activity", "/api/operations",
                         "/api/dev/jobs", "/api/usage", "/api/settings"):
            assert endpoint in HTML, endpoint


class TestSafeRendering:
    def test_no_unsafe_sinks_or_storage(self):
        for forbidden in ("innerHTML", "localStorage", "sessionStorage",
                          "document.write", "prompt("):
            assert forbidden not in HTML, forbidden
        assert "textContent" in HTML

    def test_markdown_is_dom_built(self):
        assert "function renderMarkdown" in HTML
        assert "function mdInline" in HTML
        assert "code-block" in HTML
        # links restricted to http(s)
        assert "https?:" in HTML

    def test_csp_script_hash_matches(self):
        match = re.search(r"<script>(.*?)</script>", HTML, re.S)
        assert match, "inline script present"
        digest = hashlib.sha256(match.group(1).encode()).digest()
        expected = "'sha256-" + base64.b64encode(digest).decode() + "'"
        assert expected in dashboard_module._csp_header()
        script_src = dashboard_module._csp_header().split(
            "script-src")[1].split(";")[0]
        assert "unsafe-inline" not in script_src


@pytest.fixture()
def client(tmp_ws, monkeypatch):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "cd" * 16
    data["dashboard_token_hash"] = store._hash_token(
        "redesign-test-token", data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


class TestServedApp:
    def test_index_and_auth_flow(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "NOVA" in resp.text
        assert 'id="sidebar"' in resp.text
        assert client.get("/api/settings").status_code == 401
        assert client.post("/api/login", json={
            "token": "redesign-test-token"}).status_code == 200
        assert client.get("/api/settings").status_code == 200
        health = client.get("/api/health").json()
        assert health["initialized"] is True
        convs = client.get("/api/conversations?limit=5")
        assert convs.status_code == 200
        assert isinstance(convs.json(), list)
