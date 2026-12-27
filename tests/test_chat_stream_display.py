"""Streamed chat display: SSE framing and conversation-first navigation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")


def _extract_sse_helpers() -> str:
    start = HTML.index("function sseFrameBoundary")
    end = HTML.index("async function sendChat")
    return HTML[start:end]


def test_dashboard_parser_is_crlf_aware():
    assert "function sseFrameBoundary" in HTML
    assert "\\r\\n\\r\\n" in HTML
    assert 'buf.indexOf("\\n\\n")' not in HTML
    assert "sseDataPayload" in HTML


@pytest.mark.skipif(shutil.which("node") is None, reason="node required")
def test_sse_parser_reads_crlf_and_lf_frames():
    helpers = _extract_sse_helpers()
    script = helpers + r"""
function collect(raw) {
  let buf = raw;
  const events = [];
  let bound;
  while ((bound = sseFrameBoundary(buf))) {
    const frame = buf.slice(0, bound.index);
    buf = buf.slice(bound.index + bound.length);
    const payload = sseDataPayload(frame);
    if (payload) events.push(JSON.parse(payload));
  }
  if (buf.trim()) {
    const payload = sseDataPayload(buf);
    if (payload) events.push(JSON.parse(payload));
  }
  return events;
}
const crlf = 'event: delta\r\ndata: {"type":"delta","delta":"Hi"}\r\n\r\n'
  + 'event: done\r\ndata: {"type":"done","reply":"Hi"}\r\n\r\n';
const lf = 'event: delta\ndata: {"type":"delta","delta":"Hi"}\n\n'
  + 'event: done\ndata: {"type":"done","reply":"Hi"}\n\n';
const crlfEvents = collect(crlf);
const lfEvents = collect(lf);
if (crlfEvents.length !== 2 || lfEvents.length !== 2) process.exit(2);
if (crlfEvents[0].delta !== "Hi" || crlfEvents[1].type !== "done") process.exit(3);
if (lfEvents[0].delta !== "Hi" || lfEvents[1].reply !== "Hi") process.exit(4);
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_brand_mark_is_supernova_not_four_point_sparkle():
    assert "M12 2.5 14.6 9.4 21.5 12" not in HTML
    assert "M12 2 L14.5 9.5 L22 12" not in HTML
    assert "function supernovaMark" in HTML
    assert 'data-nova-mark="24"' in HTML
    assert 'href="/favicon.svg"' in HTML
    favicon = (Path(dashboard_module.__file__).parent
               / "static" / "favicon.svg").read_text(encoding="utf-8")
    assert "<polygon " in favicon
    assert "#1A1F26" in favicon
    assert "#FFFFFF" in favicon
    assert "stroke-linecap" not in favicon
    assert "#6EA8FE" not in favicon
    assert '"#1A1F26"' in HTML
    assert "17.02,12.80 16.09,3.10" in HTML
    assert 'setAttribute("stroke-linecap", "round")' not in HTML.split("function supernovaMark", 1)[1].split("function hydrateNovaMarks", 1)[0]


def test_chat_model_and_thinking_resolve_to_supported_models():
    from nova.config import AgentConfig
    from nova.core.conversation import ConversationEngine

    class _Cfg:
        primary_model = "DeepSeek-V4.1-Flash"
        fallback_model = "GLM-5.3-Flash"
        reasoning_model = "GLM-5.3-Flash"
        structured_model = "DeepSeek-V4.1-Flash"

    engine = ConversationEngine.__new__(ConversationEngine)
    engine.config = _Cfg()
    assert engine.resolve_chat_model(None, False) == "DeepSeek-V4.1-Flash"
    assert engine.resolve_chat_model("GLM-5.3-Flash", False) == "GLM-5.3-Flash"
    assert engine.resolve_chat_model("DeepSeek-V4.1-Flash", True) == "GLM-5.3-Flash"
    try:
        engine.resolve_chat_model("not-a-nova-model", False)
        raise AssertionError("unknown model should be rejected")
    except ValueError:
        pass
    assert AgentConfig().reasoning_model == "GLM-5.3-Flash"


def test_sidebar_is_conversation_history_not_section_catalog():
    sidebar = HTML.split('id="sidebar"', 1)[1].split('id="scrim"', 1)[0]
    assert 'id="new-chat-btn"' in sidebar
    assert 'id="conv-search"' in sidebar
    assert 'id="conv-history"' in sidebar
    assert 'data-tab="settings"' in sidebar
    for grouped in ("Talk", "Mind", "Work", "System"):
        assert f">{grouped}<" not in sidebar
    assert 'id="tabs"' not in sidebar
    assert "Incognito" not in sidebar
    composer = HTML.split('class="composer-controls"', 1)[1].split('id="attach-row"', 1)[0]
    assert 'id="incognito-toggle"' not in composer
    assert "Edit & resend" in HTML
    settings = HTML.split('id="tab-settings"', 1)[1].split("</section>", 1)[0]
    assert 'id="incognito-toggle"' in settings
    assert 'id="speak-replies"' in settings
    assert 'id="voice-autosend"' in settings
    assert 'id="tabs"' in settings
    for tab in ("dash", "memory", "goals", "proposals", "reminders",
                "files", "dev", "tools", "ops", "activity"):
        assert f'data-tab="{tab}"' in settings
    assert "settings-row-title" in settings
    memory = HTML.split('id="tab-memory"', 1)[1].split("</section>", 1)[0]
    assert ">user_fact<" not in memory
    assert "You told NOVA" in memory
    empty = HTML.split('id="chat-empty"', 1)[1].split('id="suggested-prompts"', 1)[0]
    assert 'id="empty-greeting"' in empty
    assert "How can I help?" not in empty
    assert "Ask a question" not in empty
    assert "model_configured === false" in HTML


@pytest.fixture()
def client(tmp_ws, monkeypatch):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ef" * 16
    data["dashboard_token_hash"] = store._hash_token(
        "stream-display-token", data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


def test_configured_model_key_is_reported_as_configured(tmp_ws, monkeypatch):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ef" * 16
    data["dashboard_token_hash"] = store._hash_token(
        "stream-display-token", data["dashboard_token_salt"])
    data["api_key"] = "configured-test-key"
    store._write(data)
    monkeypatch.delenv("NOVA_API_KEY", raising=False)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as keyed:
        login = keyed.post("/api/login", json={"token": "stream-display-token"})
        assert login.status_code == 200
        health = keyed.get("/api/health").json()
        degraded = keyed.get("/api/chat/degraded").json()
    assert health["model_configured"] is True
    assert degraded["model_configured"] is True
    assert degraded["degraded"] is False


def test_status_reply_is_readable_not_a_usage_dump():
    from nova.core.conversation import ConversationEngine

    class _Cfg:
        primary_model = "DeepSeek-V4.1-Flash"
        fallback_model = "GLM-5.3-Flash"

    engine = ConversationEngine.__new__(ConversationEngine)
    engine.config = _Cfg()
    engine._emergency_active = lambda: False
    reply = engine._format_status_reply({
        "successful_requests": 0,
        "daily_successful_model_calls": 200,
        "total_tokens": 0,
        "daily_token_budget": 500000,
    })
    assert "DeepSeek-V4.1-Flash" in reply
    assert "Today: 0 of 200 model calls, 0 of 500000 tokens." in reply
    assert "successful_requests" not in reply
    assert "{" not in reply


def test_chat_stream_uses_crlf_frames_for_local_status(client):
    login = client.post("/api/login", json={"token": "stream-display-token"})
    assert login.status_code == 200
    with client.stream("POST", "/api/chat/stream",
                       json={"message": "/status"}) as resp:
        assert resp.status_code == 200
        raw = b"".join(resp.iter_bytes())
    assert b"\r\n\r\n" in raw
    assert b"\n\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode("utf-8")
    assert '"type": "delta"' in text or '"type":"delta"' in text
    assert '"type": "done"' in text or '"type":"done"' in text
    assert "Usage today: {" not in text
    assert "Today:" in text
    assert "successful_requests" not in text
    # The dashboard parser must recover those events from the live bytes.
    helpers = _extract_sse_helpers()
    if shutil.which("node") is None:
        pytest.skip("node required")
    script = helpers + "\nconst raw = " + json.dumps(text) + r""";
let buf = raw;
const events = [];
let bound;
while ((bound = sseFrameBoundary(buf))) {
  const frame = buf.slice(0, bound.index);
  buf = buf.slice(bound.index + bound.length);
  const payload = sseDataPayload(frame);
  if (payload) events.push(JSON.parse(payload));
}
if (!events.some((e) => e.type === "delta") || !events.some((e) => e.type === "done")) {
  process.exit(2);
}
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
