"""Integration regression tests: dashboard redesign 2 + agent chat round 2.

The two branches both rewrote nova/static/index.html from the same base.
These checks pin the merged result: redesign layout/drawers/menu and
round-2 chat features coexist exactly once, with no emoji icons and the
single-file security contract intact.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import nova.dashboard as dashboard_module

HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")

REDESIGN_IDS = {
    "chats-panel", "chats-btn", "chats-close-btn", "overflow-btn",
    "chat-actions", "empty-greeting",
}
ROUND2_IDS = {
    "attach-input", "attach-row", "mention-box", "voice-autosend",
    "voice-privacy", "degraded-banner", "proactive-cards",
    "compact-btn", "clear-pinned-btn", "archived-btn",
}


def test_no_duplicate_element_ids():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    dupes = [k for k, v in Counter(ids).items() if v > 1]
    assert dupes == []


def test_redesign_and_round2_ids_coexist():
    ids = set(re.findall(r'\bid="([^"]+)"', HTML))
    assert REDESIGN_IDS <= ids
    assert ROUND2_IDS <= ids


def test_attachment_button_in_composer_controls_row():
    controls = HTML.split('class="composer-controls"', 1)[1]
    controls = controls.split('id="attach-row"', 1)[0]
    assert 'for="attach-input"' in controls
    assert 'id="plus-btn"' in controls
    assert 'id="model-btn"' in controls
    assert 'id="mic-btn"' in controls
    assert 'id="send-btn"' in controls
    assert 'id="voice-autosend"' in HTML
    # Plus sits left of the field; model, mic, and send sit on the right.
    assert controls.index('id="plus-btn"') < controls.index('id="chat-input"')
    assert controls.index('id="chat-input"') < controls.index('id="model-btn"')
    assert controls.index('id="model-btn"') < controls.index('id="mic-btn"')
    assert controls.index('id="mic-btn"') < controls.index('id="send-btn"')
    assert "Upload a file" in HTML
    assert "Upload an image" in HTML
    assert "Take a picture" in HTML
    assert 'id="incognito-toggle"' not in controls
    assert "Speak replies" not in controls


def test_context_actions_in_overflow_menu():
    menu = HTML.split('id="chat-actions"', 1)[1].split("</div>", 1)[0]
    for btn in ("regen-btn", "fork-btn", "rename-btn", "export-md-btn",
                "export-json-btn", "compact-btn", "clear-pinned-btn",
                "archived-btn"):
        assert f'id="{btn}"' in menu, btn


def test_no_emoji_icons():
    emoji = [c for c in HTML if ord(c) >= 0x1F300]
    assert emoji == []


def test_single_file_security_contract():
    assert HTML.count("<script") == 1
    for banned in ("innerHTML", "localStorage", "sessionStorage",
                   "document.write", "prompt("):
        assert banned not in HTML, banned
