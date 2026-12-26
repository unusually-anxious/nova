"""UI polish round 2: WCAG AA, performance, micro-interactions.

Static contracts on the single-file frontend plus measured contrast
ratios computed from the shipped palette (WCAG 2.1 relative luminance).
"""

from __future__ import annotations

import re
from pathlib import Path

import nova.dashboard as dashboard_module

HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")

PALETTE = {
    "bg": "#090D16", "sidebar": "#111827", "surface": "#151C2C",
    "elevated": "#1C2638", "accent": "#6EA8FE", "accent_ink": "#0A1428",
    "text": "#F1F5F9", "dim": "#94A3B8", "line": "#263247",
    "line_strong": "#526C96", "ok": "#34D399", "warn": "#FBBF24",
    "bad": "#F87171", "hover": "#22304A",
}


def _lum(hex_color: str) -> float:
    channels = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
              for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _ratio(fg: str, bg: str) -> float:
    hi, lo = sorted((_lum(PALETTE[fg]), _lum(PALETTE[bg])), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class TestContrastAA:
    def test_text_combos_meet_aa_normal_text(self):
        combos = [
            ("text", "bg"), ("text", "sidebar"), ("text", "surface"),
            ("text", "elevated"), ("text", "hover"),
            ("dim", "bg"), ("dim", "sidebar"), ("dim", "surface"),
            ("dim", "elevated"), ("dim", "hover"),
            ("accent", "bg"), ("accent", "surface"), ("accent", "elevated"),
            ("accent_ink", "accent"),
            ("ok", "surface"), ("warn", "surface"), ("bad", "surface"),
            ("bad", "elevated"),
        ]
        for fg, bg in combos:
            assert _ratio(fg, bg) >= 4.5, (fg, bg, _ratio(fg, bg))

    def test_control_boundary_meets_non_text_contrast(self):
        # WCAG 1.4.11: 3:1 for UI component boundaries.
        assert _ratio("line_strong", "bg") >= 3.0
        assert _ratio("line_strong", "surface") >= 3.0
        assert "--line-strong: #526C96" in HTML
        assert "border: 1px solid var(--line-strong)" in HTML


class TestAccessibility:
    def test_landmarks_and_skip_link(self):
        assert 'class="skip-link" href="#main-scroll"' in HTML
        assert 'id="main-scroll" tabindex="-1"' in HTML
        assert 'aria-label="Primary"' in HTML
        assert 'aria-label="Sections"' in HTML

    def test_live_regions(self):
        assert 'id="toast-region" aria-live="polite"' in HTML
        assert 'id="agent-status" role="status" aria-live="polite"' in HTML
        assert 'aria-relevant="additions"' in HTML
        assert 'role="alert"' in HTML  # error toasts / login errors

    def test_focus_management(self):
        assert "trapTab" in HTML
        assert "stepupReturnFocus" in HTML
        assert 'aria-expanded="false"' in HTML
        assert "aria-current" in HTML
        assert "focus-visible" in HTML
        assert "forced-colors" in HTML

    def test_labels_and_touch_targets(self):
        for label in ('aria-label="Search memories"',
                      'aria-label="Goal title"',
                      'aria-label="Autonomy level"',
                      'aria-label="Reminder message"',
                      'aria-pressed="false"'):
            assert label in HTML, label
        assert "min-height: 42px" in HTML
        assert "width: 44px; height: 44px" in HTML  # composer icon buttons
        assert "@media (hover: none)" in HTML  # actions visible on touch

    def test_keyboard_shortcuts_documented(self):
        assert "Ctrl/⌘+K new chat" in HTML
        assert 'e.key === "/"' in HTML
        assert 'aria-keyshortcuts="Enter"' in HTML

    def test_file_inputs_keyboard_reachable(self):
        assert "sr-only-file" in HTML
        assert 'accept=".zip" class="hidden"' not in HTML


class TestPerformance:
    def test_debounce_and_raf(self):
        assert "function debounce" in HTML
        assert "debounce(loadMemories, 250)" in HTML
        assert "debounce(loadDevLessons, 250)" in HTML
        assert "debounce(runFileSearch, 350)" in HTML
        assert "rafThrottle(updateScrollButton)" in HTML
        assert "{ passive: true }" in HTML

    def test_incremental_and_lazy_rendering(self):
        assert "function renderIncremental" in HTML
        assert "requestIdleCallback" in HTML
        assert "content-visibility: auto" in HTML
        assert "const tabLoaders" in HTML  # lazy per-tab data loading
        assert "document.createDocumentFragment()" in HTML

    def test_polling_guards(self):
        assert "devPollBusy" in HTML
        assert "document.hidden" in HTML
        assert "overviewAt" in HTML  # overview re-render cache

    def test_race_guards(self):
        assert "memSeq" in HTML


class TestFeedbackAndSecurity:
    def test_skeletons_toasts_empty_states(self):
        assert "function skeletonInto" in HTML
        assert "aria-busy" in HTML
        assert "function withLoading" in HTML
        assert "is-loading" in HTML
        assert "empty-state" in HTML
        assert "lastToast" in HTML  # toast dedupe

    def test_security_properties_preserved(self):
        for forbidden in ("innerHTML", "localStorage", "sessionStorage",
                          "document.write", "prompt("):
            assert forbidden not in HTML, forbidden
        assert "textContent" in HTML
        # CSP hash still computed from the inline script server-side.
        match = re.search(r"<script>(.*?)</script>", HTML, re.S)
        assert match
        import base64
        import hashlib
        digest = hashlib.sha256(match.group(1).encode()).digest()
        expected = "'sha256-" + base64.b64encode(digest).decode() + "'"
        assert expected in dashboard_module._csp_header()
