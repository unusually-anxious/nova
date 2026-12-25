"""Shared fixtures: isolated temp workspace per test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Dashboard test hosts (testserver/testclient) are only trusted when this
# flag is set; production imports of nova.dashboard must not accept them.
# Set at conftest import time, before any test module imports the app.
os.environ.setdefault("NOVA_ALLOW_TEST_HOSTS", "1")


@pytest.fixture(autouse=True)
def _isolate_coding_state(tmp_path_factory, monkeypatch: pytest.MonkeyPatch):
    """Keep coding-workspace state out of the real ~/.local/state.

    ``default_state_dir()`` hashes the workspace path under
    ``NOVA_CODING_STATE_ROOT``/``XDG_STATE_HOME``; pytest tmp paths are
    reused across runs, so without isolation backups/state from a
    previous run contaminate later runs (verified CI/local flake).
    """
    # Sibling of tmp_path (not inside it): some tests use tmp_path
    # itself as a workspace and assert its exact contents.
    base = tmp_path_factory.mktemp("nova-state")
    state = base / "coding-state"
    xdg = base / "xdg-state"
    state.mkdir(parents=True, exist_ok=True)
    xdg.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NOVA_CODING_STATE_ROOT", str(state))
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg))


@pytest.fixture()
def tmp_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the test inside an isolated directory with its own config/ and data/."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NOVA_API_KEY", raising=False)
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    return tmp_path


@pytest.fixture()
def secrets_file(tmp_ws: Path) -> Path:
    return tmp_ws / "config" / "secrets.json"


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOVA_API_KEY", raising=False)
    monkeypatch.setattr(os, "getenv", os.environ.get)
