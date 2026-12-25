"""Shared fixtures: isolated temp workspace per test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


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
