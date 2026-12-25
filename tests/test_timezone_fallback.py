"""Termux tzdata crash regression: UTC must resolve without a tz database."""
import datetime as dt
import sys

import pytest

from nova.config import AgentConfig, ConfigError
from nova.timezones import TimezoneUnavailable, is_utc_alias, resolve_timezone


def _no_tzdata(monkeypatch):
    """Simulate Termux: every ZoneInfo lookup fails."""
    import zoneinfo

    def boom(key):
        raise zoneinfo.ZoneInfoNotFoundError(f"No time zone found with key {key!r}")

    monkeypatch.setattr(zoneinfo, "ZoneInfo", boom)


def test_utc_aliases_resolve_without_tzdata(monkeypatch):
    _no_tzdata(monkeypatch)
    for name in ("UTC", "Etc/UTC", "GMT", "Etc/GMT", "Zulu"):
        assert is_utc_alias(name)
        assert resolve_timezone(name) is dt.timezone.utc


def test_config_utc_boots_without_tzdata(monkeypatch):
    _no_tzdata(monkeypatch)
    cfg = AgentConfig(timezone="UTC")
    assert cfg.timezone == "UTC"
    cfg = AgentConfig.from_dict({"timezone": "Etc/UTC"})
    assert cfg.timezone == "Etc/UTC"


def test_non_utc_without_tzdata_actionable_error(monkeypatch):
    _no_tzdata(monkeypatch)
    with pytest.raises(TimezoneUnavailable, match="pip install tzdata"):
        resolve_timezone("America/Chicago")
    with pytest.raises(ConfigError, match="pip install tzdata"):
        AgentConfig(timezone="America/Chicago")


def test_invalid_timezone_rejected():
    with pytest.raises(ConfigError, match="IANA"):
        AgentConfig(timezone="Not/AZone")
    with pytest.raises(ValueError):
        resolve_timezone("Not/AZone")


def test_valid_timezone_resolves():
    tz = resolve_timezone("America/Chicago")
    assert dt.datetime(2026, 7, 1, tzinfo=tz).utcoffset() == dt.timedelta(hours=-5)
    assert AgentConfig(timezone="America/Chicago").timezone == "America/Chicago"


def test_dashboard_config_load_utc(tmp_path, monkeypatch):
    _no_tzdata(monkeypatch)
    cfg_file = tmp_path / "app.json"
    cfg_file.write_text('{"timezone": "UTC"}')
    assert AgentConfig.from_file(cfg_file).timezone == "UTC"
