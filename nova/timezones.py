"""Timezone resolution that works without a system tz database.

Termux (and some Windows/minimal installs) ship Python without tzdata, so
``ZoneInfo("UTC")`` raises ``ZoneInfoNotFoundError`` and NOVA refused to
start. UTC aliases never need a database: they map to
``datetime.timezone.utc`` directly. Other IANA names genuinely need tzdata;
when it is missing we raise an actionable error instead of silently using
the wrong timezone (reminders/quiet-hours/budget days would shift).
"""

from __future__ import annotations

import datetime as _dt

UTC_ALIASES = frozenset({
    "UTC", "Etc/UTC", "Etc/Universal", "Universal", "GMT", "Etc/GMT",
    "GMT0", "Etc/GMT0", "Greenwich", "Etc/Greenwich", "Zulu", "Etc/Zulu",
})


class TimezoneUnavailable(ValueError):
    """IANA name is plausible but no tz database is available."""


_UTC_ALIASES_LOWER = frozenset(a.lower() for a in UTC_ALIASES)


def is_utc_alias(name: object) -> bool:
    return isinstance(name, str) and name.strip().lower() in _UTC_ALIASES_LOWER


def resolve_timezone(name: str) -> _dt.tzinfo:
    """Return tzinfo for *name*; UTC aliases need no tzdata.

    Raises TimezoneUnavailable (actionable) for other names when the tz
    database is missing, and ValueError for invalid names.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"timezone must be an IANA name, got {name!r}")
    cleaned = name.strip()
    if cleaned.lower() in _UTC_ALIASES_LOWER:
        return _dt.timezone.utc
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    except ImportError as exc:  # pragma: no cover - zoneinfo stdlib >=3.9
        raise TimezoneUnavailable(
            f"timezone {cleaned!r} needs the tzdata package: "
            "pip install tzdata (or set timezone to \"UTC\")") from exc
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        # Distinguish "no database at all" (Termux) from a typo: if even a
        # well-known zone cannot load, the database is missing.
        try:
            ZoneInfo("America/New_York")
            database_present = True
        except Exception:  # noqa: BLE001
            database_present = False
        if not database_present:
            raise TimezoneUnavailable(
                f"timezone {cleaned!r} cannot be loaded: no tz database "
                "found on this system. Install it with: pip install tzdata "
                "(Termux: pip install tzdata), or set timezone to \"UTC\" "
                "in config/app.json") from exc
        raise ValueError(
            f"timezone must be an IANA name, got {cleaned!r}") from exc
