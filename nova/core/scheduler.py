"""Wall-clock reminders and the daily briefing.

Repeating reminders advance `due_at` based on the previous due time (not the
firing time), so a late firing never re-fires in a tight loop. New reminders
must carry an offset-aware `due_at` and are stored normalized to UTC.

Legacy rows are handled defensively in `due_reminders`: a naive legacy
timestamp is interpreted as UTC, an invalid repeat interval fires once and
stops repeating, and an unparseable row is quarantined (cancelled) instead
of blocking the queue forever. Firing is claimed with a conditional UPDATE
on the row's previous `due_at`/`status`, so concurrent callers cannot
double-fire the same reminder.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
import uuid

from nova.db import Database

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 1000
MIN_REPEAT_SECONDS = 60.0
MAX_REPEAT_SECONDS = 10 * 365.25 * 24 * 3600  # ~10 years; guards timedelta overflow


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _parse(ts: str) -> _dt.datetime:
    if not isinstance(ts, str):
        raise ValueError("timestamp must be an ISO-8601 string")
    text = ts.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    return _dt.datetime.fromisoformat(text)


def _parse_legacy(ts: object) -> _dt.datetime | None:
    """Parse a stored timestamp; naive legacy values are treated as UTC."""
    try:
        parsed = _parse(ts)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed.astimezone(_dt.timezone.utc)


def _valid_repeat(value: object) -> float | None:
    """Return the interval if it is a usable repeat, else None."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    interval = float(value)
    if not math.isfinite(interval):
        return None
    if interval < MIN_REPEAT_SECONDS or interval > MAX_REPEAT_SECONDS:
        return None
    return interval


class Scheduler:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add_reminder(
        self, message: str, due_at: str, repeat_seconds: float | None = None,
    ) -> dict:
        if not isinstance(message, str):
            raise ValueError("reminder message must be a string")
        message = message.strip()
        if not message:
            raise ValueError("reminder message must not be empty")
        if len(message) > MAX_MESSAGE_LENGTH:
            raise ValueError(
                f"reminder message must be at most {MAX_MESSAGE_LENGTH} characters"
            )
        try:
            due = _parse(due_at)
        except ValueError as exc:
            raise ValueError(f"invalid due_at timestamp: {due_at!r}") from exc
        if due.tzinfo is None or due.utcoffset() is None:
            raise ValueError("due_at must be offset-aware (include a timezone offset)")
        due = due.astimezone(_dt.timezone.utc)
        if repeat_seconds is not None and _valid_repeat(repeat_seconds) is None:
            raise ValueError(
                "repeat_seconds must be a finite number >= "
                f"{MIN_REPEAT_SECONDS:g} (or None)"
            )
        stored_due = due.isoformat()
        rid = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO reminders(id, message, due_at, repeat_seconds, status, created_at) "
            "VALUES(?,?,?,?, 'scheduled', ?)",
            (rid, message, stored_due, repeat_seconds, _now()),
        )
        return {"reminder_id": rid, "due_at": stored_due}

    def cancel(self, reminder_id: str) -> bool:
        """Cancel a still-scheduled reminder; True iff a row was cancelled."""
        if not isinstance(reminder_id, str) or not reminder_id:
            return False
        cursor = self.db.execute(
            "UPDATE reminders SET status = 'cancelled' "
            "WHERE id = ? AND status = 'scheduled'",
            (reminder_id,),
        )
        return cursor.rowcount == 1

    def _scheduled_rows(self) -> list[tuple[_dt.datetime | None, dict]]:
        rows = self.db.query(
            "SELECT * FROM reminders WHERE status = 'scheduled'"
        )
        parsed = [(_parse_legacy(row["due_at"]), row) for row in rows]
        # Parseable rows first in due order; unparseable (poison) rows last.
        parsed.sort(key=lambda pair: (pair[0] is None, pair[0] or _dt.datetime.max.replace(tzinfo=_dt.timezone.utc), str(pair[1]["id"])))
        return parsed

    def due_reminders(self, moment: _dt.datetime | None = None) -> list[dict]:
        """Fire everything due; repeating ones advance by their interval.

        Safe to call periodically and concurrently: each firing is claimed
        by a conditional UPDATE, and poison legacy rows are quarantined
        rather than raising.
        """
        if moment is None:
            now = _dt.datetime.now(_dt.timezone.utc)
        elif moment.tzinfo is None or moment.utcoffset() is None:
            # An injectable naive moment is interpreted as UTC (unlike
            # add_reminder input, which must be explicit).
            now = moment.replace(tzinfo=_dt.timezone.utc)
        else:
            now = moment.astimezone(_dt.timezone.utc)
        now_iso = now.isoformat(timespec="seconds")
        fired: list[dict] = []
        for due_dt, row in self._scheduled_rows():
            if due_dt is None:
                # Poison row: quarantine it so it can never block the queue.
                cursor = self.db.execute(
                    "UPDATE reminders SET status = 'cancelled' "
                    "WHERE id = ? AND status = 'scheduled' AND due_at = ?",
                    (row["id"], row["due_at"]),
                )
                if cursor.rowcount == 1:
                    logger.warning(
                        "quarantining reminder %s with unparseable due_at %r",
                        row["id"], row["due_at"],
                    )
                continue
            if due_dt > now:
                continue
            late_by_s = max(0.0, (now - due_dt).total_seconds())
            interval = _valid_repeat(row["repeat_seconds"])
            next_due: _dt.datetime | None = None
            if interval is not None:
                # Arithmetic catch-up: smallest k >= 1 with due + k*interval > now.
                steps = int(late_by_s // interval) + 1
                try:
                    next_due = due_dt + _dt.timedelta(seconds=steps * interval)
                except OverflowError:
                    next_due = None
            if next_due is not None:
                cursor = self.db.execute(
                    "UPDATE reminders SET due_at = ?, last_fired_at = ? "
                    "WHERE id = ? AND status = 'scheduled' AND due_at = ?",
                    (next_due.isoformat(), now_iso,
                     row["id"], row["due_at"]),
                )
                status = "refired"
            else:
                # One-shot, or a legacy row whose repeat interval is invalid:
                # fire once and stop.
                cursor = self.db.execute(
                    "UPDATE reminders SET status = 'fired', last_fired_at = ? "
                    "WHERE id = ? AND status = 'scheduled' AND due_at = ?",
                    (now_iso, row["id"], row["due_at"]),
                )
                status = "fired"
            if cursor.rowcount != 1:
                # Another caller claimed this firing first.
                continue
            fired.append({
                "id": row["id"], "message": row["message"], "status": status,
                "late_by_s": round(late_by_s, 1),
            })
        return fired

    def list_reminders(self) -> list[dict]:
        return [row for _, row in self._scheduled_rows()]

    def overdue(self, grace_seconds: float = 60.0) -> list[dict]:
        if (
            isinstance(grace_seconds, bool)
            or not isinstance(grace_seconds, (int, float))
            or not math.isfinite(float(grace_seconds))
            or grace_seconds < 0
        ):
            raise ValueError("grace_seconds must be a finite number >= 0")
        cutoff = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(
            seconds=float(grace_seconds)
        )
        return [
            row for due_dt, row in self._scheduled_rows()
            if due_dt is not None and due_dt < cutoff
        ]

    def briefing(self, curiosity_question: str | None = None) -> dict:
        goals = self.db.query(
            "SELECT title, status, priority FROM goals "
            "WHERE status IN ('active','planned') "
            "ORDER BY priority DESC, created_at, rowid LIMIT 5"
        )
        pending_ops = self.db.query(
            "SELECT id, tool_name, created_at FROM operations "
            "WHERE state = 'awaiting_approval' ORDER BY created_at, rowid LIMIT 5"
        )
        reviews = self.db.query(
            "SELECT id, tool_name, created_at FROM operations "
            "WHERE state = 'needs_review' ORDER BY created_at, rowid LIMIT 5"
        )
        overdue = self.overdue()
        return {
            "generated_at": _now(),
            "goals": goals,
            "pending_approvals": pending_ops,
            "needs_review": reviews,
            "overdue_reminders": overdue,
            "curiosity_question": curiosity_question,
        }
