"""Wall-clock reminders and the daily briefing.

Repeating reminders advance `due_at` based on the previous due time (not the
firing time), so a late firing never re-fires in a tight loop.
"""

from __future__ import annotations

import datetime as _dt
import uuid

from nova.db import Database


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _parse(ts: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


class Scheduler:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add_reminder(
        self, message: str, due_at: str, repeat_seconds: float | None = None,
    ) -> dict:
        message = message.strip()
        if not message:
            raise ValueError("reminder message must not be empty")
        due = _parse(due_at)
        rid = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO reminders(id, message, due_at, repeat_seconds, status, created_at) "
            "VALUES(?,?,?,?, 'scheduled', ?)",
            (rid, message, due.isoformat(timespec="seconds"), repeat_seconds, _now()),
        )
        return {"reminder_id": rid, "due_at": due.isoformat(timespec="seconds")}

    def cancel(self, reminder_id: str) -> None:
        self.db.execute(
            "UPDATE reminders SET status = 'cancelled' WHERE id = ?", (reminder_id,)
        )

    def due_reminders(self, moment: _dt.datetime | None = None) -> list[dict]:
        """Fire everything due; repeating ones advance by their interval."""
        now = (moment or _dt.datetime.now(_dt.timezone.utc)).astimezone(_dt.timezone.utc)
        due = self.db.query(
            "SELECT * FROM reminders WHERE status = 'scheduled' AND due_at <= ? "
            "ORDER BY due_at",
            (now.isoformat(timespec="seconds"),),
        )
        fired = []
        for row in due:
            due_dt = _parse(row["due_at"])
            late_by_s = max(0.0, (now - due_dt).total_seconds())
            if row["repeat_seconds"]:
                interval = float(row["repeat_seconds"])
                next_due = due_dt
                while next_due <= now:
                    next_due = _dt.datetime.fromtimestamp(
                        next_due.timestamp() + interval, tz=_dt.timezone.utc
                    )
                self.db.execute(
                    "UPDATE reminders SET due_at = ?, last_fired_at = ? WHERE id = ?",
                    (next_due.isoformat(timespec="seconds"), _now(), row["id"]),
                )
                status = "refired"
            else:
                self.db.execute(
                    "UPDATE reminders SET status = 'fired', last_fired_at = ? WHERE id = ?",
                    (_now(), row["id"]),
                )
                status = "fired"
            fired.append({
                "id": row["id"], "message": row["message"], "status": status,
                "late_by_s": round(late_by_s, 1),
            })
        return fired

    def list_reminders(self) -> list[dict]:
        return self.db.query(
            "SELECT * FROM reminders WHERE status = 'scheduled' ORDER BY due_at"
        )

    def overdue(self, grace_seconds: float = 60.0) -> list[dict]:
        cutoff = (_dt.datetime.now(_dt.timezone.utc) -
                  _dt.timedelta(seconds=grace_seconds)).isoformat(timespec="seconds")
        return self.db.query(
            "SELECT * FROM reminders WHERE status = 'scheduled' AND due_at < ? "
            "ORDER BY due_at",
            (cutoff,),
        )

    def briefing(self, curiosity_question: str | None = None) -> dict:
        goals = self.db.query(
            "SELECT title, status, priority FROM goals "
            "WHERE status IN ('active','planned') ORDER BY priority DESC LIMIT 5"
        )
        pending_ops = self.db.query(
            "SELECT id, tool_name, created_at FROM operations "
            "WHERE state = 'awaiting_approval' ORDER BY created_at LIMIT 5"
        )
        reviews = self.db.query(
            "SELECT id, tool_name, created_at FROM operations "
            "WHERE state = 'needs_review' ORDER BY created_at LIMIT 5"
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
