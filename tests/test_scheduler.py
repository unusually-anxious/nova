from __future__ import annotations

import datetime as _dt

import pytest

from nova.core.scheduler import Scheduler
from nova.db import Database


@pytest.fixture()
def sched():
    return Scheduler(Database())


def _utc(seconds_from_now: float = 0.0) -> str:
    return (_dt.datetime.now(_dt.timezone.utc) +
            _dt.timedelta(seconds=seconds_from_now)).isoformat(timespec="seconds")


class TestReminders:
    def test_add_and_list(self, sched):
        out = sched.add_reminder("drink tea", _utc(60))
        assert out["reminder_id"]
        assert len(sched.list_reminders()) == 1

    def test_empty_message_rejected(self, sched):
        with pytest.raises(ValueError):
            sched.add_reminder("  ", _utc(60))

    def test_not_due_yet(self, sched):
        sched.add_reminder("future", _utc(3600))
        assert sched.due_reminders() == []

    def test_once_reminder_fires(self, sched):
        sched.add_reminder("past", _utc(-30))
        fired = sched.due_reminders()
        assert len(fired) == 1
        assert fired[0]["status"] == "fired"
        assert fired[0]["late_by_s"] >= 30
        assert sched.list_reminders() == []

    def test_repeat_advances_from_due_not_now(self, sched):
        # A repeating reminder overdue by 90s with a 60s interval catches up
        # two intervals: due_at must land in the future so it never re-fires
        # immediately (the original bug).
        start = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(seconds=90))\
            .replace(microsecond=0)
        sched.add_reminder("loop", start.isoformat(timespec="seconds"), repeat_seconds=60)
        fired = sched.due_reminders()
        assert fired[0]["status"] == "refired"
        row = sched.db.query_one("SELECT * FROM reminders")
        next_due = _dt.datetime.fromisoformat(row["due_at"])
        assert next_due > _dt.datetime.now(_dt.timezone.utc)
        delta = (next_due - start).total_seconds()
        assert delta == pytest.approx(120.0)
        assert sched.due_reminders() == []

    def test_repeat_multi_interval_catchup(self, sched):
        start = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(seconds=250))\
            .replace(microsecond=0)
        sched.add_reminder("fast loop", start.isoformat(timespec="seconds"),
                           repeat_seconds=60)
        sched.due_reminders()
        row = sched.db.query_one("SELECT * FROM reminders")
        next_due = _dt.datetime.fromisoformat(row["due_at"])
        delta = (next_due - start).total_seconds()
        assert delta == pytest.approx(300.0)  # ceil(250/60)=5 intervals

    def test_cancel(self, sched):
        out = sched.add_reminder("later", _utc(60))
        sched.cancel(out["reminder_id"])
        assert sched.list_reminders() == []
        assert sched.due_reminders() == []

    def test_overdue(self, sched):
        sched.add_reminder("old", _utc(-600))
        sched.add_reminder("soon", _utc(60))
        overdue = sched.overdue(grace_seconds=60)
        assert len(overdue) == 1
        assert overdue[0]["message"] == "old"


class TestBriefing:
    def test_aggregates_state(self, sched):
        db = sched.db
        db.execute(
            "INSERT INTO goals(id, title, description, status, priority, created_at,"
            " updated_at) VALUES('g1','Tea project','', 'active', 0.9, '2026','2026')"
        )
        db.execute(
            "INSERT INTO operations(id, intent_id, tool_name, args_json, idempotency_key,"
            " state, risk_class, created_at, updated_at) "
            "VALUES('op1','i','note_write','{}','k1','awaiting_approval','low','2026','2026')"
        )
        sched.add_reminder("overdue thing", _utc(-120))
        brief = sched.briefing(curiosity_question="Explore black teas?")
        assert brief["goals"][0]["title"] == "Tea project"
        assert brief["pending_approvals"][0]["tool_name"] == "note_write"
        assert brief["overdue_reminders"]
        assert brief["curiosity_question"] == "Explore black teas?"
        assert brief["generated_at"]
