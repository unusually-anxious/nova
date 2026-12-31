"""Phase 3 job store: CRUD, state machine, claim race, recovery, export."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path

import pytest

from nova.coding.jobs import (
    CHECKPOINT_MAX_BYTES,
    STATES,
    TERMINAL_STATES,
    TRANSITIONS,
    InvalidTransition,
    JobError,
    JobNotFound,
    JobStore,
)


@pytest.fixture()
def store(tmp_path: Path):
    with JobStore(tmp_path / "jobs.db") as job_store:
        yield job_store


def make_job(store: JobStore, task: str = "fix the bug", **kwargs):
    return store.create_job(task, "/tmp/workspace", **kwargs)


def drive(store: JobStore, job_id: str, *states: str):
    job = None
    for state in states:
        job = store.transition(job_id, state)
    return job


# -- creation / CRUD -------------------------------------------------------


def test_create_defaults_and_get(store):
    job = make_job(store)
    assert job.state == "queued"
    assert job.project_id is None
    assert job.autonomy_level == 3  # Kai loosening default
    assert job.trusted is False
    assert job.budget == {}
    assert job.checkpoint == {}
    assert job.result is None
    assert job.error is None
    assert job.cancel_requested is False
    assert job.created_at and job.created_at == job.updated_at
    assert job.started_at is None and job.finished_at is None
    assert store.get(job.id) == job


def test_create_with_all_fields_and_to_dict(store, tmp_path):
    job = store.create_job(
        "add tests",
        tmp_path / "repo",  # PathLike workspace_root
        project_id="proj-1",
        autonomy_level=4,
        trusted=True,
        budget={"max_tokens": 1000, "nested": {"usd": 1.5}},
        checkpoint={"step": 1},
    )
    assert job.workspace_root == str(tmp_path / "repo")
    data = job.to_dict()
    assert data["project_id"] == "proj-1"
    assert data["autonomy_level"] == 4
    assert data["trusted"] is True
    assert data["budget"] == {"max_tokens": 1000, "nested": {"usd": 1.5}}
    assert data["checkpoint"] == {"step": 1}
    json.dumps(data)  # serializable
    data["budget"]["nested"]["usd"] = 99  # deep copy: job unaffected
    assert job.budget["nested"]["usd"] == 1.5


def test_create_detaches_caller_dicts(store):
    budget = {"tokens": 10}
    checkpoint = {"step": 1}
    job = make_job(store, budget=budget, checkpoint=checkpoint)
    budget["tokens"] = 999
    checkpoint["step"] = 999
    fetched = store.get(job.id)
    assert fetched.budget == {"tokens": 10}
    assert fetched.checkpoint == {"step": 1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": ""},
        {"task": "   "},
        {"task": None},
        {"workspace_root": ""},
        {"workspace_root": "  "},
        {"workspace_root": None},
        {"autonomy_level": -1},
        {"autonomy_level": 5},
        {"autonomy_level": 2.5},
        {"autonomy_level": True},
        {"project_id": ""},
        {"budget": [1, 2]},
        {"budget": {"bad": object()}},
        {"checkpoint": "nope"},
        {"checkpoint": {"bad": {1, 2}}},
    ],
)
def test_create_validation(store, kwargs):
    kwargs.setdefault("task", "task")
    kwargs.setdefault("workspace_root", "/tmp/ws")
    with pytest.raises(JobError):
        store.create_job(**kwargs)


def test_autonomy_bounds_accepted(store):
    assert make_job(store, autonomy_level=0).autonomy_level == 0
    assert make_job(store, autonomy_level=4).autonomy_level == 4


def test_get_missing_raises(store):
    with pytest.raises(JobNotFound):
        store.get("does-not-exist")
    with pytest.raises(JobError):
        store.get("")


def test_list_newest_first_filter_and_limit(store):
    first = make_job(store, "one")
    second = make_job(store, "two")
    third = make_job(store, "three")
    drive(store, second.id, "understanding")

    assert [j.id for j in store.list_jobs()] == [third.id, second.id, first.id]
    assert [j.id for j in store.list_jobs(state="queued")] == [third.id, first.id]
    assert [j.id for j in store.list_jobs(state="understanding")] == [second.id]
    assert store.list_jobs(state="done") == []
    assert [j.id for j in store.list_jobs(limit=2)] == [third.id, second.id]
    with pytest.raises(JobError):
        store.list_jobs(state="bogus")
    with pytest.raises(JobError):
        store.list_jobs(limit=0)


# -- transitions -----------------------------------------------------------


def test_happy_path_lifecycle_and_timestamps(store):
    job = make_job(store)
    job = drive(
        store,
        job.id,
        "understanding",
        "planning",
        "implementing",
        "testing",
        "debugging",
        "implementing",
        "testing",
        "reporting",
    )
    assert job.started_at is not None
    assert job.finished_at is None
    started_at = job.started_at
    job = store.transition(
        job.id, "done", result={"summary": "shipped"}, checkpoint={"step": "end"}
    )
    assert job.state == "done"
    assert job.result == {"summary": "shipped"}
    assert job.checkpoint == {"step": "end"}
    assert job.started_at == started_at  # not restamped
    assert job.finished_at is not None
    assert job.updated_at >= job.created_at


def test_transition_keeps_unset_fields_and_sets_error(store):
    job = make_job(store, checkpoint={"step": 1})
    job = drive(store, job.id, "understanding", "planning")
    assert job.checkpoint == {"step": 1}
    job = store.transition(job.id, "failed", error="model exploded")
    assert job.error == "model exploded"
    assert job.finished_at is not None
    assert job.checkpoint == {"step": 1}


@pytest.mark.parametrize(
    "path,bad",
    [
        ([], "planning"),
        ([], "implementing"),
        ([], "done"),
        ([], "queued"),  # no self-transition
        (["understanding"], "testing"),
        (["understanding", "planning"], "testing"),
        (["understanding", "planning", "implementing"], "done"),
        (["understanding", "planning", "implementing", "testing"], "done"),
        (["understanding", "awaiting_approval"], "understanding"),
        (["understanding", "awaiting_approval"], "reporting"),
        (["escalated"], "implementing"),
        (["escalated"], "understanding"),
    ],
)
def test_invalid_transitions(store, path, bad):
    job = make_job(store)
    drive(store, job.id, *path)
    with pytest.raises(InvalidTransition):
        store.transition(job.id, bad)
    # state unchanged after a rejected transition
    assert store.get(job.id).state == (path[-1] if path else "queued")


@pytest.mark.parametrize("terminal", sorted(TERMINAL_STATES))
def test_terminal_states_have_no_outgoing(store, terminal):
    assert TRANSITIONS[terminal] == frozenset()
    job = make_job(store)
    if terminal == "done":
        drive(
            store,
            job.id,
            "understanding",
            "planning",
            "implementing",
            "testing",
            "reporting",
            "done",
        )
    elif terminal == "failed":
        drive(store, job.id, "failed")
    else:
        drive(store, job.id, "cancelled")
    for target in STATES:
        with pytest.raises(InvalidTransition):
            store.transition(job.id, target)


def test_transition_unknown_state_and_missing_job(store):
    job = make_job(store)
    with pytest.raises(JobError):
        store.transition(job.id, "exploded")
    with pytest.raises(JobNotFound):
        store.transition("missing", "understanding")


def test_awaiting_approval_and_escalated_exits(store):
    job = make_job(store)
    drive(store, job.id, "understanding", "planning", "implementing")
    job = store.transition(job.id, "awaiting_approval")
    job = store.transition(job.id, "implementing")  # approved: resume
    job = store.transition(job.id, "escalated")
    job = store.transition(job.id, "queued")  # human re-queues
    assert job.state == "queued"
    assert job.finished_at is None
    assert job.started_at is not None  # original start retained
    claimed = store.claim_next()
    assert claimed is not None and claimed.id == job.id


def test_transitions_table_is_complete_and_consistent():
    assert set(TRANSITIONS) == set(STATES)
    for source, targets in TRANSITIONS.items():
        assert targets <= set(STATES), source
        assert source not in targets  # no self loops


# -- checkpoint ------------------------------------------------------------


def test_checkpoint_merge_and_replace(store):
    job = make_job(store, checkpoint={"step": 1, "plan": ["a"]})
    job = store.update_checkpoint(job.id, {"step": 2, "file": "x.py"})
    assert job.checkpoint == {"step": 2, "plan": ["a"], "file": "x.py"}
    job = store.update_checkpoint(job.id, {"only": True}, merge=False)
    assert job.checkpoint == {"only": True}
    assert store.get(job.id).checkpoint == {"only": True}
    with pytest.raises(JobNotFound):
        store.update_checkpoint("missing", {"a": 1})
    with pytest.raises(JobError):
        store.update_checkpoint(job.id, "not-a-dict")


def test_checkpoint_size_cap(store):
    job = make_job(store)
    with pytest.raises(JobError):
        store.update_checkpoint(
            job.id, {"blob": "x" * (CHECKPOINT_MAX_BYTES + 1)}, merge=False
        )
    assert store.get(job.id).checkpoint == {}  # unchanged
    with pytest.raises(JobError):
        make_job(store, checkpoint={"blob": "x" * (CHECKPOINT_MAX_BYTES + 1)})
    # Merge that grows past the cap is also rejected.
    store.update_checkpoint(job.id, {"blob": "x" * (CHECKPOINT_MAX_BYTES - 100)})
    with pytest.raises(JobError):
        store.update_checkpoint(job.id, {"more": "y" * 1000})


def test_checkpoint_final_on_terminal(store):
    job = make_job(store)
    drive(store, job.id, "cancelled")
    with pytest.raises(InvalidTransition):
        store.update_checkpoint(job.id, {"late": True})


# -- cancellation ----------------------------------------------------------


def test_cancel_queued_is_immediate(store):
    job = make_job(store)
    cancelled = store.request_cancel(job.id)
    assert cancelled.state == "cancelled"
    assert cancelled.cancel_requested is True
    assert cancelled.finished_at is not None
    assert store.is_cancel_requested(job.id) is True
    assert store.claim_next() is None  # never handed out


def test_cancel_running_sets_flag_only(store):
    job = make_job(store)
    drive(store, job.id, "understanding", "planning", "implementing")
    assert store.is_cancel_requested(job.id) is False
    flagged = store.request_cancel(job.id)
    assert flagged.state == "implementing"  # worker winds down itself
    assert flagged.cancel_requested is True
    assert store.is_cancel_requested(job.id) is True
    again = store.request_cancel(job.id)  # idempotent
    assert again.state == "implementing" and again.cancel_requested is True
    done = store.transition(job.id, "cancelled")
    assert done.finished_at is not None


def test_cancel_terminal_is_noop_and_missing_raises(store):
    job = make_job(store)
    store.transition(job.id, "failed", error="boom")
    result = store.request_cancel(job.id)
    assert result.state == "failed"
    assert result.cancel_requested is False
    with pytest.raises(JobNotFound):
        store.request_cancel("missing")
    with pytest.raises(JobNotFound):
        store.is_cancel_requested("missing")


# -- claim -----------------------------------------------------------------


def test_claim_next_oldest_first_and_empty(store):
    assert store.claim_next() is None
    first = make_job(store, "first")
    second = make_job(store, "second")
    claimed = store.claim_next()
    assert claimed is not None
    assert claimed.id == first.id
    assert claimed.state == "understanding"
    assert claimed.started_at is not None
    claimed = store.claim_next()
    assert claimed is not None and claimed.id == second.id
    assert store.claim_next() is None


def test_claim_concurrency_exactly_one_winner(tmp_path):
    path = tmp_path / "jobs.db"
    with JobStore(path) as setup:
        job = make_job(setup)
    claimants = 8
    barrier = threading.Barrier(claimants)
    results: list = []
    errors: list = []

    def claim():
        try:
            with JobStore(path) as own_store:  # separate connection each
                barrier.wait(timeout=10)
                results.append(own_store.claim_next())
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=claim) for _ in range(claimants)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    winners = [result for result in results if result is not None]
    assert len(results) == claimants
    assert len(winners) == 1
    assert winners[0].id == job.id
    assert winners[0].state == "understanding"


def test_claim_concurrency_shared_store(tmp_path):
    with JobStore(tmp_path / "jobs.db") as shared:
        jobs = [make_job(shared, f"job {i}") for i in range(5)]
        claimed: list = []
        lock = threading.Lock()

        def claim():
            result = shared.claim_next()
            with lock:
                claimed.append(result)

        threads = [threading.Thread(target=claim) for _ in range(10)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        winners = [c for c in claimed if c is not None]
        assert {c.id for c in winners} == {j.id for j in jobs}


# -- persistence / recovery ------------------------------------------------


def test_persistence_across_reopen(tmp_path):
    path = tmp_path / "nested" / "jobs.db"
    with JobStore(path) as first:
        job = make_job(
            first,
            project_id="p1",
            budget={"tokens": 5},
            checkpoint={"step": 3},
        )
        drive(first, job.id, "understanding", "planning")
        first.record_event(job.id, "note", {"text": "halfway"})
    with JobStore(path) as second:
        reopened = second.get(job.id)
        assert reopened.state == "planning"
        assert reopened.project_id == "p1"
        assert reopened.budget == {"tokens": 5}
        assert reopened.checkpoint == {"step": 3}
        assert reopened.started_at is not None
        kinds = [event["kind"] for event in second.events(job.id)]
        assert kinds == ["created", "transition", "transition", "note"]


def test_db_file_permissions_0600(tmp_path):
    path = tmp_path / "jobs.db"
    with JobStore(path) as job_store:
        make_job(job_store)
        mode = stat.S_IMODE(os.stat(path).st_mode)
        assert mode == 0o600


def test_recover_interrupted(store):
    queued = make_job(store, "queued")
    working = make_job(store, "working")
    drive(store, working.id, "understanding", "planning", "implementing")
    testing = make_job(store, "testing")
    drive(
        store, testing.id, "understanding", "planning", "implementing", "testing"
    )
    parked = make_job(store, "parked")
    drive(store, parked.id, "understanding", "awaiting_approval")
    escalated = make_job(store, "escalated")
    drive(store, escalated.id, "escalated")
    finished = make_job(store, "finished")
    drive(store, finished.id, "cancelled")

    recovered = store.recover_interrupted()
    assert [j.id for j in recovered] == [working.id, testing.id]  # oldest first
    # Read-only: states untouched, repeatable.
    assert store.get(working.id).state == "implementing"
    assert [j.id for j in store.recover_interrupted()] == [
        working.id,
        testing.id,
    ]
    assert queued.state == "queued"


def test_close_and_context_manager(tmp_path):
    job_store = JobStore(tmp_path / "jobs.db")
    job = make_job(job_store)
    job_store.close()
    job_store.close()  # idempotent
    with pytest.raises(JobError):
        job_store.get(job.id)
    with JobStore(tmp_path / "jobs.db") as reopened:
        assert reopened.get(job.id).id == job.id
    with pytest.raises(JobError):
        reopened.list_jobs()


# -- events ----------------------------------------------------------------


def test_events_order_and_detail_forms(store):
    job = make_job(store)
    first_id = store.record_event(job.id, "progress", {"pct": 10})
    second_id = store.record_event(job.id, "log", "compiling")
    third_id = store.record_event(job.id, "progress", {"pct": 90})
    assert first_id < second_id < third_id

    events = store.events(job.id)
    assert [e["id"] for e in events] == sorted(e["id"] for e in events)
    kinds = [e["kind"] for e in events]
    assert kinds == ["created", "progress", "log", "progress"]
    assert events[1]["detail"] == {"pct": 10}
    assert events[2]["detail"] == "compiling"
    assert events[3]["detail"] == {"pct": 90}
    assert all(e["job_id"] == job.id and e["created_at"] for e in events)
    assert [e["kind"] for e in store.events(job.id, limit=2)] == [
        "created",
        "progress",
    ]


def test_events_record_transitions_claim_and_cancel(store):
    job = make_job(store)
    claimed = store.claim_next()
    assert claimed is not None and claimed.id == job.id
    store.transition(job.id, "planning")
    store.request_cancel(job.id)
    events = store.events(job.id)
    assert [e["kind"] for e in events] == [
        "created",
        "claimed",
        "transition",
        "cancel_requested",
    ]
    assert events[1]["detail"]["from"] == "queued"
    assert events[1]["detail"]["to"] == "understanding"
    assert events[2]["detail"] == {"from": "understanding", "to": "planning"}


def test_record_event_validation(store):
    job = make_job(store)
    with pytest.raises(JobNotFound):
        store.record_event("missing", "progress", {})
    with pytest.raises(JobNotFound):
        store.events("missing")
    with pytest.raises(JobError):
        store.record_event(job.id, "", {})
    with pytest.raises(JobError):
        store.record_event(job.id, "progress", 42)
    with pytest.raises(JobError):
        store.record_event(job.id, "progress", {"bad": object()})


# -- export bundle ---------------------------------------------------------


def test_export_bundle_redacts_secrets(store, tmp_path):
    job = make_job(
        store,
        budget={"max_tokens": 10, "api_key": "sk-live-123"},
        checkpoint={
            "step": 2,
            "model": {"API_KEY": "sk-abc", "name": "nova"},
            "history": [{"refresh_token": "tok-1"}, {"note": "ok"}],
            "db_password": "hunter2",
            "client_secret": "shh",
        },
    )
    store.record_event(
        job.id, "tool", {"authorization_token": "Bearer xyz", "tool": "grep"}
    )
    dest = tmp_path / "bundle"
    returned = store.export_bundle(job.id, dest)
    assert returned == dest

    job_data = json.loads((dest / "job.json").read_text(encoding="utf-8"))
    events_data = json.loads((dest / "events.json").read_text(encoding="utf-8"))
    assert job_data["id"] == job.id
    assert job_data["budget"] == {"max_tokens": 10, "api_key": "[REDACTED]"}
    assert job_data["checkpoint"]["step"] == 2
    assert job_data["checkpoint"]["model"] == {
        "API_KEY": "[REDACTED]",
        "name": "nova",
    }
    assert job_data["checkpoint"]["history"] == [
        {"refresh_token": "[REDACTED]"},
        {"note": "ok"},
    ]
    assert job_data["checkpoint"]["db_password"] == "[REDACTED]"
    assert job_data["checkpoint"]["client_secret"] == "[REDACTED]"
    tool_event = [e for e in events_data if e["kind"] == "tool"][0]
    assert tool_event["detail"] == {
        "authorization_token": "[REDACTED]",
        "tool": "grep",
    }
    blob = (dest / "job.json").read_text() + (dest / "events.json").read_text()
    for secret in ("sk-live-123", "sk-abc", "tok-1", "hunter2", "shh", "xyz"):
        assert secret not in blob
    # Stored job is untouched by export redaction.
    assert store.get(job.id).checkpoint["db_password"] == "hunter2"


def test_export_bundle_missing_job(store, tmp_path):
    with pytest.raises(JobNotFound):
        store.export_bundle("missing", tmp_path / "bundle")
