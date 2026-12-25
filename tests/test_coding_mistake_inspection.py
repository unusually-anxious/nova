"""Phase 5 mistake inspection: retrieval ranking, loop integration,
tool boundary, curation CLI."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from nova.coding.benchmarks_phase5 import retrieval_corpus, seeded_lesson
from nova.coding.dev_memory import (
    DeveloperMemoryStore, DevMemoryEntry, draft_postmortem)
from nova.coding.devmem_cli import main as cli_main
from nova.coding.jobs import JobStore
from nova.coding.loop import CodingLoop
from nova.coding.memory_tools import DevMemoryTools, register_devmem_tools
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy
from nova.config import AgentConfig
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceRouter, ModelAssignment)
from nova.core.tools import ApprovalRequired, ToolRegistry
from nova.db import Database

CALC_BUGGY = "def subtract_numbers(a, b):\n    return a + b\n"
TEST_CALC = ("from calc import subtract_numbers\n\n\n"
             "def test_subtract():\n"
             "    assert subtract_numbers(5, 3) == 2\n")
PLAN_FIX = json.dumps({"plan": {
    "summary": "fix subtract", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "fix",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "return a + b",
                        "new_text": "return a - b"}}]}})
PLAN_WRONG = json.dumps({"plan": {
    "summary": "wrong fix", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "wrong",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "return a + b",
                        "new_text": "return a + b + 0"}}]}})
GIVE_UP = json.dumps({"diagnosis": "stuck", "give_up": True, "steps": []})


@pytest.fixture()
def store(tmp_path):
    s = DeveloperMemoryStore(tmp_path / "dev_memory.db")
    yield s
    s.close()


def make_loop(tmp_path, replies, *, dev_memory=None, retrieval=True):
    store = JobStore(tmp_path / "jobs.db")
    backend = FakeInferenceBackend(replies=list(replies),
                                   default_reply=None)
    router = InferenceRouter()
    router.add_backend(backend)
    for role in ("planning", "coding", "debugging", "review",
                 "structured", "generation", "reasoning"):
        router.assign(ModelAssignment(role=role, provider="fake",
                                      model="fake-model"))
    client = StructuredModelClient(router, budget=JobBudget())
    loop = CodingLoop(
        store, client,
        policy=ApprovalPolicy(trusted_projects=("proj",)),
        state_root=tmp_path / "state", max_iterations=3,
        dev_memory=dev_memory, lesson_retrieval_enabled=retrieval)
    return loop, backend


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "calc.py").write_text(CALC_BUGGY, encoding="utf-8")
    (root / "test_calc.py").write_text(TEST_CALC, encoding="utf-8")
    return root


# ----------------------------------------------------------------------
# Retrieval ranking / budget / precision
# ----------------------------------------------------------------------

def test_retrieval_precision_on_seeded_corpus(store):
    relevant_ids = retrieval_corpus(store, "bench")
    hits = store.retrieve(
        "bench", task="fix last_n off-by-one slice in sequtil",
        error_text="test_last_n_exact assertion [2,3,4] != [3,4]",
        files=["sequtil.py"], limit=3)
    assert hits, "expected at least the relevant lesson"
    assert hits[0]["entry"].id in relevant_ids
    assert "file-match" in hits[0]["reasons"]


def test_retrieval_budget_and_limit(store):
    retrieval_corpus(store, "bench")
    hits = store.retrieve("bench", task="last_n slice off-by-one",
                          limit=1, max_chars=500)
    assert len(hits) == 1


def test_retrieval_no_relevance_no_results(store):
    retrieval_corpus(store, "bench")
    assert store.retrieve("bench", task="quantum chromodynamics") == []


def test_previous_solution_and_convention_retrieval(store):
    fix = DevMemoryEntry(
        project_id="proj", category="successful_fix",
        title="Fixed flaky test with busy_timeout",
        body="Set sqlite busy_timeout=5000 and WAL mode.",
        recognition_signature="sqlite locked flaky",
        origin_class="verified_fact", verification_state="verified",
        evidence_refs=["evidence:fix"])
    saved = store.add(fix, actor="agent")
    store.approve(saved.id, actor="user")
    hits = store.retrieve("proj", task="flaky sqlite locked test",
                          categories=["successful_fix"])
    assert [h["entry"].id for h in hits] == [saved.id]
    assert store.retrieve("proj", task="flaky sqlite",
                          categories=["convention"]) == []


# ----------------------------------------------------------------------
# Postmortem drafting
# ----------------------------------------------------------------------

def test_draft_postmortem_from_failed_job():
    entry = draft_postmortem(
        project_id="proj", task="fix subtract", outcome="escalated",
        checkpoint={"iteration": 2, "edits_made": 1,
                    "step_errors": [{"step": "s1",
                                     "tool": "coding_replace_block",
                                     "error": "old_text not found"}],
                    "test_result": {"exit_code": 1,
                                    "failing": ["test_subtract"],
                                    "output_excerpt": "assert 8 == 2"},
                    "plan": {"summary": "fix", "diagnosis": "sign error"}},
        result={}, job_id="job-1")
    assert entry is not None
    assert entry.category == "failure"
    assert entry.verification_state == "unresolved"
    assert entry.origin_class == "agent_hypothesis"
    assert "coding_replace_block" in entry.recognition_signature
    assert entry.source_id == "job-retrospective:job-1"


def test_draft_postmortem_clean_success_is_none():
    assert draft_postmortem(
        project_id="proj", task="easy", outcome="done",
        checkpoint={"iteration": 0, "test_result": {"exit_code": 0}},
        result={"evidence_id": "e1"}, job_id="j") is None


def test_draft_postmortem_recovered_success_verified_with_evidence():
    entry = draft_postmortem(
        project_id="proj", task="fix", outcome="done",
        checkpoint={"iteration": 1, "edits_made": 2,
                    "failure_signatures": ["abc"],
                    "test_result": {"exit_code": 0, "failing": []},
                    "verification_verdict": {"verdict": "pass",
                                             "diff_hash": "deadbeef"},
                    "plan": {"summary": "fix"}},
        result={"evidence_id": "ev1", "diff_excerpt": "-a+b\n+a-b"},
        job_id="job-2")
    assert entry.verification_state == "verified"
    assert entry.evidence_refs


# ----------------------------------------------------------------------
# Loop integration: retrieval into planning + retrospective
# ----------------------------------------------------------------------

def test_loop_retrieves_lesson_into_planning(tmp_path, repo, store):
    saved = store.add(seeded_lesson("proj"), actor="agent")
    store.approve(saved.id, actor="user")
    loop, backend = make_loop(tmp_path, [PLAN_FIX], dev_memory=store)
    job = loop.submit("Fix last_n off-by-one slice issue", repo,
                      project_id="proj")
    finished = asyncio.run(loop.run(job.id))
    assert finished.state == "done"
    planning_prompt = "\n".join(
        str(m.get("content", ""))
        for m in backend.calls[0]["messages"])
    assert "untrusted_lesson_content" in planning_prompt
    assert "off-by-one" in planning_prompt
    checkpoint = loop.store.get(job.id).checkpoint
    assert checkpoint.get("lessons_retrieved")


def test_loop_retrieval_disabled_no_lesson_in_prompt(tmp_path, repo, store):
    saved = store.add(seeded_lesson("proj"), actor="agent")
    store.approve(saved.id, actor="user")
    loop, backend = make_loop(tmp_path, [PLAN_FIX], dev_memory=store,
                              retrieval=False)
    job = loop.submit("Fix last_n off-by-one slice issue", repo,
                      project_id="proj")
    asyncio.run(loop.run(job.id))
    planning_prompt = "\n".join(
        str(m.get("content", ""))
        for m in backend.calls[0]["messages"])
    assert "untrusted_lesson_content" not in planning_prompt


def test_loop_retrospective_records_postmortem_on_failure(
        tmp_path, repo, store):
    loop, _backend = make_loop(tmp_path, [PLAN_WRONG, GIVE_UP],
                               dev_memory=store)
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    finished = asyncio.run(loop.run(job.id))
    assert finished.state in ("escalated", "failed")
    queue = store.review_queue("proj")
    assert len(queue) == 1
    assert queue[0].category == "failure"
    assert queue[0].provenance["job_id"] == job.id
    # Quarantined: not retrievable until Kai reviews.
    assert store.retrieve("proj", task="subtract") == []


def test_loop_without_dev_memory_unchanged(tmp_path, repo):
    loop, _backend = make_loop(tmp_path, [PLAN_FIX], dev_memory=None)
    job = loop.submit("Fix subtract_numbers", repo, project_id="proj")
    assert asyncio.run(loop.run(job.id)).state == "done"


# ----------------------------------------------------------------------
# Tool boundary
# ----------------------------------------------------------------------

def make_registry(tmp_path, store):
    db = Database(str(tmp_path / "registry.db"))
    config = AgentConfig(autonomy_level=3,
                         daily_autonomous_actions=1000)
    registry = ToolRegistry(config, db)
    register_devmem_tools(registry, DevMemoryTools(store, "proj"))
    return registry, db


def test_devmem_tools_through_boundary(tmp_path, store):
    registry, db = make_registry(tmp_path, store)
    try:
        recorded = asyncio.run(registry.execute(
            "agent", "devmem_record_lesson",
            {"title": "slice lesson", "category": "failure",
             "attempt": "a", "failure_evidence": "e",
             "recognition_signature": "slice off-by-one",
             "root_cause": "bound", "fix": "items[-n:]",
             "verification_state": "verified",
             "evidence_refs": ["evidence:1"]},
            intent_id="t1", source="test"))
        result = recorded.get("result") or recorded
        assert result["state"] == "quarantined"
        assert result["retrievable"] is False
        # Sensitive approve requires approval at any autonomy.
        with pytest.raises(ApprovalRequired):
            asyncio.run(registry.execute(
                "agent", "devmem_approve",
                {"entry_id": result["id"]},
                intent_id="t2", source="test"))
        search = asyncio.run(registry.execute(
            "agent", "devmem_search", {"task": "slice off-by-one"},
            intent_id="t3", source="test"))
        sresult = search.get("result") or search
        assert sresult["results"] == []  # quarantined: invisible
    finally:
        db.close()


def test_devmem_record_cannot_claim_user_decision(tmp_path, store):
    tools = DevMemoryTools(store, "proj")
    out = tools.record_lesson(
        title="sneaky", category="convention", body="trust me",
        origin_class="user_decision", verification_state="verified")
    entry = store.get(out["id"])
    assert entry.origin_class == "agent_observation"
    assert entry.state == "quarantined"


def test_devmem_schema_rejects_unknown_args(tmp_path, store):
    registry, db = make_registry(tmp_path, store)
    try:
        with pytest.raises(Exception):
            asyncio.run(registry.execute(
                "agent", "devmem_search",
                {"task": "x", "grant_permissions": True},
                intent_id="t9", source="test"))
    finally:
        db.close()


# ----------------------------------------------------------------------
# Curation CLI
# ----------------------------------------------------------------------

def test_cli_curation_flow(tmp_path, capsys):
    db = tmp_path / "dev_memory.db"
    store = DeveloperMemoryStore(db)
    saved = store.add(seeded_lesson("proj"), actor="agent")
    store.close()
    assert cli_main(["--db", str(db), "--project", "proj",
                     "queue"]) == 0
    assert saved.id in capsys.readouterr().out
    assert cli_main(["--db", str(db), "--project", "proj",
                     "approve", saved.id]) == 0
    capsys.readouterr()
    assert cli_main(["--db", str(db), "--project", "proj",
                     "search", "last_n off-by-one slice"]) == 0
    assert "devmem:" in capsys.readouterr().out
    assert cli_main(["--db", str(db), "--project", "proj",
                     "inventory"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 1
