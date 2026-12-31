"""Phase 3 approval policy + structured model client (offline, fake backend)."""
from __future__ import annotations

import json
import threading

import pytest

from nova.coding.model_client import (
    DEFAULT_ROUTING,
    BudgetExceededError,
    BudgetLedger,
    JobBudget,
    ModelOutputError,
    StructuredModelClient,
    compact_messages,
    extract_json,
)
from nova.coding.policy import (
    DISABLED_BY_DEFAULT,
    SENSITIVE_TOOLS,
    ApprovalPolicy,
    EarnedTrustTracker,
    EffectivePolicy,
)
from nova.core.inference_backend import (
    FakeInferenceBackend,
    InferenceRouter,
    InferenceUnavailable,
    ModelAssignment,
)

MSGS = [{"role": "user", "content": "plan the change"}]


# ---------------------------------------------------------------- policy

def test_policy_defaults_are_kai_approved():
    policy = ApprovalPolicy()
    assert policy.default_autonomy == 3  # Kai 2026-12-31 loosening
    assert policy.trusted_autonomy == 3
    assert policy.sensitive_always_step_up is True
    assert policy.push_enabled is False
    assert policy.install_enabled is False
    assert policy.trusted_projects == frozenset()
    assert SENSITIVE_TOOLS == {
        "coding_delete_file", "coding_worktree_remove", "coding_git_commit",
        "coding_git_push", "coding_deps_install"}
    assert DISABLED_BY_DEFAULT == {"coding_git_push", "coding_deps_install"}


def test_resolve_default_trusted_and_none():
    policy = ApprovalPolicy(trusted_projects=["nova", "other"])
    assert policy.trusted_projects == frozenset({"nova", "other"})
    default = policy.resolve("untrusted-project")
    assert (default.autonomy_level, default.trusted) == (3, False)
    assert policy.resolve(None).autonomy_level == 3
    trusted = policy.resolve("nova")
    assert (trusted.autonomy_level, trusted.trusted) == (3, True)
    assert trusted.push_enabled is False and trusted.install_enabled is False


def test_decision_mirrors_registry_gate():
    level2 = EffectivePolicy(2, False, False, False)
    assert level2.decision("low") == "allow"
    assert level2.decision("medium") == "approval"
    assert level2.decision("sensitive") == "approval"
    level3 = ApprovalPolicy(trusted_projects={"p"}).resolve("p")
    assert level3.decision("low") == "allow"
    assert level3.decision("medium") == "allow"
    assert level3.decision("sensitive") == "approval"
    level1 = EffectivePolicy(1, False, False, False)
    assert level1.decision("low") == "approval"
    level4 = EffectivePolicy(4, True, True, True)
    assert level4.decision("sensitive") == "approval"  # never auto-allowed


def test_decision_unknown_risk_denied():
    policy = ApprovalPolicy().resolve(None)
    for bogus in ("critical", "", None, 3, "sensitive-ish"):
        assert policy.decision(bogus) == "deny"


def test_decision_for_tool_disabled_and_sensitive():
    policy = ApprovalPolicy().resolve(None)
    assert policy.decision_for_tool("coding_git_push") == "deny"
    assert policy.decision_for_tool("coding_deps_install") == "deny"
    assert policy.decision_for_tool("coding_delete_file") == "approval"
    assert policy.decision_for_tool("coding_git_commit") == "approval"
    assert policy.decision_for_tool("coding_read_file", "low") == "allow"
    assert policy.decision_for_tool("coding_read_file") == "deny"  # unclassified
    enabled = ApprovalPolicy(push_enabled=True,
                             install_enabled=True).resolve(None)
    # Enabled sensitive tools still step up; they are never just allowed.
    assert enabled.decision_for_tool("coding_git_push") == "approval"
    assert enabled.decision_for_tool("coding_deps_install") == "approval"


def test_policy_validation():
    with pytest.raises(ValueError):
        ApprovalPolicy(default_autonomy=5)
    with pytest.raises(ValueError):
        ApprovalPolicy(trusted_autonomy=-1)
    with pytest.raises(ValueError):
        ApprovalPolicy(default_autonomy=True)
    with pytest.raises(ValueError):
        ApprovalPolicy(sensitive_always_step_up=False)
    with pytest.raises(ValueError):
        ApprovalPolicy(trusted_projects="nova")  # a string is not a set of ids
    with pytest.raises(ValueError):
        ApprovalPolicy(trusted_projects=[""])
    with pytest.raises(ValueError):
        EffectivePolicy(2, False, False, False, sensitive_always_step_up=False)
    policy = ApprovalPolicy()
    with pytest.raises(ValueError):
        policy.sensitive_always_step_up = False  # mandatory after construction
    with pytest.raises(ValueError):
        policy.default_autonomy = 9
    policy.trusted_projects = ["nova"]
    assert policy.resolve("nova").trusted is True


def test_policy_dict_round_trip_and_aliases():
    policy = ApprovalPolicy(trusted_projects={"b", "a"}, push_enabled=True)
    data = policy.to_dict()
    assert json.loads(json.dumps(data)) == data  # JSON-safe
    assert data["trusted_projects"] == ["a", "b"]
    assert ApprovalPolicy.from_dict(data) == policy
    aliased = ApprovalPolicy.from_dict({
        "default_autonomy_level": 2,
        "trusted_project_autonomy_level": 3,
        "sensitive_always_approval": True,
        "enable_install": True,
        "push_enabled": False,
    })
    assert aliased.install_enabled is True
    with pytest.raises(ValueError):
        ApprovalPolicy.from_dict({"sensitive_always_approval": False})
    with pytest.raises(ValueError):
        ApprovalPolicy.from_dict({"push_enabledd": True})  # typo must not pass


def test_earned_trust_never_escalates():
    policy = ApprovalPolicy()
    tracker = EarnedTrustTracker()
    for _ in range(25):
        counts = tracker.record_outcome("nova", True)
    assert counts["successes"] == 25 and counts["total"] == 25
    assert tracker.recommendation("nova").startswith("eligible_for_review")
    # Advisory only: resolution is exactly as before the streak.
    assert policy.resolve("nova").autonomy_level == 3  # default, not earned
    assert policy.resolve("nova").trusted is False
    assert policy.push_enabled is False


def test_earned_trust_stats_and_recommendations():
    tracker = EarnedTrustTracker()
    assert tracker.stats("ghost")["total"] == 0
    assert tracker.recommendation("ghost").startswith("insufficient_history")
    tracker.record_outcome("p", True, sensitive=True)
    tracker.record_outcome("p", False, sensitive=True)
    stats = tracker.stats("p")
    assert stats == {"project_id": "p", "successes": 1, "failures": 1,
                     "sensitive_successes": 1, "sensitive_failures": 1,
                     "total": 2}
    assert tracker.recommendation("p").startswith("not_eligible")
    for _ in range(9):
        tracker.record_outcome("q", True)
    assert tracker.recommendation("q").startswith("insufficient_history")
    tracker.record_outcome("q", True)
    assert tracker.recommendation("q").startswith("eligible_for_review")
    with pytest.raises(ValueError):
        tracker.record_outcome("", True)
    with pytest.raises(ValueError):
        tracker.record_outcome("p", "yes")


def test_earned_trust_thread_safe_counts():
    tracker = EarnedTrustTracker()
    threads = [threading.Thread(
        target=lambda: [tracker.record_outcome("p", True)
                        for _ in range(50)])
        for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert tracker.stats("p")["successes"] == 400


# ---------------------------------------------------------------- budget

def test_job_budget_validation():
    budget = JobBudget()
    assert (budget.max_calls, budget.max_tokens) == (20, 60000)
    assert budget.max_cost_usd == 1.0 and budget.max_wall_seconds == 1800
    for kwargs in ({"max_calls": 0}, {"max_tokens": -1},
                   {"max_cost_usd": 0}, {"max_wall_seconds": float("inf")},
                   {"max_calls": True}):
        with pytest.raises(ValueError):
            JobBudget(**kwargs)


def test_ledger_reserve_settle_snapshot():
    ledger = BudgetLedger(JobBudget(max_calls=3, max_tokens=1000,
                                     max_cost_usd=1.0))
    rid = ledger.reserve(100, estimated_cost=0.10)
    snap = ledger.snapshot()
    assert snap["calls"] == 1 and snap["reserved_tokens"] == 100
    assert snap["open_reservations"] == 1
    snap = ledger.settle(rid, {"prompt_tokens": 40, "completion_tokens": 10},
                         cost=0.05)
    assert snap["tokens"] == 50 and snap["cost_usd"] == pytest.approx(0.05)
    assert snap["reserved_tokens"] == 0 and snap["open_reservations"] == 0
    assert snap["overage_tokens"] == 0 and snap["remaining_calls"] == 2
    json.dumps(snap)


def test_ledger_caps_and_overage_blocks_further_reserves():
    ledger = BudgetLedger(JobBudget(max_calls=5, max_tokens=100,
                                     max_cost_usd=0.50))
    with pytest.raises(BudgetExceededError):
        ledger.reserve(101)
    with pytest.raises(BudgetExceededError):
        ledger.reserve(10, estimated_cost=0.51)
    rid = ledger.reserve(10, estimated_cost=0.10)
    snap = ledger.settle(rid, {"total_tokens": 150}, cost=0.75)
    assert snap["tokens"] == 150  # raw actual recorded past the cap
    assert snap["overage_tokens"] == 50
    assert snap["overage_cost_usd"] == pytest.approx(0.25)
    with pytest.raises(BudgetExceededError):
        ledger.reserve(0)  # already over: subsequent reserves denied


def test_ledger_call_cap_release_and_double_settle():
    ledger = BudgetLedger(JobBudget(max_calls=1, max_tokens=1000))
    rid = ledger.reserve(10)
    with pytest.raises(BudgetExceededError):
        ledger.reserve(10)
    ledger.release(rid)  # call never happened: refunded
    assert ledger.snapshot()["calls"] == 0
    rid = ledger.reserve(10)
    ledger.settle(rid, {"total_tokens": 5}, cost=0.0)
    with pytest.raises(KeyError):
        ledger.settle(rid, {"total_tokens": 5})  # no double-count
    with pytest.raises(KeyError):
        ledger.release(rid)
    assert ledger.snapshot()["tokens"] == 5


def test_ledger_settle_unknown_cost_keeps_estimate():
    ledger = BudgetLedger(JobBudget())
    rid = ledger.reserve(10, estimated_cost=0.20)
    snap = ledger.settle(rid, {"total_tokens": 10, "cost": 0.07})
    assert snap["cost_usd"] == pytest.approx(0.07)  # usage cost honoured
    rid = ledger.reserve(10, estimated_cost=0.20)
    snap = ledger.settle(rid, {"total_tokens": 10})
    assert snap["cost_usd"] == pytest.approx(0.27)  # estimate stands


def test_ledger_wall_clock_cap():
    now = [1000.0]
    ledger = BudgetLedger(JobBudget(max_wall_seconds=60),
                          clock=lambda: now[0])
    ledger.settle(ledger.reserve(1), {"total_tokens": 1}, cost=0.0)
    now[0] += 61
    with pytest.raises(BudgetExceededError):
        ledger.reserve(1)


def test_ledger_concurrent_reserves_respect_call_cap():
    ledger = BudgetLedger(JobBudget(max_calls=5, max_tokens=10 ** 9))
    outcomes = []

    def attempt():
        try:
            ledger.reserve(10)
            outcomes.append("ok")
        except BudgetExceededError:
            outcomes.append("denied")

    threads = [threading.Thread(target=attempt) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 5
    assert outcomes.count("denied") == 15
    assert ledger.snapshot()["calls"] == 5


def test_ledger_concurrent_reserves_respect_token_cap():
    ledger = BudgetLedger(JobBudget(max_calls=100, max_tokens=100))
    outcomes = []

    def attempt():
        try:
            ledger.reserve(30)
            outcomes.append("ok")
        except BudgetExceededError:
            outcomes.append("denied")

    threads = [threading.Thread(target=attempt) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 3  # 3*30 <= 100 < 4*30


# ------------------------------------------------------------ extract_json

@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": [1, {"b": 2}]}\n```', {"a": [1, {"b": 2}]}),
    ('Here is the plan: {"steps": ["x"]} hope that helps',
     {"steps": ["x"]}),
    ('[{"a": 1}, {"b": 2}]', [{"a": 1}, {"b": 2}]),
    ('{"note": "braces } and ] inside", "n": {"deep": true}}',
     {"note": "braces } and ] inside", "n": {"deep": True}}),
    ('{"quote": "she said \\"hi {there}\\""}',
     {"quote": 'she said "hi {there}"'}),
    ('Use {placeholder} then {"real": 1}', {"real": 1}),
    ('{"a": 1} and {"b": 2}', {"a": 1}),  # first parseable wins
])
def test_extract_json_success(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", [
    "", "no json here", "{not json}", '{"a": 1', "[1, 2", "42",
    '"just a string"', "{'single': 'quotes'}", None, 123,
])
def test_extract_json_failure(text):
    assert extract_json(text) is None


# ---------------------------------------------------------- compact_messages

def test_compact_messages_fits_unchanged_and_copies():
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"}]
    out = compact_messages(messages, 100)
    assert out == messages
    assert out[0] is not messages[0]


def test_compact_messages_keeps_system_and_recent_with_placeholder():
    messages = [{"role": "system", "content": "SYS"}] + [
        {"role": "user", "content": f"message-{i}-" + "x" * 20}
        for i in range(10)]
    out = compact_messages(messages, 120)
    assert out[0]["content"] == "SYS"
    assert "omitted" in out[1]["content"]
    omitted = int(out[1]["content"].split()[1])
    assert omitted + (len(out) - 2) == 10
    assert out[-1]["content"].startswith("message-9-")  # most recent kept
    assert sum(len(m["content"]) for m in out) <= 120
    assert len(messages) == 11  # input untouched


def test_compact_messages_truncates_huge_recent_and_tiny_budget():
    messages = [{"role": "system", "content": "s"},
                {"role": "user", "content": "y" * 500}]
    out = compact_messages(messages, 100)
    assert sum(len(m["content"]) for m in out) <= 100
    assert out[-1]["content"].endswith("[truncated]")
    tiny = compact_messages(messages, 10)
    assert sum(len(m["content"]) for m in tiny) <= 10
    assert compact_messages([], 10) == []
    with pytest.raises(ValueError):
        compact_messages(messages, 0)


# ------------------------------------------------------------- model client

def test_default_routing_prefers_deepseek_for_structured():
    for role in ("planning", "coding", "debugging", "review",
                 "structured", "generation"):
        assert DEFAULT_ROUTING[role] == "DeepSeek-V4.1-Flash"
    assert DEFAULT_ROUTING["reasoning"] == "GLM-5.3-Flash"


async def test_call_json_success_and_routing_passed_to_backend():
    backend = FakeInferenceBackend(replies=['{"steps": ["a"]}'])
    client = StructuredModelClient(backend)
    result = await client.call_json("planning", MSGS)
    assert result["data"] == {"steps": ["a"]}
    assert result["attempts"] == 1 and result["repaired"] is False
    assert result["model"] == "DeepSeek-V4.1-Flash"
    assert backend.calls[0]["model"] == "DeepSeek-V4.1-Flash"
    assert backend.calls[0]["role"] == "planning"
    assert client.budget_snapshot()["calls"] == 1


async def test_call_json_fenced_and_prose():
    backend = FakeInferenceBackend(replies=[
        '```json\n{"a": 1}\n```', 'Sure! {"b": 2} done'])
    client = StructuredModelClient(backend)
    assert (await client.call_json("coding", MSGS))["data"] == {"a": 1}
    assert (await client.call_json("coding", MSGS))["data"] == {"b": 2}


async def test_call_json_malformed_then_repair():
    backend = FakeInferenceBackend(replies=["not json at all", '{"ok": true}'])
    client = StructuredModelClient(backend)
    result = await client.call_json("structured", MSGS)
    assert result["data"] == {"ok": True}
    assert result["attempts"] == 2 and result["repaired"] is True
    repair_messages = backend.calls[1]["messages"]
    assert repair_messages[-1]["role"] == "user"
    assert "invalid" in repair_messages[-1]["content"]
    assert client.budget_snapshot()["calls"] == 2  # repair counts too


async def test_call_json_malformed_fails_after_repairs():
    backend = FakeInferenceBackend(replies=["nope", "still nope"])
    client = StructuredModelClient(backend)
    with pytest.raises(ModelOutputError):
        await client.call_json("structured", MSGS)
    assert len(backend.calls) == 2
    backend2 = FakeInferenceBackend(replies=["nope"])
    with pytest.raises(ModelOutputError):
        await StructuredModelClient(backend2).call_json(
            "structured", MSGS, repair_attempts=0)
    assert len(backend2.calls) == 1


async def test_call_json_validator_failure_repairs_then_fails():
    def validator(data):
        if not isinstance(data, dict) or "steps" not in data:
            raise ValueError("missing steps")
        return True

    backend = FakeInferenceBackend(
        replies=['{"wrong": 1}', '{"steps": []}'])
    result = await StructuredModelClient(backend).call_json(
        "planning", MSGS, validator=validator)
    assert result["data"] == {"steps": []} and result["repaired"] is True
    assert "missing steps" in backend.calls[1]["messages"][-1]["content"]

    backend = FakeInferenceBackend(replies=['{"wrong": 1}', '{"wrong": 2}'])
    with pytest.raises(ModelOutputError):
        await StructuredModelClient(backend).call_json(
            "planning", MSGS, validator=lambda data: False)


async def test_call_json_budget_cap_before_call_and_on_repair():
    backend = FakeInferenceBackend(replies=['{"a": 1}'])
    client = StructuredModelClient(
        backend, budget=JobBudget(max_tokens=100))  # estimate exceeds cap
    with pytest.raises(BudgetExceededError):
        await client.call_json("planning", MSGS)
    assert backend.calls == []  # denied before any backend call

    backend = FakeInferenceBackend(replies=["nope", '{"a": 1}'])
    client = StructuredModelClient(backend, budget=JobBudget(max_calls=1))
    with pytest.raises(BudgetExceededError):  # repair reserve denied
        await client.call_json("planning", MSGS)
    assert len(backend.calls) == 1


async def test_call_json_cost_and_usage_recorded():
    backend = FakeInferenceBackend(replies=[{
        "content": '{"a": 1}', "model": "DeepSeek-V4.1-Flash",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                  "total_tokens": 120},
        "cost": 0.25}])
    client = StructuredModelClient(backend)
    result = await client.call_json("coding", MSGS)
    assert result["cost_usd"] == pytest.approx(0.25)
    assert result["usage"]["total_tokens"] == 120
    snap = client.budget_snapshot()
    assert snap["tokens"] == 120 and snap["cost_usd"] == pytest.approx(0.25)

    backend = FakeInferenceBackend(replies=[{
        "content": '{"a": 1}',
        "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                  "cost": 0.03}}])
    client = StructuredModelClient(backend)
    result = await client.call_json("coding", MSGS)
    assert result["cost_usd"] == pytest.approx(0.03)  # cost inside usage
    assert client.budget_snapshot()["tokens"] == 15


async def test_call_text_and_reasoning_routing():
    backend = FakeInferenceBackend(replies=["a thoughtful answer"])
    client = StructuredModelClient(backend)
    result = await client.call_text("reasoning", MSGS)
    assert result["text"] == "a thoughtful answer"
    assert result["content"] == "a thoughtful answer"
    assert backend.calls[0]["model"] == "GLM-5.3-Flash"


async def test_backend_exception_wrapped_and_call_counted():
    backend = FakeInferenceBackend(
        replies=[InferenceUnavailable("provider down")])
    client = StructuredModelClient(backend)
    with pytest.raises(ModelOutputError) as excinfo:
        await client.call_json("coding", MSGS)
    assert isinstance(excinfo.value.__cause__, InferenceUnavailable)
    snap = client.budget_snapshot()
    assert snap["calls"] == 1 and snap["tokens"] == 0
    assert snap["open_reservations"] == 0


async def test_router_assignments_and_pins_govern_model():
    backend = FakeInferenceBackend(replies=['{"a": 1}', '{"a": 2}'])
    router = InferenceRouter(
        backends={"fake": backend},
        assignments={"planning": ModelAssignment(
            role="planning", provider="fake", model="assigned-model")})
    client = StructuredModelClient(router)
    result = await client.call_json("planning", MSGS)
    assert result["data"] == {"a": 1}
    assert result["model"] == "assigned-model"
    assert result["requested_model"] == "DeepSeek-V4.1-Flash"
    assert backend.calls[0]["model"] == "assigned-model"
    router.pin("planning", "fake", "pinned-model")
    result = await client.call_json("planning", MSGS)
    assert result["model"] == "pinned-model"  # human pin beats routing


async def test_client_custom_routing_and_shared_ledger():
    backend = FakeInferenceBackend(replies=['{"a": 1}'])
    ledger = BudgetLedger(JobBudget(max_calls=5))
    client = StructuredModelClient(
        backend, budget=ledger, routing={"coding": "custom-model"})
    result = await client.call_json("coding", MSGS)
    assert backend.calls[0]["model"] == "custom-model"
    assert result["model"] == "custom-model"
    assert ledger.snapshot()["calls"] == 1
    with pytest.raises(ValueError):
        StructuredModelClient(backend, routing={"coding": ""})
    with pytest.raises(TypeError):
        StructuredModelClient(object())
