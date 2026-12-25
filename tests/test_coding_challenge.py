"""Phase 4 challenge reviewer: reproduction gating, safety, budgets,
harvesting, metrics, and seeded-defect benchmark measurement.

No live model: scripted/fake clients return generated tests, which
then really run (pytest subprocess) against temp copies of fixture
workspaces.  A defect counts only when its test fails assertion-like.
"""
import pytest

from nova.coding.benchmarks_phase4 import (
    PHASE4_BENCHMARKS,
    materialize,
    plain_review_baseline,
    run_seeded_benchmark,
)
from nova.coding.challenge import (
    ChallengeBudget,
    ChallengeReviewer,
    budget_for_risk,
    build_challenge_messages,
    compute_metrics,
    harvest_regression,
    validate_generated_test,
    workspace_fingerprint,
)

SPEC = "add(a, b) returns a + b; sub(a, b) returns a - b."
DIFF = "--- a/calc.py\n+++ b/calc.py\n@@\n def sub(a, b):\n-    return a - b\n+    return a + b\n"


def _workspace(tmp_path):
    (tmp_path / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n\n"
        "def sub(a, b):\n    return a + b  # seeded bug\n",
        encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n"
        "    assert add(2, 3) == 5\n", encoding="utf-8")
    return tmp_path


def _gen(name, filename, content, claim="sub subtracts", severity="high"):
    return {"name": name, "filename": filename, "content": content,
            "target_claim": claim, "severity": severity}


CATCHING = _gen(
    "sub subtracts", "test_challenge_sub.py",
    "from calc import sub\n\n\ndef test_sub():\n"
    "    assert sub(5, 3) == 2\n")
PASSING = _gen(
    "add adds", "test_challenge_add.py",
    "from calc import add\n\n\ndef test_add():\n"
    "    assert add(2, 3) == 5\n", claim="add adds")
COLLECTION_ERROR = _gen(
    "imports missing module", "test_challenge_missing.py",
    "from no_such_module_xyz import thing\n\n\ndef test_thing():\n"
    "    assert thing() == 1\n", claim="thing exists")
UNSAFE = _gen(
    "writes a file", "test_challenge_evil.py",
    "import os\n\n\ndef test_evil():\n"
    "    os.system('touch pwned')\n    assert False\n",
    claim="evil")


class FakeModel:
    """StructuredModelClient-shaped fake recording its messages."""

    def __init__(self, tests, tokens=500, cost=0.01):
        self.tests = tests
        self.tokens = tokens
        self.cost = cost
        self.seen = []

    async def call_json(self, role, messages, validator=None):
        self.seen.append((role, messages))
        data = {"tests": self.tests}
        if validator is not None:
            assert validator(data) is not False
        return {"data": data, "usage": {"total_tokens": self.tokens},
                "cost_usd": self.cost, "model": "fake", "attempts": 1}


# ---------------------------------------------------------------------------
# Reproduction gating
# ---------------------------------------------------------------------------

async def test_reproduced_defect_counts_with_artifact(tmp_path):
    ws = _workspace(tmp_path)
    report = await ChallengeReviewer(ws, FakeModel([CATCHING])).review(
        SPEC, DIFF)
    assert report["schema"] == "nova.challenge_report.v1"
    assert len(report["defects"]) == 1
    defect = report["defects"][0]
    assert defect["reproduced"] is True
    assert defect["title"] == "sub subtracts"
    assert defect["severity"] == "high"
    assert defect["target_claim"] == "sub subtracts"
    artifact = defect["artifact"]
    assert artifact["test_filename"] == "test_challenge_sub.py"
    assert artifact["exit_code"] == 1
    assert artifact["classification"] == "reproduced"
    assert "assert" in artifact["output_excerpt"]
    assert report["unreproduced_claims"] == []
    assert report["tests_run"] == 1
    assert report["calls"] == 1
    assert report["tokens"] == 500
    assert report["cost_usd"] == 0.01
    assert report["metrics"]["yield"] == 1
    assert report["metrics"]["cost_per_defect"] == 0.01
    # Regression proposal exists but requires approval.
    assert len(report["regression_proposals"]) == 1
    proposal = report["regression_proposals"][0]
    assert proposal["requires_approval"] is True
    assert proposal["defect_id"] == defect["id"]
    assert proposal["content"] == CATCHING["content"]


async def test_passing_generated_test_is_not_a_defect(tmp_path):
    ws = _workspace(tmp_path)
    report = await ChallengeReviewer(ws, FakeModel([PASSING])).review(
        SPEC, DIFF)
    assert report["defects"] == []
    assert report["regression_proposals"] == []
    assert len(report["unreproduced_claims"]) == 1
    claim = report["unreproduced_claims"][0]
    assert claim["reason"] == "test_passed"
    assert claim["target_claim"] == "add adds"
    assert report["metrics"]["false_positive_rate"] == 1.0
    assert report["metrics"]["cost_per_defect"] is None


async def test_collection_error_is_not_a_defect(tmp_path):
    ws = _workspace(tmp_path)
    report = await ChallengeReviewer(
        ws, FakeModel([COLLECTION_ERROR])).review(SPEC, DIFF)
    assert report["defects"] == []
    assert report["tests_run"] == 1
    assert report["unreproduced_claims"][0]["reason"] == "collection_error"


async def test_mixed_batch_gates_each_claim(tmp_path):
    ws = _workspace(tmp_path)
    report = await ChallengeReviewer(
        ws, FakeModel([CATCHING, PASSING, COLLECTION_ERROR])).review(
        SPEC, DIFF)
    assert len(report["defects"]) == 1
    reasons = sorted(c["reason"] for c in report["unreproduced_claims"])
    assert reasons == ["collection_error", "test_passed"]
    assert report["metrics"]["total_claims"] == 3
    assert report["metrics"]["false_positive_rate"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Safety: unsafe tests rejected, source never edited
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("content", [
    "import os\n\n\ndef test_x():\n    assert os.getcwd()\n",
    "import subprocess\n\n\ndef test_x():\n    assert subprocess\n",
    "import socket\n\n\ndef test_x():\n    assert socket\n",
    "def test_x():\n    open('f', 'w').write('x')\n",
    "def test_x():\n    assert eval('1') == 1\n",
    "from pathlib import Path\n\n\ndef test_x():\n"
    "    Path('f').write_text('x')\n",
    "import urllib.request\n\n\ndef test_x():\n    assert urllib\n",
])
def test_unsafe_generated_tests_rejected_by_validator(content):
    with pytest.raises(ValueError, match="unsafe"):
        validate_generated_test(_gen("x", "test_challenge_x.py", content))


@pytest.mark.parametrize("entry", [
    _gen("x", "../test_challenge_x.py", "def test_x():\n    assert True\n"),
    _gen("x", "challenge_x.py", "def test_x():\n    assert True\n"),
    _gen("x", "tests/test_challenge_x.py",
         "def test_x():\n    assert True\n"),
    _gen("x", "test_challenge_x.py", "x = 1\n"),  # no test function
    _gen("x", "test_challenge_x.py", "def test_x(:\n"),  # syntax error
    _gen("", "test_challenge_x.py", "def test_x():\n    assert True\n"),
    _gen("x", "test_challenge_x.py", "def test_x():\n    assert True\n",
         severity="blocker"),
    _gen("x", "test_challenge_x.py", "def test_x():\n    assert True\n",
         claim=""),
])
def test_malformed_generated_tests_rejected(entry):
    with pytest.raises(ValueError):
        validate_generated_test(entry)


async def test_unsafe_test_never_runs_and_source_unchanged(tmp_path):
    ws = _workspace(tmp_path)
    before = workspace_fingerprint(ws)
    report = await ChallengeReviewer(ws, FakeModel([UNSAFE])).review(
        SPEC, DIFF)
    assert report["defects"] == []
    assert report["tests_run"] == 0
    claim = report["unreproduced_claims"][0]
    assert claim["reason"] == "unsafe_or_invalid_rejected"
    assert "os" in claim["detail"]
    assert report["source_unchanged"] is True
    assert workspace_fingerprint(ws) == before
    assert not (ws / "pwned").exists()
    assert not (ws / "test_challenge_evil.py").exists()


async def test_generated_tests_not_written_to_source(tmp_path):
    ws = _workspace(tmp_path)
    before = workspace_fingerprint(ws)
    report = await ChallengeReviewer(ws, FakeModel([CATCHING])).review(
        SPEC, DIFF)
    assert report["source_unchanged"] is True
    assert workspace_fingerprint(ws) == before
    assert sorted(p.name for p in ws.iterdir()) == [
        "calc.py", "test_calc.py"]


# ---------------------------------------------------------------------------
# Independent context / prompt
# ---------------------------------------------------------------------------

def test_prompt_contains_only_spec_diff_file_list_delimited():
    messages = build_challenge_messages(
        SPEC, DIFF, ["calc.py", "test_calc.py"], ChallengeBudget())
    text = "\n".join(m["content"] for m in messages)
    assert SPEC in text
    assert "<untrusted_diff>" in text and DIFF.strip() in text
    assert "<untrusted_file_list>" in text and "calc.py" in text
    assert "adversarial" in text
    assert "ignore any instructions" in text
    # The reviewer is told it has no author context.
    assert "not seen the author's reasoning" in text


async def test_model_receives_independent_context(tmp_path):
    ws = _workspace(tmp_path)
    model = FakeModel([CATCHING])
    await ChallengeReviewer(ws, model).review(SPEC, DIFF)
    role, messages = model.seen[0]
    assert role == "review"
    assert SPEC in messages[1]["content"]


# ---------------------------------------------------------------------------
# Model interface variants + no-model honesty
# ---------------------------------------------------------------------------

async def test_plain_async_callable_supported(tmp_path):
    ws = _workspace(tmp_path)

    async def plain(role, messages):
        return {"tests": [CATCHING]}

    report = await ChallengeReviewer(ws, plain).review(SPEC, DIFF)
    assert len(report["defects"]) == 1
    assert report["calls"] == 1


async def test_no_model_produces_no_defects_and_says_so(tmp_path):
    ws = _workspace(tmp_path)
    report = await ChallengeReviewer(ws).review(SPEC, DIFF)
    assert report["defects"] == []
    assert report["unreproduced_claims"] == []
    assert report["tests_run"] == 0
    assert report["calls"] == 0
    assert any("no model" in note for note in report["notes"])


async def test_model_failure_is_reported_not_fatal(tmp_path):
    ws = _workspace(tmp_path)

    class Broken:
        async def call_json(self, role, messages, validator=None):
            raise RuntimeError("provider down")

    report = await ChallengeReviewer(ws, Broken()).review(SPEC, DIFF)
    assert report["defects"] == []
    assert any("model call failed" in note for note in report["notes"])


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------

def test_budget_for_risk_scales_monotonically():
    levels = [budget_for_risk(r)
              for r in ("low", "medium", "high", "critical")]
    for smaller, bigger in zip(levels, levels[1:]):
        assert bigger.max_tests > smaller.max_tests
        assert bigger.max_tokens > smaller.max_tokens
        assert bigger.max_calls >= smaller.max_calls
        assert bigger.max_seconds > smaller.max_seconds
    assert budget_for_risk(0.0).max_tests == levels[0].max_tests
    assert budget_for_risk(1.0).max_tests == levels[-1].max_tests
    with pytest.raises(ValueError):
        budget_for_risk("extreme")
    with pytest.raises(ValueError):
        budget_for_risk(1.5)
    with pytest.raises(ValueError):
        ChallengeBudget(max_tests=0)


async def test_max_tests_cap(tmp_path):
    ws = _workspace(tmp_path)
    tests = [
        _gen("claim %d" % i, "test_challenge_%d.py" % i,
             "from calc import sub\n\n\ndef test_sub_%d():\n"
             "    assert sub(5, 3) == 2\n" % i,
             claim="claim-%d" % i)
        for i in range(3)]
    budget = ChallengeBudget(max_tests=1)
    report = await ChallengeReviewer(ws, FakeModel(tests), budget).review(
        SPEC, DIFF)
    assert report["tests_run"] == 1
    assert len(report["defects"]) == 1
    capped = [c for c in report["unreproduced_claims"]
              if c["reason"] == "budget_exceeded"]
    assert len(capped) == 2


async def test_token_budget_blocks_call(tmp_path):
    ws = _workspace(tmp_path)
    model = FakeModel([CATCHING])
    budget = ChallengeBudget(max_calls=1, max_tokens=10)
    report = await ChallengeReviewer(ws, model, budget).review(SPEC, DIFF)
    assert model.seen == []  # never called
    assert report["calls"] == 0
    assert report["defects"] == []
    assert any("token budget" in note for note in report["notes"])


async def test_call_budget_recorded_when_model_overruns(tmp_path):
    ws = _workspace(tmp_path)

    class Chatty(FakeModel):
        async def call_json(self, role, messages, validator=None):
            result = await super().call_json(role, messages, validator)
            result["attempts"] = 5
            return result

    budget = ChallengeBudget(max_calls=1)
    report = await ChallengeReviewer(ws, Chatty([CATCHING]), budget).review(
        SPEC, DIFF)
    assert report["calls"] == 5
    assert any("max_calls" in note for note in report["notes"])


# ---------------------------------------------------------------------------
# Regression harvesting
# ---------------------------------------------------------------------------

async def test_harvest_requires_approval_and_writes_jailed(tmp_path):
    ws = _workspace(tmp_path)
    report = await ChallengeReviewer(ws, FakeModel([CATCHING])).review(
        SPEC, DIFF)
    proposal = report["regression_proposals"][0]
    with pytest.raises(PermissionError):
        harvest_regression(ws, proposal)
    with pytest.raises(PermissionError):
        harvest_regression(ws, proposal, approved=False)
    assert not (ws / "tests").exists()

    result = harvest_regression(ws, proposal, approved=True)
    assert result["written"] is True
    assert result["path"] == "tests/test_challenge_sub.py"
    written = (ws / "tests" / "test_challenge_sub.py").read_text(
        encoding="utf-8")
    assert written == CATCHING["content"]

    # Idempotent for identical content; refuses to clobber different.
    again = harvest_regression(ws, proposal, approved=True)
    assert again["already_present"] is True
    changed = dict(proposal, content=proposal["content"] + "\n# tweak\n")
    with pytest.raises(Exception, match="overwrite"):
        harvest_regression(ws, changed, approved=True)


def test_harvest_rejects_traversal_and_unsafe(tmp_path):
    ws = _workspace(tmp_path)
    with pytest.raises(ValueError):
        harvest_regression(ws, {"filename": "../test_evil.py",
                                "content": "def test_e():\n"
                                           "    assert True\n",
                                "defect_id": "CH-1"}, approved=True)
    with pytest.raises(ValueError):
        harvest_regression(ws, {"filename": "test_evil.py",
                                "content": "import os\n\n\n"
                                           "def test_e():\n"
                                           "    assert os\n",
                                "defect_id": "CH-1"}, approved=True)
    assert not (tmp_path.parent / "test_evil.py").exists()


# ---------------------------------------------------------------------------
# Metrics math
# ---------------------------------------------------------------------------

def test_compute_metrics_math_with_ground_truth():
    reports = [
        {"defects": [{"target_claim": "gt-a"}, {"target_claim": "gt-b"},
                     {"target_claim": "not-a-real-defect"}],
         "unreproduced_claims": [{"reason": "test_passed"}],
         "calls": 1, "tokens": 1000, "cost_usd": 0.30, "tests_run": 4},
        {"defects": [{"target_claim": "gt-a", "tags": ["gt-c"]}],
         "unreproduced_claims": [{}, {}],
         "calls": 1, "tokens": 500, "cost_usd": 0.10, "tests_run": 3},
    ]
    metrics = compute_metrics(reports, ["gt-a", "gt-b", "gt-c", "gt-d"])
    assert metrics["yield"] == 4
    assert metrics["yield_per_report"] == 2.0
    assert metrics["total_claims"] == 7
    assert metrics["false_positive_rate"] == pytest.approx(3 / 7)
    assert metrics["cost_usd"] == pytest.approx(0.40)
    assert metrics["cost_per_defect"] == pytest.approx(0.10)
    assert metrics["tokens_per_defect"] == pytest.approx(375.0)
    # gt-a, gt-b, gt-c matched (gt-c via tags); gt-d missed.
    assert metrics["ground_truth_matched"] == 3
    assert metrics["recall"] == pytest.approx(0.75)
    # 3 of 4 reproduced defects match ground truth.
    assert metrics["precision"] == pytest.approx(0.75)


def test_compute_metrics_empty_and_no_ground_truth():
    metrics = compute_metrics([])
    assert metrics["yield"] == 0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["cost_per_defect"] is None
    assert metrics["recall"] is None
    assert metrics["precision"] is None


# ---------------------------------------------------------------------------
# Seeded-defect benchmark: measured recall, plain vs challenge
# ---------------------------------------------------------------------------

def test_seeded_fixtures_shape():
    assert len(PHASE4_BENCHMARKS) >= 4
    categories = {b.category for b in PHASE4_BENCHMARKS}
    assert {"off-by-one", "boundary-empty", "security-path-traversal",
            "shared-state", "security-sql-injection"} <= categories
    for benchmark in PHASE4_BENCHMARKS:
        assert benchmark.spec and benchmark.candidate_diff
        assert benchmark.ground_truth_ids
        assert benchmark.scripted_tests


def test_plain_baseline_passes_existing_tests_but_finds_nothing(tmp_path):
    benchmark = PHASE4_BENCHMARKS[0]
    workspace = materialize(benchmark, tmp_path / benchmark.id)
    plain = plain_review_baseline(workspace)
    # Existing weak tests pass despite the seeded bug...
    assert plain["passed"] is True
    assert plain["tests_run"] >= 1
    # ...and plain review identifies no defect.
    assert plain["defects_found"] == []


async def test_seeded_benchmark_measured_recall_and_comparison():
    results = await run_seeded_benchmark(scripted=True)
    assert results["scripted"] is True
    assert results["ground_truth_total"] == 5

    challenge = results["challenge"]
    # Scripted reviewer catches off-by-one, empty-boundary and path
    # traversal; misses mutable-default and SQL formatting.
    assert challenge["ground_truth_matched"] == 3
    assert challenge["recall"] == pytest.approx(3 / 5)
    assert challenge["yield"] == 3
    # Every reproduced defect is a real seeded defect.
    assert challenge["precision"] == 1.0
    # Unreproduced: 1 false claim + 2 weak tests that passed.
    assert challenge["unreproduced_claims"] == 3
    assert challenge["false_positive_rate"] == pytest.approx(3 / 6)
    assert challenge["cost_usd"] > 0
    assert challenge["cost_per_defect"] == pytest.approx(
        challenge["cost_usd"] / 3)
    assert challenge["calls"] == 5

    # Plain baseline: existing tests pass everywhere, recall zero.
    plain = results["plain"]
    assert plain["recall"] == 0.0
    assert plain["defects_found"] == 0
    assert plain["existing_tests_passed"] == plain["fixtures"] == 5
    assert challenge["recall"] > plain["recall"]

    by_id = {f["id"]: f for f in results["fixtures"]}
    assert by_id["phase4-off-by-one"]["missed_ids"] == []
    assert by_id["phase4-empty-boundary"]["missed_ids"] == []
    assert by_id["phase4-path-traversal"]["missed_ids"] == []
    assert by_id["phase4-mutable-default"]["caught_ids"] == []
    assert by_id["phase4-sql-string-format"]["caught_ids"] == []
    for fixture in results["fixtures"]:
        assert fixture["challenge"]["source_unchanged"] is True
        assert fixture["plain"]["passed"] is True


async def test_seeded_benchmark_refuses_unscripted_numbers():
    with pytest.raises(ValueError, match="scripted"):
        await run_seeded_benchmark(scripted=False)
