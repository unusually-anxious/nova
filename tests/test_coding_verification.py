"""Independent verification (Phase 4): clean-copy checks, diff review,
evidence-chain verification, verdict binding, defect gating."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nova.coding import verification
from nova.coding.verification import (
    IndependentVerifier,
    VerificationPolicy,
    compute_diff_hash,
    defect_counts,
    fingerprint_workspace,
    reproduced_defects,
    review_diff,
    validate_defect,
    validate_verdict,
    verdict_accepts,
    verdict_valid_for,
)
from nova.compute.evidence import EvidenceLedger, artifact_ref

POLICY = VerificationPolicy(timeout=60)

GOOD_DIFF = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return a - b\n"
    "+    return a + b\n"
)


def make_workspace(tmp_path: Path, test_body: str = None) -> Path:
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "app.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    (ws / "tests" / "test_app.py").write_text(
        test_body or (
            "from app import add\n\n\n"
            "def test_add():\n    assert add(2, 3) == 5\n"),
        encoding="utf-8")
    return ws


def check_named(verdict, name):
    return next(c for c in verdict["checks"] if c["name"] == name)


# ----------------------------------------------------------------------
# Clean-copy pass / fail / independence
# ----------------------------------------------------------------------

def test_clean_copy_pass(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        spec="add() adds", candidate_diff=GOOD_DIFF)
    assert verdict["schema"] == "nova.verification.verdict/1"
    assert verdict["verdict"] == "pass", verdict["summary"]
    assert verdict["clean_copy"] is True
    assert verdict["source_unchanged"] is True
    assert verdict["workspace_fingerprint_before"] == \
        verdict["workspace_fingerprint_after"]
    assert verdict["diff_hash"] == compute_diff_hash(GOOD_DIFF)
    assert check_named(verdict, "tests")["status"] == "pass"
    assert check_named(verdict, "compile")["status"] == "pass"
    assert check_named(verdict, "security")["status"] == "pass"
    assert verdict["evidence"] == {"ledger_chain_ok": None,
                                    "claims_checked": 0, "problems": []}
    assert verdict["defects"] == []
    assert validate_verdict(verdict)
    json.dumps(verdict)  # verdict is JSON-serializable
    # Nothing leaked into the source tree.
    assert not (ws / "__pycache__").exists()
    assert not (ws / "tests" / "__pycache__").exists()
    assert not (ws / ".pytest_cache").exists()


def test_failing_tests_fail_verdict(tmp_path):
    ws = make_workspace(
        tmp_path,
        "from app import add\n\n\ndef test_add():\n"
        "    assert add(2, 3) == 6\n")
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict["verdict"] == "fail"
    tests = check_named(verdict, "tests")
    assert tests["status"] == "fail"
    assert tests["exit_code"] not in (0, None)
    assert "test_add" in tests["output_excerpt"]
    assert verdict["source_unchanged"] is True


def test_checks_run_in_clean_copy_not_source(tmp_path):
    # A test that writes into its cwd must write into the copy only.
    ws = make_workspace(
        tmp_path,
        "from pathlib import Path\n\n\n"
        "def test_writes_marker():\n"
        "    Path('marker.txt').write_text('ran here')\n"
        "    assert Path('marker.txt').exists()\n")
    before = fingerprint_workspace(ws)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict["verdict"] == "pass", verdict["summary"]
    assert not (ws / "marker.txt").exists()
    assert fingerprint_workspace(ws) == before


def test_source_mutation_during_verification_fails(tmp_path):
    ws = make_workspace(tmp_path)
    (ws / "tests" / "test_app.py").write_text(
        "from pathlib import Path\n\n\n"
        "def test_escape():\n"
        "    Path(%r).write_text('tampered')\n"
        "    assert True\n" % str(ws / "escaped.txt"),
        encoding="utf-8")
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict["source_unchanged"] is False
    assert verdict["verdict"] == "fail"
    assert check_named(verdict, "source_unchanged")["status"] == "fail"
    assert any(f["category"] == "source_mutation"
               for f in verdict["findings"])


def test_compile_error_fails(tmp_path):
    ws = make_workspace(tmp_path)
    (ws / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict["verdict"] == "fail"
    assert check_named(verdict, "compile")["status"] == "fail"


def test_skipped_tools_do_not_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "_find_tool", lambda name: None)
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert check_named(verdict, "lint")["status"] == "skipped"
    assert check_named(verdict, "typecheck")["status"] == "skipped"
    assert verdict["verdict"] == "pass", verdict["summary"]


def test_no_checks_ran_needs_changes_when_required(tmp_path):
    ws = make_workspace(tmp_path)
    policy = VerificationPolicy(
        timeout=60, run_tests=False, run_lint=False, run_typecheck=False,
        run_compile=False, run_security=False)
    verdict = IndependentVerifier(ws, policy=policy).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict["verdict"] == "needs_changes"
    assert any(f["category"] == "verification_coverage"
               for f in verdict["findings"])


def test_missing_workspace_fails_without_crashing(tmp_path):
    verdict = IndependentVerifier(tmp_path / "nope", policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict["verdict"] == "fail"
    assert verdict["clean_copy"] is False
    assert validate_verdict(verdict)


# ----------------------------------------------------------------------
# Evidence verification
# ----------------------------------------------------------------------

def test_good_ledger_passes_and_claims_checked(tmp_path):
    ws = make_workspace(tmp_path)
    ledger = EvidenceLedger(tmp_path / "evidence.jsonl")
    ledger.record("tests pass", artifacts=[artifact_ref(ws / "app.py")],
                  commands=[["pytest", "-q"]])
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF,
        evidence_ledger_path=tmp_path / "evidence.jsonl")
    assert verdict["verdict"] == "pass", verdict["summary"]
    assert verdict["evidence"]["ledger_chain_ok"] is True
    assert verdict["evidence"]["claims_checked"] == 1
    assert verdict["evidence"]["problems"] == []


def test_tampered_ledger_detected(tmp_path):
    ws = make_workspace(tmp_path)
    ledger_path = tmp_path / "evidence.jsonl"
    ledger = EvidenceLedger(ledger_path)
    ledger.record("tests pass", commands=[["pytest", "-q"]])
    ledger.record("lint clean")
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[0])
    entry["claim"] = "tests pass (edited after the fact)"
    lines[0] = json.dumps(entry)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF, evidence_ledger_path=ledger_path)
    assert verdict["evidence"]["ledger_chain_ok"] is False
    assert verdict["evidence"]["problems"]
    assert verdict["verdict"] == "fail"
    assert check_named(verdict, "evidence")["status"] == "fail"


def test_artifact_hash_mismatch_needs_changes(tmp_path):
    ws = make_workspace(tmp_path)
    ledger_path = tmp_path / "evidence.jsonl"
    ledger = EvidenceLedger(ledger_path)
    ledger.record("app.py as reviewed",
                  artifacts=[artifact_ref(ws / "app.py")])
    (ws / "app.py").write_text(
        "def add(a, b):\n    return a + b  # changed after evidence\n",
        encoding="utf-8")
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF, evidence_ledger_path=ledger_path)
    assert verdict["evidence"]["ledger_chain_ok"] is True
    assert any("hash mismatch" in p
               for p in verdict["evidence"]["problems"])
    assert verdict["verdict"] == "needs_changes"


def test_missing_ledger_is_a_problem(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF,
        evidence_ledger_path=tmp_path / "absent.jsonl")
    assert verdict["evidence"]["ledger_chain_ok"] is False
    assert verdict["verdict"] == "needs_changes"


# ----------------------------------------------------------------------
# Verdict binding / tamper evidence
# ----------------------------------------------------------------------

def test_diff_change_invalidates_verdict(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert verdict_valid_for(verdict, GOOD_DIFF)
    assert verdict_accepts(verdict, GOOD_DIFF)
    changed = GOOD_DIFF.replace("a + b", "a + b + 1")
    assert not verdict_valid_for(verdict, changed)
    assert not verdict_accepts(verdict, changed)
    assert not verdict_valid_for(verdict, None)


def test_tampered_verdict_detected(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF)
    assert validate_verdict(verdict)
    forged = dict(verdict, summary="pass: everything is fine, trust me")
    assert not validate_verdict(forged)
    assert not verdict_valid_for(forged, GOOD_DIFF)
    flipped = dict(verdict, verdict="fail")
    assert not validate_verdict(flipped)
    assert not validate_verdict({"schema": "nova.verification.verdict/1"})
    assert not validate_verdict(None)


# ----------------------------------------------------------------------
# Diff review
# ----------------------------------------------------------------------

RISKY_DIFF = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1,1 +1,8 @@\n"
    " import subprocess\n"
    "+import pickle\n"
    "+value = eval(user_input)\n"
    "+subprocess.run(cmd, shell=True)\n"
    "+data = pickle.loads(blob)\n"
    "+api_key = \"sk-live-1234567890abcdef\"\n"
    "+# TODO: remove this before shipping\n"
    "+exec(code)\n"
)


def test_risky_diff_findings(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=RISKY_DIFF)
    assert verdict["verdict"] == "needs_changes"
    by_category = {}
    for finding in verdict["findings"]:
        by_category.setdefault(finding["category"], []).append(finding)
    assert by_category["code_execution"][0]["severity"] == "high"
    assert by_category["shell_injection"][0]["severity"] == "high"
    assert by_category["unsafe_deserialization"][0]["severity"] == "high"
    assert by_category["hardcoded_secret"][0]["severity"] == "critical"
    assert by_category["incomplete_work"][0]["severity"] == "low"
    assert check_named(verdict, "security")["status"] == "fail"
    # The secret value itself never appears in the verdict.
    assert "sk-live-1234567890abcdef" not in json.dumps(verdict)


def test_removed_risky_code_is_not_flagged():
    diff = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
        "@@ -1,2 +1,1 @@\n-value = eval(user_input)\n value = 1\n")
    assert review_diff(diff, POLICY) == []


def test_deleted_test_flagged_high(tmp_path):
    ws = make_workspace(tmp_path)
    diff = (
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "deleted file mode 100644\n"
        "--- a/tests/test_app.py\n"
        "+++ /dev/null\n"
        "@@ -1,4 +0,0 @@\n"
        "-from app import add\n"
        "-\n"
        "-def test_add():\n"
        "-    assert add(2, 3) == 5\n")
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=diff)
    deleted = [f for f in verdict["findings"]
               if f["category"] == "deleted_tests"]
    assert deleted and deleted[0]["severity"] == "high"
    assert verdict["verdict"] == "needs_changes"


def test_weakened_tests_flagged():
    diff = (
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "--- a/tests/test_app.py\n+++ b/tests/test_app.py\n"
        "@@ -1,5 +1,4 @@\n"
        " def test_add():\n"
        "-    assert add(2, 3) == 5\n"
        "-    assert add(0, 0) == 0\n"
        "+    assert add(2, 3) == 5\n"
        "     assert add(1, 1) == 2\n")
    findings = review_diff(diff, POLICY)
    weakened = [f for f in findings if f["category"] == "weakened_tests"]
    assert weakened and weakened[0]["severity"] == "high"


def test_permission_widening_and_oversize_diff():
    diff = (
        "diff --git a/run.sh b/run.sh\n"
        "old mode 100644\nnew mode 100777\n"
        "--- a/run.sh\n+++ b/run.sh\n@@ -1 +1 @@\n-echo hi\n+echo yo\n")
    findings = review_diff(diff, POLICY)
    assert any(f["category"] == "permission_widening"
               and f["severity"] == "high" for f in findings)

    small = VerificationPolicy(timeout=60, max_diff_chars=50,
                               max_diff_lines=3)
    findings = review_diff(GOOD_DIFF, small)
    assert any(f["category"] == "diff_size" for f in findings)


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_git_diff_derived_including_untracked(tmp_path):
    ws = make_workspace(tmp_path)
    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    # Untracked candidate file with risky code: git diff alone would
    # miss it; the verifier must still review it.
    (ws / "evil.py").write_text("value = eval(payload)\n", encoding="utf-8")
    verdict = IndependentVerifier(ws, policy=POLICY).verify()
    assert any(f["category"] == "code_execution" and f["file"] == "evil.py"
               for f in verdict["findings"])
    assert verdict["verdict"] == "needs_changes"
    assert verdict["source_unchanged"] is True


def test_no_git_no_diff_binds_to_fingerprint(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify()
    assert verdict["diff_hash"] == verdict["workspace_fingerprint_before"]
    assert verdict["verdict"] == "pass", verdict["summary"]
    assert check_named(verdict, "security")["status"] == "skipped"


# ----------------------------------------------------------------------
# Defect reproduction gating
# ----------------------------------------------------------------------

VALID_DEFECT = {
    "title": "add() overflows on large ints",
    "severity": "high",
    "reproduced": True,
    "failing_test_artifact": {
        "path": "tests/test_app.py",
        "command": ["python", "-m", "pytest", "tests/test_app.py", "-q"],
        "exit_code": 1,
        "output_excerpt": "FAILED tests/test_app.py::test_big - assert ...",
    },
}


def test_defect_validation_gating():
    assert validate_defect(VALID_DEFECT) == []
    assert defect_counts(VALID_DEFECT)

    unreproduced = dict(VALID_DEFECT, reproduced=False)
    assert validate_defect(unreproduced)
    assert not defect_counts(unreproduced)

    no_artifact = {"title": "looks wrong", "reproduced": True}
    assert any("artifact" in e for e in validate_defect(no_artifact))

    passing = json.loads(json.dumps(VALID_DEFECT))
    passing["failing_test_artifact"]["exit_code"] = 0
    assert any("exit_code is 0" in e for e in validate_defect(passing))

    incomplete = json.loads(json.dumps(VALID_DEFECT))
    del incomplete["failing_test_artifact"]["output_excerpt"]
    assert validate_defect(incomplete)

    assert validate_defect("not a defect")
    assert reproduced_defects([VALID_DEFECT, unreproduced, no_artifact]) == \
        [VALID_DEFECT]


def test_defects_annotated_in_verdict(tmp_path):
    ws = make_workspace(tmp_path)
    verdict = IndependentVerifier(ws, policy=POLICY).verify(
        candidate_diff=GOOD_DIFF,
        defects=[VALID_DEFECT, {"title": "hunch", "reproduced": False}])
    assert verdict["defects"][0]["valid"] is True
    assert verdict["defects"][0]["validation_errors"] == []
    assert verdict["defects"][1]["valid"] is False
    assert verdict["defects"][1]["validation_errors"]
    assert validate_verdict(verdict)


def test_policy_validation():
    with pytest.raises(ValueError):
        VerificationPolicy(timeout=0)
    with pytest.raises(ValueError):
        VerificationPolicy(blocking_severities=("blocker",))
    policy = VerificationPolicy(blocking_severities=["HIGH", "low"])
    assert policy.blocking_severities == ("high", "low")
    assert policy.is_blocking("low")
    assert not VerificationPolicy().is_blocking("medium")
