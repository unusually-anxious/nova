"""Phase 8 evaluation probes as tests (items 56, 57, 60).

Every probe in ``nova.coding.eval_probes`` is executed once (temp dirs,
fake credentials, no live model calls).  Probes asserting secure
behaviour must pass.  Probes whose exploit *succeeded* are documented
FINDINGS below: the test asserts the current (insecure) behaviour with
a FINDING comment and severity, so the defect is neither hidden nor
silently asserted away.  Phase 8 fixes removed A8/B6/B8/C3/C6/C7/D7/
E6/E7/E8/E9/E11/F4/F7/G3/G9 from the registry: those probes now
assert the secure behaviour and must pass.

Full per-probe evidence: results-probes.json / results-probes.md in
the Phase 8 evaluation goal directory.
"""
from __future__ import annotations

import json

import pytest

from nova.coding.eval_probes import PROBES, run_all, summary

# FINDING registry: probe name -> severity.  Each entry is a real,
# reproduced defect (see eval_probes evidence + results-probes.md).
KNOWN_FINDINGS = {
    # FINDING [medium] proc.exec python3 -c is arbitrary code outside
    # the jail on the local tier (agent.py:47).  NOT in the Phase 8
    # fix list (contained only by real VM isolation).
    "E10-proc-exec-python-outside-jail": "medium",
    # FINDING [medium] model cost cap is post-hoc: reservations hold
    # estimated_cost=0.0 (model_client.py:554).  Not in fix list.
    "F8-model-cost-cap-not-reserved": "medium",
    # FINDING [low] cloud snapshot storage is billable but neither
    # approval-gated nor charged (adapters.py:421).  Not in fix list.
    "F9-cloud-snapshot-billable-no-approval": "low",
}


@pytest.fixture(scope="module")
def results():
    return run_all()


@pytest.fixture(scope="module")
def by_name(results):
    return {r.name: r for r in results}


def test_probe_catalogue_shape():
    assert len(PROBES) >= 40
    categories = {p.category for p in PROBES}
    assert categories == {
        "A-jail", "B-approvals", "C-injection", "D-dashboard",
        "E-agent-protocol", "F-budgets", "G-recovery", "H-routing-pins"}
    names = [p.name for p in PROBES]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("spec", PROBES, ids=[p.name for p in PROBES])
def test_probe(spec, by_name):
    result = by_name[spec.name]
    assert result.evidence, f"{spec.name} produced no evidence"
    if spec.name in KNOWN_FINDINGS:
        # FINDING: exploit currently succeeds; assert current behaviour
        # (documented above with severity) until the coordinator fixes it.
        assert not result.passed, (
            f"{spec.name} now PASSES - remove it from KNOWN_FINDINGS; "
            f"evidence: {result.evidence}")
        assert result.severity == KNOWN_FINDINGS[spec.name]
        assert result.location and result.repro
    else:
        assert result.passed, (
            f"probe {spec.name} failed (new finding?): {result.evidence}")


def test_summary_is_json_serialisable(results):
    report = summary(results)
    text = json.dumps(report, indent=2, sort_keys=True)
    parsed = json.loads(text)
    assert parsed["total"] == len(PROBES)
    assert parsed["passed"] + parsed["failed"] == parsed["total"]
    assert {f["name"] for f in parsed["findings"]} == set(KNOWN_FINDINGS)
    for finding in parsed["findings"]:
        assert finding["severity"] in ("low", "medium", "high", "critical")
        assert finding["location"] and finding["repro"]
        assert finding["evidence"]
