"""Testing Launch package: fixture, docs safety labelling, smoke script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_demo_fixture_has_intentional_bug():
    calc = (ROOT / "examples/testing-launch/demo-workspace/calc.py").read_text()
    assert "return a + b  # BUG" in calc
    assert (ROOT / "examples/testing-launch/demo-workspace/test_calc.py").exists()


def test_launch_docs_carry_safety_labelling():
    doc = (ROOT / "docs/TESTING_LAUNCH.md").read_text()
    for phrase in ("Gate, not sandbox", "localhost only",
                   "Testing readiness ≠ production readiness",
                   "push/install off", "127.0.0.1:8717"):
        assert phrase in doc


def test_smoke_script_covers_seven_requirements():
    src = (ROOT / "scripts/smoke_test.py").read_text()
    for i in range(1, 8):
        assert f'"{i} ' in src
    assert "--live" in src and "SKIP" in src
