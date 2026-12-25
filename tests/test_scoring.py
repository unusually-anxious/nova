from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nova.config import ScoringWeights
from nova.scoring import clamp01, score_task


def test_clamp01():
    assert clamp01(-0.5) == 0.0
    assert clamp01(0.4) == 0.4
    assert clamp01(1.3) == 1.0
    with pytest.raises(ValueError):
        clamp01(float("nan"))


def test_max_cost_yields_zero():
    w = ScoringWeights()
    assert score_task(w, P=1.0, U=1.0, V=1.0, S=1.0, C=1.0) == 0.0


def test_zero_cost_max_positives_yield_one():
    w = ScoringWeights()
    assert score_task(w, 1.0, 1.0, 1.0, 1.0, 0.0) == pytest.approx(1.0)


def test_ordering_higher_positive_ranks_higher_at_fixed_cost():
    w = ScoringWeights()
    high = score_task(w, P=0.9, U=0.8, V=0.7, S=1.0, C=0.2)
    low = score_task(w, P=0.3, U=0.2, V=0.1, S=1.0, C=0.2)
    assert high > low


def test_ordering_higher_cost_ranks_lower_at_fixed_positives():
    w = ScoringWeights()
    cheap = score_task(w, P=0.6, U=0.5, V=0.5, S=0.8, C=0.1)
    costly = score_task(w, P=0.6, U=0.5, V=0.5, S=0.8, C=0.8)
    assert cheap > costly


@settings(max_examples=300, deadline=None)
@given(
    st.tuples(
        st.floats(-2, 2), st.floats(-2, 2), st.floats(-2, 2),
        st.floats(-2, 2), st.floats(-2, 2),
    )
)
def test_score_always_in_unit_range(components):
    w = ScoringWeights()
    score = score_task(w, *components)
    assert 0.0 <= score <= 1.0


@settings(max_examples=200, deadline=None)
@given(
    st.floats(0, 1), st.floats(0, 1), st.floats(0, 1), st.floats(0, 1),
    st.floats(0, 0.9),
    st.floats(0, 1), st.floats(0, 1), st.floats(0, 1), st.floats(0, 1),
)
def test_monotone_in_each_positive_component(p1, u1, v1, s1, c, p2, u2, v2, s2):
    """Dominance in every positive component must not decrease the score."""
    w = ScoringWeights()
    base = score_task(w, p1, u1, v1, s1, c)
    dominated = score_task(
        w, max(p1, p2), max(u1, u2), max(v1, v2), max(s1, s2), c
    )
    assert dominated >= base - 1e-12
