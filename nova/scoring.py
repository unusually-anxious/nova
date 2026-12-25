"""Autonomy scoring (plan v1.4, E2).

score = (1 - C) * (wp*P + wu*U + wv*V + ws*S) / (1 - wc)

P (priority), U (urgency), V (value), S (safety), C (cost) are clamped to
[0, 1] on input. The result is exactly in [0, 1]: max cost yields 0, zero
cost with maximal positive factors yields 1. Validation of the weights
happens at config load (ScoringWeights), not at scoring time.
"""

from __future__ import annotations

import logging

from nova.config import ScoringWeights

logger = logging.getLogger(__name__)

_COMPONENTS = ("P", "U", "V", "S", "C")


def clamp01(value: float) -> float:
    if value != value:  # NaN
        raise ValueError("scoring component must not be NaN")
    return min(1.0, max(0.0, float(value)))


def score_task(
    weights: ScoringWeights,
    P: float,
    U: float,
    V: float,
    S: float,
    C: float,
) -> float:
    values: dict[str, float] = {}
    for name, raw in zip(_COMPONENTS, (P, U, V, S, C)):
        clamped = clamp01(raw)
        if clamped != raw:
            logger.debug("scoring component %s clamped %r -> %r", name, raw, clamped)
        values[name] = clamped
    positive = (
        weights.wp * values["P"]
        + weights.wu * values["U"]
        + weights.wv * values["V"]
        + weights.ws * values["S"]
    )
    return (1.0 - values["C"]) * positive / (1.0 - weights.wc)
