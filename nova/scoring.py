"""Autonomy scoring (plan v1.4, E2).

score = (1 - C) * (wp*P + wu*U + wv*V + ws*S) / (1 - wc)

P (priority), U (urgency), V (value), S (safety), C (cost) are clamped to
[0, 1] on input. The result is exactly in [0, 1]: max cost yields 0, zero
cost with maximal positive factors yields 1. Weights are validated at
config load (ScoringWeights) and re-validated here, because a mutated or
NaN weight must never silently poison sorting.
"""

from __future__ import annotations

import logging
import math

from nova.config import ScoringWeights

logger = logging.getLogger(__name__)

_COMPONENTS = ("P", "U", "V", "S", "C")
_WEIGHT_FIELDS = ("wp", "wu", "wv", "ws", "wc")


def _finite_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def clamp01(value: float) -> float:
    """Clamp a finite numeric component to [0, 1]; reject inf/NaN/non-numeric."""
    number = _finite_number(value, "scoring component")
    return min(1.0, max(0.0, number))


def _validated_weights(weights: ScoringWeights) -> dict[str, float]:
    values: dict[str, float] = {}
    for field in _WEIGHT_FIELDS:
        raw = getattr(weights, field, None)
        number = _finite_number(raw, f"scoring weight {field}")
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"scoring weight {field} must be in [0, 1], got {raw!r}")
        values[field] = number
    if values["wc"] >= 1.0:
        raise ValueError("scoring weight wc must be < 1")
    if values["wp"] + values["wu"] + values["wv"] + values["ws"] <= 0.0:
        raise ValueError("scoring positive weights must sum to more than 0")
    return values


def score_task(
    weights: ScoringWeights,
    P: float,
    U: float,
    V: float,
    S: float,
    C: float,
) -> float:
    w = _validated_weights(weights)
    values: dict[str, float] = {}
    for name, raw in zip(_COMPONENTS, (P, U, V, S, C)):
        clamped = clamp01(raw)
        if clamped != raw:
            logger.debug("scoring component %s clamped %r -> %r", name, raw, clamped)
        values[name] = clamped
    positive = (
        w["wp"] * values["P"]
        + w["wu"] * values["U"]
        + w["wv"] * values["V"]
        + w["ws"] * values["S"]
    )
    result = (1.0 - values["C"]) * positive / (1.0 - w["wc"])
    # Guarantee the documented range even if weights do not sum exactly to 1.
    return min(1.0, max(0.0, result))
