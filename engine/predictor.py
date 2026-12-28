"""Descriptive probability estimates with uncertainty. No prediction claim.

``P(crash >= target)`` is estimated as the historical frequency with a 95%
Wilson interval, and shown beside a theoretical baseline ``(1 - edge) / target``.
Rounds should be treated as independent random outcomes, so the estimate is a
summary of the past, not knowledge of the next round.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class Estimate:
    target: float
    observations: int
    hits: int
    probability: float
    lower: float
    upper: float
    baseline: float

    @property
    def expected_value(self) -> float:
        """Estimated profit per unit staked when cashing out at ``target``."""
        return self.probability * self.target - 1.0

    @property
    def expected_value_lower(self) -> float:
        return self.lower * self.target - 1.0


@dataclass(frozen=True, slots=True)
class Calibration:
    """Chronological forecast accuracy. Lower Brier score is better."""

    target: float
    predictions: int
    estimate_brier: float
    baseline_brier: float
    mean_predicted: float
    observed_rate: float


def wilson_interval(hits: int, total: int, z: float = Z_95) -> tuple[float, float]:
    if total <= 0 or not 0 <= hits <= total:
        raise ValueError("require total > 0 and 0 <= hits <= total.")
    p = hits / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def baseline_probability(target: float, house_edge: float) -> float:
    return min(1.0, (1.0 - house_edge) / target)


def estimate(history: Sequence[float], target: float, house_edge: float) -> Estimate:
    """Estimate one target from a non-empty history."""
    total = len(history)
    hits = sum(1 for value in history if value >= target)
    lower, upper = wilson_interval(hits, total)
    return Estimate(
        target=target,
        observations=total,
        hits=hits,
        probability=hits / total,
        lower=lower,
        upper=upper,
        baseline=baseline_probability(target, house_edge),
    )


def calibrate(
    history: Sequence[float], target: float, house_edge: float, min_history: int
) -> Calibration | None:
    """Score each forecast made using only the rounds that preceded it."""
    start = max(1, min_history)
    if len(history) <= start:
        return None
    hits = sum(1 for value in history[:start] if value >= target)
    baseline = baseline_probability(target, house_edge)
    predicted = observed = estimate_error = baseline_error = 0.0
    for index in range(start, len(history)):
        probability = hits / index
        outcome = 1.0 if history[index] >= target else 0.0
        predicted += probability
        observed += outcome
        estimate_error += (probability - outcome) ** 2
        baseline_error += (baseline - outcome) ** 2
        hits += int(outcome)
    count = len(history) - start
    return Calibration(
        target=target,
        predictions=count,
        estimate_brier=estimate_error / count,
        baseline_brier=baseline_error / count,
        mean_predicted=predicted / count,
        observed_rate=observed / count,
    )
