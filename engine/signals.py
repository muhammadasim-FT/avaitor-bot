"""Test whether any simple "signal" in past rounds changes the next outcome.

Each signal looks only at rounds *before* the one being scored. The hit rate
when a signal is on is compared with the hit rate when it is off. Because many
signal/target pairs are tried, some look good by luck, so a pair is reported as
holding up only if it passes a Bonferroni-corrected test and points the same
way in both the earlier and later half of the data.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from database.models import Round

MIN_SAMPLES = 30
ROLLING_WINDOWS = (20, 50, 100)
# A longer pause than this means rounds were missed in between.
MAX_ROUND_PAUSE_SECONDS = 60.0

SIGNALS: dict[str, tuple[int, Callable[[Sequence[float]], bool]]] = {
    "previous round below 2x": (1, lambda p: p[-1] < 2.0),
    "previous round 10x or more": (1, lambda p: p[-1] >= 10.0),
    "3 rounds in a row below 2x": (3, lambda p: max(p[-3:]) < 2.0),
    "3 rounds in a row 2x or more": (3, lambda p: min(p[-3:]) >= 2.0),
    "median of last 10 below 1.8x": (10, lambda p: statistics.median(p[-10:]) < 1.8),
}


@dataclass(frozen=True, slots=True)
class SignalResult:
    signal: str
    target: float
    on_rounds: int
    on_rate: float
    off_rounds: int
    off_rate: float
    p_value: float
    holds_up: bool
    active_now: bool


@dataclass(frozen=True, slots=True)
class RollingStats:
    window: int
    mean: float
    median: float


def consecutive_runs(rounds: Sequence[Round]) -> list[list[float]]:
    """Split verified rounds wherever something was missed between them."""
    runs: list[list[float]] = []
    previous_end = None
    for record in rounds:
        if record.crash_multiplier is None or record.end_time is None:
            previous_end = None
            continue
        if (
            previous_end is None
            or (record.start_time - previous_end).total_seconds()
            > MAX_ROUND_PAUSE_SECONDS
        ):
            runs.append([])
        runs[-1].append(record.crash_multiplier)
        previous_end = record.end_time
    return runs


def rolling_stats(history: Sequence[float]) -> list[RollingStats]:
    return [
        RollingStats(w, statistics.fmean(history[-w:]), statistics.median(history[-w:]))
        for w in ROLLING_WINDOWS
        if len(history) >= w
    ]


def _p_value(on_hits: int, on: int, off_hits: int, off: int) -> float:
    """Two-sided two-proportion z-test."""
    pooled = (on_hits + off_hits) / (on + off)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / on + 1 / off))
    if spread == 0.0:
        return 1.0
    return math.erfc(abs(on_hits / on - off_hits / off) / spread / math.sqrt(2))


def _difference(samples: Sequence[tuple[bool, bool]]) -> float:
    on = [hit for flag, hit in samples if flag]
    off = [hit for flag, hit in samples if not flag]
    return statistics.fmean(on) - statistics.fmean(off) if on and off else 0.0


def evaluate_signals(
    runs: Sequence[Sequence[float]], targets: Sequence[float]
) -> list[SignalResult]:
    """Score every signal against every target, in chronological order."""
    threshold = 0.05 / (len(SIGNALS) * len(targets))
    results: list[SignalResult] = []
    for name, (needed, rule) in SIGNALS.items():
        flagged = [
            (rule(run[max(0, i - needed) : i]), run[i])
            for run in runs
            for i in range(needed, len(run))
        ]
        latest = runs[-1] if runs else []
        active = len(latest) >= needed and rule(latest[-needed:])
        for target in targets:
            samples = [(flag, value >= target) for flag, value in flagged]
            on = [hit for flag, hit in samples if flag]
            off = [hit for flag, hit in samples if not flag]
            if not on or not off:
                continue
            p_value = _p_value(sum(on), len(on), sum(off), len(off))
            half = len(samples) // 2
            same_direction = _difference(samples[:half]) * _difference(samples[half:]) > 0
            results.append(
                SignalResult(
                    signal=name,
                    target=target,
                    on_rounds=len(on),
                    on_rate=statistics.fmean(on),
                    off_rounds=len(off),
                    off_rate=statistics.fmean(off),
                    p_value=p_value,
                    holds_up=min(len(on), len(off)) >= MIN_SAMPLES
                    and p_value < threshold
                    and same_direction,
                    active_now=active,
                )
            )
    return results
