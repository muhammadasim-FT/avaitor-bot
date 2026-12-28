from __future__ import annotations

import random
from datetime import timedelta

from database.models import Round, VerificationStatus
from engine.signals import consecutive_runs, evaluate_signals, rolling_stats
from tests.replay import START

TARGETS = (1.5, 2.0, 3.0)


def _independent(count: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [max(1.0, 0.97 / (1.0 - rng.random())) for _ in range(count)]


def test_independent_rounds_show_no_signal() -> None:
    results = evaluate_signals([_independent(5000, 1)], TARGETS)
    assert results
    assert not [r for r in results if r.holds_up]


def test_planted_dependence_is_detected() -> None:
    rng = random.Random(2)
    values = [1.2]
    for _ in range(3000):
        chance = 0.9 if values[-1] < 2.0 else 0.1
        values.append(5.0 if rng.random() < chance else 1.2)
    found = [r for r in evaluate_signals([values], (2.0,)) if r.holds_up]
    assert "previous round below 2x" in {r.signal for r in found}


def test_small_samples_never_hold_up() -> None:
    results = evaluate_signals([[1.2, 5.0] * 10], TARGETS)
    assert not [r for r in results if r.holds_up]
    assert evaluate_signals([], TARGETS) == []


def test_missed_rounds_split_the_sequence() -> None:
    def record(second: int, crash: float) -> Round:
        start = START + timedelta(seconds=second)
        return Round(
            start_time=start,
            end_time=start + timedelta(seconds=5),
            crash_multiplier=crash,
            verification_status=VerificationStatus.VERIFIED,
        )

    rounds = [record(0, 1.1), record(10, 2.2), record(500, 3.3)]
    rounds.append(Round(start_time=START, verification_status=VerificationStatus.INCOMPLETE))
    rounds.append(record(510, 4.4))
    assert consecutive_runs(rounds) == [[1.1, 2.2], [3.3], [4.4]]


def test_rolling_stats_only_for_full_windows() -> None:
    stats = rolling_stats([float(i) for i in range(1, 31)])
    assert [(s.window, s.mean, s.median) for s in stats] == [(20, 20.5, 20.5)]
