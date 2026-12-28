"""Hypothetical performance of cash-out targets and simple entry rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from analysis.statistics import reach

SESSION_ROUNDS = 20
SAMPLE_SIZES = (100, 500)

ENTRY_RULES: dict[str, Callable[[np.ndarray, float], bool]] = {
    "every_round": lambda past, target: True,
    "after_one_below_2x": lambda past, target: past[-1] < 2.0,
    "after_three_below_2x": lambda past, target: bool((past[-3:] < 2.0).all()),
    "when_history_shows_edge": lambda past, target: (past >= target).mean() * target > 1.0,
}


def net_returns(
    crashes: np.ndarray, target: float, payout_fee: float
) -> np.ndarray:
    """Profit per unit stake: winnings (less any fee) or the lost stake."""
    return np.where(crashes >= target, (target - 1.0) * (1.0 - payout_fee), -1.0)


def performance(returns: np.ndarray) -> dict[str, Any]:
    if not len(returns):
        return {"bets": 0}
    equity = np.concatenate([[0.0], np.cumsum(returns)])
    longest = current = 0
    for value in returns:
        current = current + 1 if value < 0 else 0
        longest = max(longest, current)
    wins = int((returns > 0).sum())
    sessions = [
        float(returns[i : i + SESSION_ROUNDS].sum())
        for i in range(0, len(returns) - SESSION_ROUNDS + 1, SESSION_ROUNDS)
    ]
    return {
        "bets": len(returns),
        "wins": wins,
        "losses": len(returns) - wins,
        "net_units": float(equity[-1]),
        "expected_value_per_unit": float(returns.mean()),
        "max_drawdown_units": float((np.maximum.accumulate(equity) - equity).max()),
        "longest_losing_streak": longest,
        "session_returns": (
            {
                "sessions": len(sessions),
                "session_rounds": SESSION_ROUNDS,
                "p5": float(np.percentile(sessions, 5)),
                "median": float(np.median(sessions)),
                "p95": float(np.percentile(sessions, 95)),
            }
            if sessions
            else None
        ),
    }


def evaluate_strategies(
    history: Sequence[float],
    targets: Sequence[float],
    *,
    min_history: int,
    payout_fee: float = 0.0,
) -> dict[str, Any]:
    """Replay every rule on rounds after the first ``min_history``."""
    values = np.asarray(history, dtype=float)
    start = max(3, min_history)
    if len(values) <= start:
        return {"status": "INSUFFICIENT_DATA", "sample_size": len(values)}
    result: dict[str, Any] = {}
    for target in targets:
        rules = {}
        for name, rule in ENTRY_RULES.items():
            entered = [i for i in range(start, len(values)) if rule(values[:i], target)]
            rules[name] = performance(net_returns(values[entered], target, payout_fee))
        baseline = rules["every_round"]["expected_value_per_unit"]
        for name, entry in rules.items():
            if name != "every_round" and entry["bets"]:
                entry["ev_above_every_round"] = entry["expected_value_per_unit"] - baseline
        sensitivity = {}
        for size in (*SAMPLE_SIZES, len(values)):
            if size > len(values):
                continue
            estimate = reach(values[-size:], target)
            win = target - 1.0
            sensitivity[str(size)] = {
                "expected_value_interval": [
                    p * win * (1 - payout_fee) - (1 - p)
                    for p in estimate["confidence_interval"]
                ]
            }
        result[f"{target:g}"] = {"rules": rules, "sensitivity": sensitivity}
    return {"status": "OK", "payout_fee": payout_fee, "targets": result}
