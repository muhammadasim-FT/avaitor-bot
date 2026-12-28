"""Tests for dependence between consecutive rounds."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats

MIN_ROUNDS = 100
LAGS = 10
ALPHA = 0.01


def _autocorrelation(runs: list[np.ndarray]) -> dict[str, Any]:
    """Lag correlations using only pairs that were really consecutive."""
    every = np.concatenate(runs)
    mean, variance = every.mean(), every.var()
    values: dict[str, float] = {}
    q = 0.0
    lags = 0
    for lag in range(1, LAGS + 1):
        products = [
            (run[lag:] - mean) * (run[:-lag] - mean) for run in runs if len(run) > lag
        ]
        if not products or variance == 0:
            continue
        joined = np.concatenate(products)
        r = float(joined.mean() / variance)
        values[str(lag)] = r
        q += r * r * len(joined)
        lags += 1
    return {
        "coefficients": values,
        "ljung_box_q": q,
        "p_value": float(stats.chi2.sf(q, lags)) if lags else 1.0,
    }


def _runs_test(values: np.ndarray) -> dict[str, Any]:
    """Wald-Wolfowitz runs above and below the median."""
    median = np.median(values)
    above = values[values != median] > median
    n1 = int(above.sum())
    n2 = len(above) - n1
    if not n1 or not n2:
        return {"runs": None, "p_value": 1.0}
    runs = 1 + int((above[1:] != above[:-1]).sum())
    n = n1 + n2
    expected = 2 * n1 * n2 / n + 1
    variance = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    z = (runs - expected) / math.sqrt(variance)
    return {"runs": runs, "expected": expected, "p_value": math.erfc(abs(z) / math.sqrt(2))}


def _serial_dependence(runs: list[np.ndarray]) -> dict[str, Any]:
    """Is reaching 2x related to whether the previous round did?"""
    table = np.zeros((2, 2), dtype=int)
    for run in runs:
        for previous, current in zip(run[:-1], run[1:]):
            table[int(previous >= math.log(2)), int(current >= math.log(2))] += 1
    if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
        return {"p_value": 1.0}
    return {"p_value": float(stats.chi2_contingency(table).pvalue)}


def independence_report(sequences: Sequence[Sequence[float]]) -> dict[str, Any]:
    """``sequences`` are stretches of consecutive crash multipliers."""
    runs = [np.log(np.asarray(s, dtype=float)) for s in sequences if len(s)]
    total = sum(len(r) for r in runs)
    if total < MIN_ROUNDS:
        return {"status": "INSUFFICIENT_DATA", "sample_size": total, "needed": MIN_ROUNDS}
    tests = {
        "autocorrelation": _autocorrelation(runs),
        "runs_test": _runs_test(np.concatenate(runs)),
        "previous_2x_vs_next_2x": _serial_dependence(runs),
    }
    dependent = [name for name, t in tests.items() if t["p_value"] < ALPHA]
    return {
        "status": "OK",
        "sample_size": total,
        **tests,
        "conclusion": (
            f"Possible dependence ({', '.join(dependent)}); confirm on new rounds."
            if dependent
            else "No evidence of dependence between rounds."
        ),
    }
