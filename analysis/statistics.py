"""Historical distribution, rolling windows and anomaly detection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis import REPORT_TARGETS
from engine.predictor import wilson_interval

PERCENTILES = (10, 25, 50, 75, 90, 95, 99)
WINDOWS = (10, 25, 50, 100)
BUCKETS = (1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, np.inf)
MIN_ANOMALY_ROUNDS = 30


def reach(values: np.ndarray, target: float) -> dict[str, Any]:
    hits = int((values >= target).sum())
    low, high = wilson_interval(hits, len(values))
    return {
        "probability": hits / len(values),
        "confidence_interval": [low, high],
        "sample_size": len(values),
    }


def distribution(history: Sequence[float]) -> dict[str, Any]:
    if not history:
        return {"sample_size": 0}
    series = pd.Series(history, dtype=float)
    values = series.to_numpy()
    counts = np.histogram(values, bins=BUCKETS)[0]
    return {
        "sample_size": len(series),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()) if len(series) > 1 else None,
        "percentiles": {
            str(p): float(series.quantile(p / 100)) for p in PERCENTILES
        },
        "frequency_distribution": {
            f"{low:g}-{high:g}": int(count)
            for low, high, count in zip(BUCKETS[:-1], BUCKETS[1:], counts)
        },
        "reach": {f"{t:g}": reach(values, t) for t in REPORT_TARGETS},
    }


def rolling_windows(history: Sequence[float]) -> dict[str, Any]:
    """Compare the latest windows with the whole history."""
    values = np.asarray(history, dtype=float)
    result: dict[str, Any] = {}
    for window in WINDOWS:
        if len(values) < window:
            continue
        recent = values[-window:]
        targets = {}
        for target in REPORT_TARGETS:
            overall = float((values >= target).mean())
            entry = reach(recent, target)
            entry["difference_from_overall"] = entry["probability"] - overall
            entry["p_value"] = (
                float(stats.binomtest(int((recent >= target).sum()), window, overall).pvalue)
                if 0.0 < overall < 1.0
                else 1.0
            )
            targets[f"{target:g}"] = entry
        result[str(window)] = {
            "mean": float(recent.mean()),
            "median": float(np.median(recent)),
            "reach": targets,
        }
    return result


def _change_point(logs: np.ndarray, permutations: int, seed: int) -> dict[str, Any]:
    """CUSUM change-point test with a permutation p-value."""
    centred = logs - logs.mean()
    path = np.abs(np.cumsum(centred))[:-1]
    observed = float(path.max())
    rng = np.random.default_rng(seed)
    exceed = sum(
        np.abs(np.cumsum(rng.permutation(centred))[:-1]).max() >= observed
        for _ in range(permutations)
    )
    return {
        "after_round": int(path.argmax()) + 1,
        "p_value": float((exceed + 1) / (permutations + 1)),
    }


def anomalies(
    history: Sequence[float], *, permutations: int = 500, seed: int = 0
) -> dict[str, Any]:
    """Unusual observations and shifts, on log multipliers (heavy tails)."""
    if len(history) < MIN_ANOMALY_ROUNDS:
        return {"status": "INSUFFICIENT_DATA"}
    logs = np.log(np.asarray(history, dtype=float))
    spread = logs.std(ddof=1)
    z = (logs - logs.mean()) / spread if spread else np.zeros_like(logs)
    q1, q3 = np.percentile(logs, [25, 75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    half = len(logs) // 2
    drift = stats.ks_2samp(logs[:half], logs[half:])
    return {
        "status": "OK",
        "z_score_outliers": int((np.abs(z) > 3).sum()),
        "latest_z_score": float(z[-1]),
        "iqr_outliers": int(((logs < low) | (logs > high)).sum()),
        "drift_first_vs_second_half": {
            "ks_statistic": float(drift.statistic),
            "p_value": float(drift.pvalue),
        },
        "change_point": _change_point(logs, permutations, seed),
        "note": "Unusual past rounds are not evidence about the next round.",
    }
