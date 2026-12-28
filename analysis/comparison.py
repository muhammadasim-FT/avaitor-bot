"""Chronological model comparison against the historical-frequency baseline.

Models are never given shuffled data. Every forecast for round ``i`` uses only
rounds before ``i``; learned models are fitted on the earlier training part and
scored on the later part.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats

from engine.predictor import baseline_probability

MIN_ROUNDS = 200
TRAIN_FRACTION = 0.7
ROLLING = 50
PRIOR_STRENGTH = 20
LAGS = 5
CONTEXT = 10
RANDOM_FOREST_MIN_TRAIN = 1000
EPSILON = 1e-6
BASELINE = "historical_frequency"
MODEL_COUNT = 4


def _features(logs: np.ndarray, hits: np.ndarray, start: int) -> np.ndarray:
    """One row per round from ``start``, built from the rounds before it."""
    return np.array(
        [
            [
                *logs[i - LAGS : i],
                logs[i - CONTEXT : i].mean(),
                hits[i - CONTEXT : i].mean(),
            ]
            for i in range(start, len(logs))
        ]
    )


def logistic_regression(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, *, ridge: float = 10.0
) -> np.ndarray:
    """L2-regularised logistic regression by Newton's method (NumPy only)."""
    design = np.column_stack([np.ones(len(train_x)), train_x])
    penalty = np.diag([0.0] + [ridge] * train_x.shape[1])
    weights = np.zeros(design.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(design @ weights, -30, 30)))
        gradient = design.T @ (p - train_y) + penalty @ weights
        hessian = (design * (p * (1 - p))[:, None]).T @ design + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-8:
            break
    scores = np.column_stack([np.ones(len(test_x)), test_x]) @ weights
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))


def _random_forest(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
) -> np.ndarray:
    # Imported here: scikit-learn may be absent or blocked by Windows policy.
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=50, random_state=0)
    return model.fit(train_x, train_y).predict_proba(test_x)[:, 1]


def forecasts(
    history: Sequence[float], target: float, house_edge: float
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, str]]:
    """Return test-period forecasts per model, the outcomes, and skipped models."""
    values = np.asarray(history, dtype=float)
    hits = (values >= target).astype(float)
    split = int(len(values) * TRAIN_FRACTION)
    index = np.arange(split, len(values))
    cumulative = np.concatenate([[0.0], np.cumsum(hits)])
    prior = baseline_probability(target, house_edge)
    predictions = {
        BASELINE: cumulative[index] / index,
        "rolling_50": (cumulative[index] - cumulative[index - ROLLING]) / ROLLING,
        "bayesian": (cumulative[index] + prior * PRIOR_STRENGTH)
        / (index + PRIOR_STRENGTH),
    }
    skipped: dict[str, str] = {}

    features = _features(np.log(values), hits, CONTEXT)
    train_x, test_x = features[: split - CONTEXT], features[split - CONTEXT :]
    train_y = hits[CONTEXT:split]
    if len(set(train_y)) < 2:
        skipped["logistic_regression"] = "training data has only one outcome"
        skipped["random_forest"] = "training data has only one outcome"
    else:
        predictions["logistic_regression"] = logistic_regression(train_x, train_y, test_x)
        if len(train_y) < RANDOM_FOREST_MIN_TRAIN:
            skipped["random_forest"] = (
                f"needs {RANDOM_FOREST_MIN_TRAIN} training rounds, has {len(train_y)}"
            )
        else:
            try:
                predictions["random_forest"] = _random_forest(train_x, train_y, test_x)
            except ImportError as exc:
                skipped["random_forest"] = f"scikit-learn could not be loaded: {exc}"
    return predictions, hits[split:], skipped


def compare_models(
    history: Sequence[float], targets: Sequence[float], house_edge: float
) -> dict[str, Any]:
    if len(history) < MIN_ROUNDS:
        return {
            "status": "INSUFFICIENT_DATA",
            "sample_size": len(history),
            "needed": MIN_ROUNDS,
        }
    # Many model/target pairs are tried, so demand stronger evidence from each.
    threshold = 0.05 / (MODEL_COUNT * len(targets))
    by_target: dict[str, Any] = {}
    for target in targets:
        predictions, outcomes, skipped = forecasts(history, target, house_edge)
        baseline_error = (predictions[BASELINE] - outcomes) ** 2
        models: dict[str, Any] = {}
        for name, predicted in predictions.items():
            p = np.clip(predicted, EPSILON, 1 - EPSILON)
            error = (predicted - outcomes) ** 2
            entry = {
                "brier": float(error.mean()),
                "log_loss": float(
                    -(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)).mean()
                ),
                "calibration_gap": float(predicted.mean() - outcomes.mean()),
            }
            if name != BASELINE:
                gain = baseline_error - error
                p_value = (
                    float(stats.ttest_1samp(gain, 0.0, alternative="greater").pvalue)
                    if gain.std() > 0
                    else 1.0
                )
                entry["p_value_vs_baseline"] = p_value
                entry["beats_baseline"] = bool(gain.mean() > 0 and p_value < threshold)
            models[name] = entry
        by_target[f"{target:g}"] = {
            "test_rounds": len(outcomes),
            "models": models,
            "skipped": skipped,
        }
    return {"status": "OK", "sample_size": len(history), "targets": by_target}


def any_model_beats_baseline(performance: dict[str, Any], target: float) -> bool:
    models = performance.get("targets", {}).get(f"{target:g}", {}).get("models", {})
    return any(m.get("beats_baseline") for m in models.values())
