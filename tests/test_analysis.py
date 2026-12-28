from __future__ import annotations

import json
import random
from datetime import timedelta
from pathlib import Path

import pytest

from analysis.comparison import compare_models
from analysis.evaluation import evaluate_strategies, net_returns, performance
from analysis.independence import independence_report
from analysis.report import LiveReporter, build_analysis, build_report, data_quality
from analysis.statistics import anomalies, distribution, rolling_windows
from config import StrategyConfig
from database.connection import Database
from engine.history import HistoryRow, import_history
from tests.replay import START

CONFIG = StrategyConfig()


def independent(count: int, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [max(1.0, round(0.97 / (1.0 - rng.random()), 2)) for _ in range(count)]


def dependent(count: int) -> list[float]:
    rng = random.Random(3)
    values = [1.2]
    for _ in range(count - 1):
        chance = 0.9 if values[-1] < 2.0 else 0.1
        values.append(5.0 if rng.random() < chance else 1.2)
    return values


def store(database: Database, values: list[float]) -> None:
    rows = [
        HistoryRow(None, START + timedelta(seconds=10 * i), START + timedelta(seconds=10 * i + 5), v)
        for i, v in enumerate(values)
    ]
    import_history(database, rows)


def test_distribution_and_rolling_windows() -> None:
    result = distribution([1.0, 1.5, 2.0, 12.0])
    assert result["median"] == 1.75
    assert result["reach"]["2"]["probability"] == 0.5
    assert sum(result["frequency_distribution"].values()) == 4
    assert distribution([]) == {"sample_size": 0}
    assert list(rolling_windows([2.0] * 30)) == ["10", "25"]


def test_change_point_finds_a_planted_shift() -> None:
    result = anomalies([1.2] * 100 + [8.0] * 100)
    assert result["change_point"]["after_round"] == 100
    assert result["change_point"]["p_value"] < 0.01
    assert result["drift_first_vs_second_half"]["p_value"] < 0.01
    assert anomalies([2.0] * 5)["status"] == "INSUFFICIENT_DATA"


def test_independence_tests_separate_random_from_dependent() -> None:
    assert "No evidence" in independence_report([independent(3000)])["conclusion"]
    assert "Possible dependence" in independence_report([dependent(3000)])["conclusion"]
    assert independence_report([[2.0] * 10])["status"] == "INSUFFICIENT_DATA"


def test_no_model_beats_baseline_on_independent_rounds() -> None:
    result = compare_models(independent(2000), (1.5, 2.0), 0.03)
    for target in result["targets"].values():
        # Skipped where scikit-learn cannot load (e.g. a Windows policy block).
        assert "random_forest" in {*target["models"], *target["skipped"]}
        assert not any(m.get("beats_baseline") for m in target["models"].values())


def test_model_exploiting_real_dependence_beats_baseline() -> None:
    models = compare_models(dependent(1000), (2.0,), 0.03)["targets"]["2"]
    assert models["models"]["logistic_regression"]["beats_baseline"]
    assert "random_forest" in models["skipped"]


def test_model_forecasts_ignore_future_rounds() -> None:
    from analysis.comparison import forecasts

    values = independent(400)
    changed = values[:-1] + [500.0]
    before, _, _ = forecasts(values, 2.0, 0.03)
    after, _, _ = forecasts(changed, 2.0, 0.03)
    for name in before:
        assert before[name] == pytest.approx(after[name])


def test_performance_metrics_and_payout_fee() -> None:
    import numpy as np

    returns = net_returns(np.array([3.0, 1.0, 1.0, 2.0]), 2.0, 0.1)
    result = performance(returns)
    assert returns.tolist() == pytest.approx([0.9, -1.0, -1.0, 0.9])
    assert result["longest_losing_streak"] == 2
    assert result["max_drawdown_units"] == pytest.approx(2.0)
    assert evaluate_strategies([2.0] * 3, (2.0,), min_history=50)["status"] == "INSUFFICIENT_DATA"


def test_data_quality_levels() -> None:
    assert data_quality(10, 0, 50) == "INSUFFICIENT"
    assert data_quality(100, 30, 50) == "POOR"
    assert data_quality(100, 0, 50) == "FAIR"
    assert data_quality(300, 0, 50) == "GOOD"


def test_empty_report_has_no_invented_numbers(database: Database) -> None:
    report = build_report(database, CONFIG)
    assert report["recommendation"] == "INSUFFICIENT_DATA"
    assert all(t["estimated_probability"] is None for t in report["targets"])


def test_report_skips_on_independent_data(database: Database) -> None:
    store(database, independent(400))
    report = build_report(database, CONFIG)
    assert (report["data_quality"], report["recommendation"]) == ("GOOD", "SKIP")
    json.dumps(report)
    json.dumps(build_analysis(database, CONFIG))


def test_live_reporter_logs_signal_with_its_outcome(
    database: Database, tmp_path: Path
) -> None:
    report, log = tmp_path / "report.json", tmp_path / "signals.jsonl"
    reporter = LiveReporter(database, CONFIG, report, log)
    reporter.round_verified(2.0)
    reporter.round_verified(3.5)
    reporter.close()
    assert json.loads(report.read_text())["recommendation"] == "INSUFFICIENT_DATA"
    assert [json.loads(line)["outcome"] for line in log.read_text().splitlines()] == [3.5]
