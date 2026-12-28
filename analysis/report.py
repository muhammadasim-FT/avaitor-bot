"""Structured prediction report and the background reporter used while monitoring."""

from __future__ import annotations

import json
import logging
import queue
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analysis.comparison import any_model_beats_baseline, compare_models
from analysis.evaluation import evaluate_strategies
from analysis.independence import independence_report
from analysis.statistics import anomalies, distribution, rolling_windows
from config import StrategyConfig
from database.connection import Database
from database.models import VerificationStatus, list_rounds
from engine.predictor import wilson_interval
from engine.signals import consecutive_runs

LOGGER = logging.getLogger("aviator.analysis.report")
GOOD_ROUNDS = 200
MAX_INCOMPLETE_SHARE = 0.10


def _load(database: Database) -> tuple[list[float], list[list[float]], int]:
    with database.connection() as conn:
        rounds = list_rounds(conn)
    history = [
        r.crash_multiplier
        for r in rounds
        if r.verification_status is VerificationStatus.VERIFIED
        and r.crash_multiplier is not None
    ]
    incomplete = sum(r.verification_status is VerificationStatus.INCOMPLETE for r in rounds)
    return history, consecutive_runs(rounds), incomplete


def data_quality(verified: int, incomplete: int, min_history: int) -> str:
    if verified < min_history:
        return "INSUFFICIENT"
    if incomplete / (verified + incomplete) > MAX_INCOMPLETE_SHARE:
        return "POOR"
    return "GOOD" if verified >= GOOD_ROUNDS else "FAIR"


def build_report(
    database: Database, config: StrategyConfig, *, round_status: str = "WAITING"
) -> dict[str, Any]:
    history, _, incomplete = _load(database)
    quality = data_quality(len(history), incomplete, config.min_history_rounds)
    performance = compare_models(history, config.cash_out_targets, config.house_edge)

    targets = []
    with_edge = []
    for target in config.cash_out_targets:
        entry: dict[str, Any] = {
            "target": target,
            "estimated_probability": None,
            "confidence_interval": None,
            "sample_size": None,
        }
        if history:
            hits = sum(value >= target for value in history)
            low, high = wilson_interval(hits, len(history))
            entry.update(
                estimated_probability=hits / len(history),
                confidence_interval=[low, high],
                sample_size=len(history),
            )
            # Positive value even at the pessimistic end of the interval, and
            # a model that forecasts better than plain frequency out of sample.
            win = (target - 1.0) * (1.0 - config.payout_fee)
            if low * win - (1.0 - low) > 0 and any_model_beats_baseline(performance, target):
                with_edge.append(target)
        targets.append(entry)

    if quality == "INSUFFICIENT":
        recommendation = "INSUFFICIENT_DATA"
        explanation = (
            f"{len(history)} verified rounds; {config.min_history_rounds} are needed."
        )
    elif quality == "GOOD" and with_edge:
        recommendation = "BET"
        explanation = (
            "Research signal (simulation only) for "
            + ", ".join(f"{t:g}x" for t in with_edge)
            + ". Treat it as suspect until it repeats on newly collected rounds."
        )
    else:
        recommendation = "SKIP"
        explanation = (
            f"Data quality is {quality}. No target has both a positive expected value "
            "at the low end of its interval and a model that beats historical frequency."
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "round_status": round_status,
        "data_quality": quality,
        "verified_rounds": len(history),
        "incomplete_rounds": incomplete,
        "targets": targets,
        "model_performance": performance,
        "recommendation": recommendation,
        "explanation": explanation,
    }


def build_analysis(database: Database, config: StrategyConfig) -> dict[str, Any]:
    history, runs, _ = _load(database)
    return {
        "distribution": distribution(history),
        "rolling_windows": rolling_windows(history),
        "anomalies": anomalies(history),
        "independence": independence_report(runs),
        "strategies": evaluate_strategies(
            history,
            config.cash_out_targets,
            min_history=config.min_history_rounds,
            payout_fee=config.payout_fee,
        ),
    }


class LiveReporter:
    """Recalculate the report on a worker thread so capture is never delayed.

    After each verified round it rewrites ``report_path`` and appends to
    ``log_path`` the previous recommendation together with what then happened.
    """

    def __init__(
        self,
        database: Database,
        config: StrategyConfig,
        report_path: Path,
        log_path: Path,
    ) -> None:
        self.database = database
        self.config = config
        self.report_path = report_path
        self.log_path = log_path
        self.latest: dict[str, Any] | None = None
        self._pending: dict[str, Any] | None = None
        self._queue: queue.Queue[float | None] = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="reporter", daemon=True)
        self._thread.start()

    def round_verified(self, crash_multiplier: float) -> None:
        self._queue.put(crash_multiplier)

    def close(self) -> None:
        """Finish queued work and stop the worker."""
        self._queue.put(None)
        self._thread.join()

    def _work(self) -> None:
        while (crash := self._queue.get()) is not None:
            try:
                self._process(crash)
            except Exception as exc:  # reporting must never stop observation
                LOGGER.error(
                    "report_failed",
                    extra={"event": "report_failed", "error": str(exc)},
                    exc_info=True,
                )

    def _process(self, crash: float) -> None:
        if self._pending is not None:
            record = {**self._pending, "outcome": crash}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            self._pending = None
        report = build_report(self.database, self.config)
        self.latest = report
        write_json(self.report_path, report)
        self._pending = {
            key: report[key]
            for key in ("generated_at", "recommendation", "data_quality", "targets")
        }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
