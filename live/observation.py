"""Run one observation session and report on it. No bets, not even virtual ones."""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from analysis.report import LiveReporter, build_report
from automation.game_controller import GameController
from capture.ocr_reader import OCRReader
from capture.screen_reader import ScreenReader
from config import AppConfig
from database.connection import Database
from database.models import create_round
from engine.multiplier_detector import MultiplierDetector, Sample
from engine.predictor import baseline_probability
from engine.round_detector import RoundAbandoned, RoundCrashed, RoundEvent, RoundReading, RoundStarted
from live.window import (
    LockedWindow,
    WindowProvider,
    WindowRegion,
    WindowUnavailable,
    capture_config_for,
)

SLOW_SAMPLE_SECONDS = 1.0
MISSED_PAUSE_SECONDS = 60.0
REPEAT_SECONDS = 5.0


class WindowSampler:
    """Read the window region; report "unknown" whenever that is not safe."""

    def __init__(
        self,
        provider: WindowProvider,
        region: WindowRegion,
        screen: ScreenReader,
        ocr: OCRReader,
        *,
        output: Callable[[str], None] = print,
    ) -> None:
        self.provider = provider
        self.region = region
        self.screen = screen
        self.ocr = ocr
        self.output = output
        self.frame = None
        self.frames = self.accepted = self.unavailable = self.slow = 0
        self._problem: str | None = None

    def sample(self) -> Sample:
        self.frames += 1
        started = datetime.now(UTC)
        try:
            capture = capture_config_for(
                self.provider, self.region, self.screen.list_monitors()
            )
        except WindowUnavailable as exc:
            self.unavailable += 1
            self._report(str(exc))
            return Sample(started)
        self._report(None)
        detector = MultiplierDetector(capture, _Keeper(self), self.ocr)
        reading = detector.sample()
        if (datetime.now(UTC) - started).total_seconds() > SLOW_SAMPLE_SECONDS:
            self.slow += 1
        self.accepted += reading.value is not None
        return reading

    def _report(self, problem: str | None) -> None:
        if problem != self._problem:
            self.output(f"PAUSED: {problem}" if problem else "Game window visible again.")
            self._problem = problem


class _Keeper:
    """Keeps the captured crop so it can be saved for checking OCR by eye."""

    def __init__(self, sampler: WindowSampler) -> None:
        self.sampler = sampler

    def capture(self, config: Any) -> Any:
        frame = self.sampler.screen.capture(config)
        self.sampler.frame = frame.image
        return frame


@dataclass
class RoundRecord:
    round_id: int
    started_at: str
    clean: bool
    signal: dict[str, Any] | None
    readings: list[tuple[float, float]] = field(default_factory=list)
    final: float | None = None
    status: str = "pending"
    target: float | None = None
    ended_at: str | None = None
    frame: Any = None


class ObservationController(GameController):
    """Records rounds and research signals, and nothing else."""

    def __init__(
        self,
        config: AppConfig,
        database: Database,
        session_dir: Path,
        *,
        latest_signal: Callable[[], dict[str, Any] | None],
        current_frame: Callable[[], Any] = lambda: None,
        output: Callable[[str], None] = print,
        on_verified: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(config, database, output=output, on_verified=on_verified)
        self.session_dir = session_dir
        self.latest_signal = latest_signal
        self.current_frame = current_frame
        self.records: list[RoundRecord] = []
        self._current: RoundRecord | None = None
        session_dir.mkdir(parents=True, exist_ok=True)

    def _apply(self, event: RoundEvent) -> None:
        if isinstance(event, RoundReading) and self._current is not None:
            record = self._current
            # Keep the picture of the last change: the value later confirmed.
            if not record.readings or record.readings[-1][0] != event.multiplier:
                record.frame = self.current_frame()
            record.readings.append((event.multiplier, event.confidence))
        if isinstance(event, (RoundCrashed, RoundAbandoned)) and self._current is not None:
            record = self._current
            record.ended_at = event.at.isoformat()
            if isinstance(event, RoundCrashed):
                record.final, record.status = event.multiplier, "verified"
            else:
                record.status = f"incomplete: {event.reason}"
            super()._apply(event)
            self._write(record)
            self._current = None
            return
        super()._apply(event)

    def _on_started(self, event: RoundStarted) -> None:
        # The signal is whatever existed before this round: no lookahead.
        signal = self.latest_signal() if event.clean else None
        with self.database.transaction() as conn:
            record = create_round(conn, start_time=event.at)
        assert record.id is not None
        self._round_id = record.id
        self._current = RoundRecord(record.id, event.at.isoformat(), event.clean, signal)
        self.records.append(self._current)
        advice = signal["recommendation"] if signal else "none"
        odds = ", ".join(
            f"{t['target']:g}x {t['estimated_probability']:.0%}"
            for t in (signal or {}).get("targets", [])
            if t["estimated_probability"] is not None
        )
        odds_text = f"; past rounds reached {odds}" if odds else ""
        self.output(
            f"Round #{record.id}: started (research signal: {advice}{odds_text})"
        )

    def _write(self, record: RoundRecord) -> None:
        if record.frame is not None and record.final is not None:
            ok, encoded = cv2.imencode(".png", record.frame)
            if ok:
                folder = self.session_dir / "frames"
                folder.mkdir(exist_ok=True)
                (folder / f"round_{record.round_id}.png").write_bytes(encoded.tobytes())
        with (self.session_dir / "rounds.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(round_log(record)) + "\n")


def round_log(record: RoundRecord) -> dict[str, Any]:
    signal = record.signal or {}
    targets = signal.get("targets", [])
    return {
        "round_id": record.round_id,
        "timestamp": record.started_at,
        "ended_at": record.ended_at,
        "status": record.status,
        "ocr_readings": [value for value, _ in record.readings],
        "ocr_confidence": [round(conf, 3) for _, conf in record.readings],
        "final_crash_multiplier": record.final,
        "estimated_probability": {
            f"{t['target']:g}": t["estimated_probability"] for t in targets
        },
        "selected_target": record.target,
        "research_recommendation": signal.get("recommendation"),
        "actual_outcome": (
            {f"{t['target']:g}": record.final >= t["target"] for t in targets}
            if record.final is not None
            else None
        ),
    }


def session_report(
    records: list[RoundRecord], house_edge: float, counters: dict[str, int]
) -> dict[str, Any]:
    verified = [r for r in records if r.final is not None]
    repeats = pauses = 0
    for previous, current in zip(records, records[1:]):
        if previous.ended_at is None:
            continue
        pause = (
            datetime.fromisoformat(current.started_at)
            - datetime.fromisoformat(previous.ended_at)
        ).total_seconds()
        pauses += pause > MISSED_PAUSE_SECONDS
        repeats += (
            previous.final is not None
            and previous.final == current.final
            and pause < REPEAT_SECONDS
        )

    scores: dict[str, dict[str, list[float]]] = {}
    for record in verified:
        for target in (record.signal or {}).get("targets", []):
            p = target["estimated_probability"]
            if p is None:
                continue
            outcome = float(record.final >= target["target"])
            entry = scores.setdefault(
                f"{target['target']:g}", {"p": [], "o": [], "e": [], "b": []}
            )
            base = baseline_probability(target["target"], house_edge)
            entry["p"].append(p)
            entry["o"].append(outcome)
            entry["e"].append((p - outcome) ** 2)
            entry["b"].append((base - outcome) ** 2)

    return {
        "mode": "LIVE_OBSERVATION",
        "rounds_seen": len(records),
        "total_verified_rounds": len(verified),
        "incomplete_rounds": len(records) - len(verified),
        "pauses_suggesting_missed_rounds": pauses,
        "possible_duplicate_rounds": repeats,
        "frames": counters,
        "ocr_accuracy": None,
        "ocr_accuracy_note": (
            "Not measurable automatically. Compare frames/round_<id>.png with "
            "final_crash_multiplier in rounds.jsonl."
        ),
        "scored_signals": {
            target: {
                "rounds": len(s["p"]),
                "mean_predicted": statistics.fmean(s["p"]),
                "observed_rate": statistics.fmean(s["o"]),
                "brier": statistics.fmean(s["e"]),
                "theoretical_baseline_brier": statistics.fmean(s["b"]),
            }
            for target, s in scores.items()
        },
        "simulated_wins_losses_profit": "not evaluated in LIVE_OBSERVATION",
    }


def run_observation(
    config: AppConfig,
    database: Database,
    provider: WindowProvider,
    region: WindowRegion,
    ocr: OCRReader,
    *,
    max_rounds: int | None = None,
    duration: float | None = None,
    output: Callable[[str], None] = print,
    on_sample: Callable[[Sample], None] = lambda _: None,
    should_stop: Callable[[], bool] = lambda: False,
    simulate: bool = False,
) -> Path:
    """Observe until a limit or Ctrl+C. The session report is always written."""
    data_dir = config.database_path.parent
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir = data_dir / "sessions" / stamp
    reporter = LiveReporter(
        database, config.strategy, data_dir / "report.json",
        data_dir / "research_signals.jsonl",
    )
    first = build_report(database, config.strategy)
    with ScreenReader() as screen:
        sampler = WindowSampler(
            LockedWindow(provider), region, screen, ocr, output=output
        )
        controller_type: type[ObservationController] = ObservationController
        if simulate:
            from live.simulation import SimulationController  # imports this module

            controller_type = SimulationController
        controller = controller_type(
            config,
            database,
            session_dir,
            latest_signal=lambda: reporter.latest or first,
            current_frame=lambda: sampler.frame,
            output=output,
            on_verified=reporter.round_verified,
        )
        def write_report() -> None:
            report = session_report(
                controller.records,
                config.strategy.house_edge,
                {
                    "total": sampler.frames,
                    "accepted": sampler.accepted,
                    "window_unavailable": sampler.unavailable,
                    "slow": sampler.slow,
                },
            )
            if simulate:
                report["mode"] = "LIVE_SIMULATION"
                report["simulated_wins_losses_profit"] = controller.simulation_summary()
            (session_dir / "session_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )

        reported = 0

        def sample() -> Sample:
            nonlocal reported
            if controller.verified_rounds >= reported + 10:
                reported = controller.verified_rounds
                write_report()
            reading = sampler.sample()
            on_sample(reading)
            return reading

        try:
            controller.run(
                sample,
                max_rounds=max_rounds,
                duration=duration,
                should_stop=should_stop,
            )
        finally:
            reporter.close()
            write_report()
    return session_dir
