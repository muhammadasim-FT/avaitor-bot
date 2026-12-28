"""Orchestrate monitoring: samples -> rounds -> history -> simulated bets.

Despite the name, this controller never controls the game. It sends no mouse
clicks or key presses, talks to no website, and places no bet. It only reads
the screen and writes to the local database.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime

from automation.simulated_betting import SimulatedSession, settle
from capture.screen_reader import ScreenCaptureError
from config import AppConfig
from database.connection import Database
from database.models import (
    DecisionType,
    create_round,
    record_decision,
    record_observation,
    record_simulation_result,
    verify_round,
)
from engine.history import close_round_without_result, load_crash_history, recover_pending_rounds
from engine.multiplier_detector import Sample
from engine.round_detector import (
    RoundAbandoned,
    RoundCrashed,
    RoundDetector,
    RoundEvent,
    RoundReading,
    RoundStarted,
)
from engine.strategy import Recommendation, decide

LOGGER = logging.getLogger("aviator.automation.game_controller")
MAX_CONSECUTIVE_CAPTURE_FAILURES = 5


class GameController:
    """Apply round events to the database and the simulated session."""

    def __init__(
        self,
        config: AppConfig,
        database: Database,
        *,
        output: Callable[[str], None] = print,
        on_verified: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config
        self.database = database
        self.output = output
        self.on_verified = on_verified
        self.detector = RoundDetector(config.detection)
        self.session = SimulatedSession()
        self.verified_rounds = 0
        self.abandoned_rounds = 0
        self._round_id: int | None = None
        self._bet: tuple[int, Recommendation] | None = None

    def handle(self, sample: Sample) -> None:
        for event in self.detector.feed(sample):
            self._apply(event)

    def stop(self) -> None:
        for event in self.detector.stop(datetime.now(UTC)):
            self._apply(event)

    def run(
        self,
        sample: Callable[[], Sample],
        *,
        max_rounds: int | None = None,
        duration: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        """Poll until a limit, ``should_stop`` or Ctrl+C.

        Raises:
            ScreenCaptureError: After several consecutive capture failures.
        """
        recovered = recover_pending_rounds(self.database)
        if recovered:
            self.output(f"Closed {recovered} unfinished round(s) from an earlier run.")
        interval = self.config.capture.interval_seconds
        started = clock()
        failures = 0
        try:
            while not should_stop() and (
                max_rounds is None or self.verified_rounds < max_rounds
            ):
                tick = clock()
                if duration is not None and tick - started >= duration:
                    break
                try:
                    reading = sample()
                    failures = 0
                except ScreenCaptureError as exc:
                    failures += 1
                    LOGGER.warning(
                        "capture_failed",
                        extra={"event": "capture_failed", "error": str(exc)},
                    )
                    if failures >= MAX_CONSECUTIVE_CAPTURE_FAILURES:
                        raise
                    reading = Sample(datetime.now(UTC))
                self.handle(reading)
                sleep(max(0.0, interval - (clock() - tick)))
        except KeyboardInterrupt:
            self.output("Stopping.")
        finally:
            self.stop()

    def _apply(self, event: RoundEvent) -> None:
        if isinstance(event, RoundStarted):
            self._on_started(event)
        elif self._round_id is None:
            return
        elif isinstance(event, RoundReading):
            with self.database.transaction() as conn:
                record_observation(
                    conn,
                    round_id=self._round_id,
                    multiplier=event.multiplier,
                    captured_at=event.at,
                    ocr_confidence=event.confidence,
                )
        elif isinstance(event, RoundCrashed):
            self._on_crashed(event)
        elif isinstance(event, RoundAbandoned):
            self._on_abandoned(event)

    def _on_started(self, event: RoundStarted) -> None:
        self._bet = None
        with self.database.transaction() as conn:
            history = load_crash_history(conn)
            record = create_round(conn, start_time=event.at)
            assert record.id is not None
            self._round_id = record.id
            if not event.clean:
                self.output(f"Round #{record.id}: joined in progress, no simulated bet.")
                return
            advice = decide(history, self.session.state, self.config.strategy)
            decision = record_decision(
                conn,
                round_id=record.id,
                decision=advice.decision,
                estimated_probability=advice.probability,
                selected_target=advice.target,
                simulated_stake=advice.stake,
                timestamp=event.at,
            )
        if advice.decision is DecisionType.BET:
            assert decision.id is not None and advice.estimate is not None
            self._bet = (decision.id, advice)
            self.output(
                f"Round #{record.id}: SIMULATED BET {advice.stake:g} at {advice.target:g}x "
                f"(p={advice.probability:.2f}, 95% {advice.estimate.lower:.2f}-"
                f"{advice.estimate.upper:.2f}, {advice.reason})"
            )
        else:
            self.output(f"Round #{record.id}: SKIP ({advice.reason})")

    def _on_crashed(self, event: RoundCrashed) -> None:
        assert self._round_id is not None
        message = f"Round #{self._round_id}: crashed at {event.multiplier:g}x"
        outcome = None
        with self.database.transaction() as conn:
            verify_round(
                conn, self._round_id, crash_multiplier=event.multiplier, end_time=event.at
            )
            if self._bet is not None:
                decision_id, advice = self._bet
                assert advice.target is not None
                outcome = settle(advice.target, advice.stake, event.multiplier)
                record_simulation_result(
                    conn,
                    decision_id=decision_id,
                    actual_outcome=outcome[0],
                    simulated_profit_loss=outcome[1],
                )
        if outcome is not None:
            self.session.apply(*outcome)
            message += (
                f" -> {outcome[0].value} {outcome[1]:+.2f} "
                f"(session {self.session.state.net:+.2f})"
            )
        self.verified_rounds += 1
        if self.on_verified is not None:
            self.on_verified(event.multiplier)
        self.output(message)
        self._round_id = self._bet = None

    def _on_abandoned(self, event: RoundAbandoned) -> None:
        assert self._round_id is not None
        with self.database.transaction() as conn:
            close_round_without_result(conn, self._round_id)
        self.abandoned_rounds += 1
        self.output(f"Round #{self._round_id}: incomplete ({event.reason}).")
        self._round_id = self._bet = None
