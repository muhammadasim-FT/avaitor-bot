"""Round detection state machine driven by multiplier samples.

Only accepted readings are evidence. The crash value is the multiplier that
stops changing (the game keeps the final value on screen). Because a lagging
screen can also freeze, a frozen value is first only a *candidate*; it is
confirmed when the display then disappears or a new, lower round begins, and
withdrawn if the multiplier resumes rising.

States::

    WAITING --reading--> FLYING --frozen--> HOLDING --gone / lower--> WAITING
                            ^                  |
                            +----- rising -----+

A single surprising reading (a drop, or an implausibly large jump) is held as
a suspect until a second reading agrees, so one OCR misread changes nothing.
A round whose end is never seen is abandoned, never assigned a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from config import DetectionConfig
from engine.multiplier_detector import Sample


class DetectorState(StrEnum):
    WAITING = "waiting"
    FLYING = "flying"
    HOLDING = "holding"


@dataclass(frozen=True, slots=True)
class RoundStarted:
    """A new round appeared. ``clean`` means its beginning was observed."""

    at: datetime
    clean: bool


@dataclass(frozen=True, slots=True)
class RoundReading:
    """An accepted reading belonging to the current round."""

    at: datetime
    multiplier: float
    confidence: float


@dataclass(frozen=True, slots=True)
class RoundCrashed:
    """The current round ended with a confirmed crash multiplier."""

    at: datetime
    multiplier: float


@dataclass(frozen=True, slots=True)
class RoundAbandoned:
    """The current round ended without a trustworthy result."""

    at: datetime
    reason: str


RoundEvent = RoundStarted | RoundReading | RoundCrashed | RoundAbandoned


class RoundDetector:
    """Feed samples in time order; receive round lifecycle events."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        self.state = DetectorState.WAITING
        # True once a gap or a round end has been seen, so the next round is
        # known to be observed from its beginning.
        self._boundary_seen = False
        self._clean = False
        self._rose = False
        self._value = 0.0
        self._stable_since: datetime | None = None
        self._stable_count = 0
        self._last_seen: datetime | None = None
        self._suspect: Sample | None = None
        self._blank_since: datetime | None = None
        # A frozen display that was already on screen at start-up.
        self._ignored: float | None = None

    def feed(self, sample: Sample) -> list[RoundEvent]:
        if sample.value is None:
            return self._on_unknown(sample.captured_at)
        self._blank_since = None
        if self.state is DetectorState.WAITING:
            return self._on_waiting(sample)
        return self._on_active(sample)

    def stop(self, at: datetime, reason: str = "monitoring stopped") -> list[RoundEvent]:
        """Close any open round without inventing a result."""
        if self.state is DetectorState.WAITING:
            return []
        self._end()
        return [RoundAbandoned(at, reason)]

    # -- handlers ---------------------------------------------------------

    def _on_unknown(self, at: datetime) -> list[RoundEvent]:
        if self.state is DetectorState.WAITING:
            self._blank_since = self._blank_since or at
            if _seconds(self._blank_since, at) >= self.config.gap_seconds:
                self._boundary_seen = True
                self._ignored = None
            return []
        assert self._last_seen is not None
        silent = _seconds(self._last_seen, at)
        if self.state is DetectorState.HOLDING and silent >= self.config.gap_seconds:
            event = self._crash()
            self._blank_since = self._last_seen
            return [event]
        if self.state is DetectorState.FLYING and silent >= self.config.timeout_seconds:
            self._end()
            return [RoundAbandoned(at, "multiplier unreadable for too long")]
        return []

    def _on_waiting(self, sample: Sample) -> list[RoundEvent]:
        assert sample.value is not None
        if self._ignored is not None:
            if sample.value == self._ignored:
                return []
            self._ignored = None
        return self._start(sample, clean=self._boundary_seen)

    def _on_active(self, sample: Sample) -> list[RoundEvent]:
        value = sample.value
        assert value is not None
        if value == self._value:
            self._suspect = None
            return self._on_same(sample)
        jump_limit = self._value * self.config.max_jump_factor
        if self._value < value <= jump_limit and self.state is DetectorState.FLYING:
            self._suspect = None
            self._advance(sample)
            return [_reading(sample)]

        suspect, self._suspect = self._suspect, sample
        if suspect is None or not self._agrees(suspect, value):
            return []
        self._suspect = None
        assert suspect.value is not None
        if suspect.value < self._value:
            # A new round replaced the old one.
            if self.state is DetectorState.HOLDING:
                events: list[RoundEvent] = [self._crash()]
            else:
                self._end()
                events = [
                    RoundAbandoned(suspect.captured_at, "next round began before the crash was confirmed")
                ]
            events += self._start(suspect, clean=True)
            return events + self._on_active(sample)
        # Two readings agree the multiplier is higher: it is still flying.
        self.state = DetectorState.FLYING
        self._advance(suspect)
        events = [_reading(suspect)]
        return events + self._on_active(sample)

    def _on_same(self, sample: Sample) -> list[RoundEvent]:
        self._last_seen = sample.captured_at
        if self.state is DetectorState.HOLDING:
            return []
        self._stable_count += 1
        assert self._stable_since is not None
        if (
            self._stable_count < self.config.stable_readings
            or _seconds(self._stable_since, sample.captured_at)
            < self.config.stable_seconds
        ):
            return [_reading(sample)]
        if not self._clean and not self._rose:
            # Left-over display from a round that ended before we looked.
            self._ignored = self._value
            self._end()
            return [
                RoundAbandoned(sample.captured_at, "round had ended before monitoring started")
            ]
        self.state = DetectorState.HOLDING
        return [_reading(sample)]

    # -- helpers ----------------------------------------------------------

    def _agrees(self, suspect: Sample, value: float) -> bool:
        assert suspect.value is not None
        if (suspect.value < self._value) != (value < self._value):
            return False
        return suspect.value <= value <= suspect.value * self.config.max_jump_factor

    def _start(self, sample: Sample, *, clean: bool) -> list[RoundEvent]:
        assert sample.value is not None
        self.state = DetectorState.FLYING
        self._clean = clean
        self._rose = False
        self._value = sample.value
        self._stable_since = self._last_seen = sample.captured_at
        self._stable_count = 1
        self._suspect = None
        return [RoundStarted(sample.captured_at, clean), _reading(sample)]

    def _advance(self, sample: Sample) -> None:
        assert sample.value is not None
        self._rose = True
        self._value = sample.value
        self._stable_since = self._last_seen = sample.captured_at
        self._stable_count = 1

    def _crash(self) -> RoundCrashed:
        assert self._stable_since is not None
        event = RoundCrashed(self._stable_since, self._value)
        self._end()
        return event

    def _end(self) -> None:
        self.state = DetectorState.WAITING
        self._boundary_seen = True
        self._suspect = None
        self._blank_since = None


def _reading(sample: Sample) -> RoundReading:
    assert sample.value is not None
    return RoundReading(sample.captured_at, sample.value, sample.confidence)


def _seconds(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds()
