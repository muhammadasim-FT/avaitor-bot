from __future__ import annotations

import pytest

from config import ConfigError, DetectionConfig
from engine.round_detector import (
    DetectorState,
    RoundAbandoned,
    RoundCrashed,
    RoundDetector,
    RoundStarted,
)
from tests.replay import GAP, START, flight, samples


def _run(values: list[float | None]) -> list[object]:
    detector = RoundDetector()
    return [event for s in samples(values) for event in detector.feed(s)]


def _results(values: list[float | None]) -> list[float]:
    return [e.multiplier for e in _run(values) if isinstance(e, RoundCrashed)]


def _abandoned(events: list[object]) -> list[str]:
    return [e.reason for e in events if isinstance(e, RoundAbandoned)]


def test_frozen_value_then_gap_is_a_crash() -> None:
    events = _run([*GAP, *flight(2.45)])
    assert [e.multiplier for e in events if isinstance(e, RoundCrashed)] == [2.45]
    assert [e.clean for e in events if isinstance(e, RoundStarted)] == [True]


def test_consecutive_rounds_including_instant_crash() -> None:
    assert _results([*GAP, *flight(2.45), *flight(1.0), *flight(1.3)]) == [2.45, 1.0, 1.3]


def test_next_round_without_gap_confirms_previous() -> None:
    values = [*GAP, 1.0, 1.5, 2.0, 2.0, 2.0, 1.0, 1.1, 1.3]
    assert _results(values) == [2.0]


def test_unreadable_screen_is_never_a_crash() -> None:
    events = _run([*GAP, 1.0, 1.4, 1.9, *[None] * 20])
    assert not [e for e in events if isinstance(e, RoundCrashed)]
    assert _abandoned(events) == ["multiplier unreadable for too long"]


def test_drop_before_freeze_abandons_round() -> None:
    events = _run([*GAP, 1.0, 1.4, 1.9, 1.0, 1.1])
    assert not [e for e in events if isinstance(e, RoundCrashed)]
    assert len(_abandoned(events)) == 1


@pytest.mark.parametrize("misread", [1.1, 45.0])
def test_single_misread_is_ignored(misread: float) -> None:
    values = [*GAP, 1.0, 1.5, 2.0, misread, 2.4, 2.9, 2.9, 2.9, *GAP]
    events = _run(values)
    assert [e.multiplier for e in events if isinstance(e, RoundCrashed)] == [2.9]
    assert not _abandoned(events)


def test_resumed_flight_withdraws_crash_candidate() -> None:
    values = [*GAP, 1.0, 1.5, 1.5, 1.5, 1.7, 1.9, 2.1, 2.1, 2.1, *GAP]
    assert _results(values) == [2.1]


def test_leftover_display_at_startup_is_not_a_result() -> None:
    events = _run([3.0, 3.0, 3.0, 3.0, 3.0, *GAP, *flight(1.5)])
    assert [e.multiplier for e in events if isinstance(e, RoundCrashed)] == [1.5]
    assert _abandoned(events) == ["round had ended before monitoring started"]


def test_round_joined_mid_flight_is_not_clean() -> None:
    events = _run(flight(2.45))
    assert [e.clean for e in events if isinstance(e, RoundStarted)] == [False]


def test_stop_abandons_open_round() -> None:
    detector = RoundDetector()
    detector.feed(samples([1.0])[0])
    assert isinstance(detector.stop(START)[0], RoundAbandoned)
    assert detector.state is DetectorState.WAITING
    assert detector.stop(START) == []


@pytest.mark.parametrize(
    "bad", [{"stable_readings": 1}, {"gap_seconds": 0}, {"max_jump_factor": 1.0}]
)
def test_detection_config_is_validated(bad: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        DetectionConfig(**bad)
