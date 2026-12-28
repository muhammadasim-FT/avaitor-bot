from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from capture.region_config import MonitorInfo
from config import load_config
from database.connection import Database
from database.models import VerificationStatus, list_rounds
from engine.multiplier_detector import Sample
from live.observation import ObservationController, session_report
from live.window import (
    LockedWindow,
    Window,
    WindowRegion,
    WindowUnavailable,
    capture_config_for,
    load_region,
    save_region,
)
from tests.replay import GAP, flight, samples

REGION = WindowRegion(100, 50, 400, 100, 1000, 700)
MONITORS = (MonitorInfo(1, 0, 0, 1366, 768), MonitorInfo(2, 1366, 0, 1920, 1080))
SIGNAL = {
    "recommendation": "SKIP",
    "targets": [{"target": 2.0, "estimated_probability": 0.5}],
}


class FakeWindows:
    def __init__(self, window: Window | None, covered: bool = False) -> None:
        self.window, self.covered = window, covered

    def find(self, title: str) -> Window | None:
        return self.window

    def is_visible_at(self, window: Window, x: int, y: int) -> bool:
        return not self.covered


def window(**changes: object) -> Window:
    values = {"handle": 1, "title": "Aviator", "left": 10, "top": 20,
              "width": 1000, "height": 700} | changes
    return Window(**values)


def test_region_follows_a_moved_window_across_monitors() -> None:
    first = capture_config_for(FakeWindows(window()), REGION, MONITORS)
    assert (first.monitor, first.region.left, first.region.top) == (1, 110, 70)
    moved = capture_config_for(FakeWindows(window(left=1466)), REGION, MONITORS)
    assert (moved.monitor, moved.region.left) == (2, 200)


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        (FakeWindows(None), "No Chrome window"),
        (FakeWindows(window(minimized=True)), "minimised"),
        (FakeWindows(window(width=900)), "resized"),
        (FakeWindows(window(), covered=True), "covered"),
        (FakeWindows(window(left=1100)), "one monitor"),
    ],
)
def test_unsafe_window_states_read_nothing(provider: FakeWindows, message: str) -> None:
    with pytest.raises(WindowUnavailable, match=message):
        capture_config_for(provider, REGION, MONITORS)


def test_region_is_saved_and_validated(tmp_path: Path) -> None:
    path = tmp_path / "region.json"
    with pytest.raises(WindowUnavailable, match="select-region"):
        load_region(path)
    save_region(path, REGION)
    assert load_region(path) == REGION
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(WindowUnavailable, match="invalid"):
        load_region(path)
    with pytest.raises(ValueError):
        WindowRegion(900, 0, 400, 100, 1000, 700)


def _observe(database: Database, tmp_path: Path, stream: list[Sample]) -> ObservationController:
    controller = ObservationController(
        load_config(environ={"AVIATOR_DB_PATH": str(database.path)}),
        database,
        tmp_path / "session",
        latest_signal=lambda: SIGNAL,
        current_frame=lambda: np.zeros((20, 40, 3), np.uint8),
        output=lambda _: None,
    )
    for sample in stream:
        controller.handle(sample)
    controller.stop()
    return controller


def _statuses(database: Database) -> list[VerificationStatus]:
    with database.connection() as conn:
        return [r.verification_status for r in list_rounds(conn)]


def _report(controller: ObservationController) -> dict:
    return session_report(controller.records, 0.03, {"total": 1})


def test_rounds_are_logged_and_scored_without_bets(database: Database, tmp_path: Path) -> None:
    controller = _observe(database, tmp_path, samples([*GAP, *flight(2.45), *flight(1.3)]))
    lines = (tmp_path / "session" / "rounds.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    assert first["final_crash_multiplier"] == 2.45
    assert first["actual_outcome"] == {"2": True}
    assert first["research_recommendation"] == "SKIP"
    assert len(list((tmp_path / "session" / "frames").glob("*.png"))) == 2
    scores = _report(controller)["scored_signals"]["2"]
    assert (scores["rounds"], scores["observed_rate"], scores["brier"]) == (2, 0.5, 0.25)
    with database.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0


def test_missing_ocr_and_duplicate_readings_give_one_round(
    database: Database, tmp_path: Path
) -> None:
    values = [*GAP, 1.0, 1.0, None, 1.5, None, None, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, *GAP]
    controller = _observe(database, tmp_path, samples(values))
    report = _report(controller)
    assert (report["total_verified_rounds"], report["rounds_seen"]) == (1, 1)
    assert report["possible_duplicate_rounds"] == 0


def test_missed_transition_is_not_given_a_result(database: Database, tmp_path: Path) -> None:
    controller = _observe(database, tmp_path, samples([*GAP, 1.0, 1.5, 2.0, 1.0, 1.2]))
    assert _statuses(database) == [VerificationStatus.INCOMPLETE] * 2
    assert _report(controller)["incomplete_rounds"] == 2


def test_delayed_frames_still_find_the_round(database: Database, tmp_path: Path) -> None:
    _observe(database, tmp_path, samples([*GAP, *flight(2.45)], step=2.0))
    assert _statuses(database) == [VerificationStatus.VERIFIED]


def test_interruption_leaves_the_open_round_incomplete(
    database: Database, tmp_path: Path
) -> None:
    controller = _observe(database, tmp_path, samples([*GAP, 1.0, 1.4]))
    assert _statuses(database) == [VerificationStatus.INCOMPLETE]
    assert "monitoring stopped" in controller.records[0].status


def test_long_pause_is_flagged_as_missed_rounds(database: Database, tmp_path: Path) -> None:
    later = [
        Sample(s.captured_at + timedelta(seconds=600), s.value, s.confidence)
        for s in samples([*GAP, *flight(1.5)])
    ]
    controller = _observe(database, tmp_path, samples([*GAP, *flight(2.0)]) + later)
    assert _report(controller)["pauses_suggesting_missed_rounds"] == 1


def test_tracking_stays_locked_to_the_first_window() -> None:
    windows = FakeWindows(window())
    locked = LockedWindow(windows)
    assert capture_config_for(locked, REGION, MONITORS)
    windows.window = window(handle=2)
    with pytest.raises(WindowUnavailable):
        capture_config_for(locked, REGION, MONITORS)
    windows.window = window()
    assert capture_config_for(locked, REGION, MONITORS)
