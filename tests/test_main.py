from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

import main as app_main
from capture.image_processor import ImageProcessingError
from capture.ocr_reader import (
    OCRExecutionError,
    OCRReading,
    OCRStatus,
    OCRUnavailableError,
)
from capture.probe import ProbeResult
from capture.region_config import CaptureArea, MonitorInfo
from capture.screen_reader import CapturedFrame, ScreenCaptureError
from database.connection import Database
from logging_config import _remove_managed_handlers


def _clear_aviator_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("AVIATOR_"):
            monkeypatch.delenv(key, raising=False)


def _set_isolated_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    database_path = tmp_path / "data" / "bootstrap.db"
    log_path = tmp_path / "logs" / "bootstrap.log"
    monkeypatch.setenv("AVIATOR_DB_PATH", str(database_path))
    monkeypatch.setenv("AVIATOR_LOG_FILE", str(log_path))
    return database_path, log_path


def _invoke_main(
    capsys: pytest.CaptureFixture[str], argv: list[str] | None = None
) -> tuple[int, str, str]:
    root = logging.getLogger()
    previous_level = root.level
    try:
        exit_code = app_main.main(argv)
    finally:
        _remove_managed_handlers(root)
        root.setLevel(previous_level)
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def _probe_result(
    reading: OCRReading | None = None,
) -> ProbeResult:
    frame = CapturedFrame(
        image=np.full((8, 12, 3), 200, dtype=np.uint8),
        captured_at=datetime(2026, 1, 2, 12, 0, 0, 123456, tzinfo=UTC),
        monitor=MonitorInfo(1, 0, 0, 1366, 768, True, "Primary"),
        area=CaptureArea(10, 20, 12, 8),
    )
    default_reading = OCRReading(
        raw_text="2.45x",
        text="2.45x",
        confidence=0.9,
        multiplier=2.45,
        status=OCRStatus.ACCEPTED,
    )
    return ProbeResult(
        frame=frame,
        processed_image=np.full((16, 20), 255, dtype=np.uint8),
        reading=reading or default_reading,
        capture_seconds=0.01,
        ocr_seconds=0.4,
    )


def _json_events(text: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            events.append(json.loads(line))
    return events


def test_main_bootstraps_database_logging_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    database_path, log_path = _set_isolated_paths(tmp_path, monkeypatch)
    fake_tesseract = tmp_path / "Tesseract-OCR" / "tesseract.exe"
    monkeypatch.setattr(
        app_main, "resolve_tesseract_command", lambda _command: fake_tesseract
    )

    exit_code, stdout, stderr = _invoke_main(capsys)

    assert exit_code == 0
    assert "Phase: 7 - Integrated" in stdout
    assert "Monitoring: NOT STARTED (use --monitor)" in stdout
    assert "Execution Mode: SIMULATION ONLY" in stdout
    assert "Database: READY" in stdout
    assert "Capture Region: full monitor 1" in stdout
    assert "OCR Executable: FOUND" in stdout
    assert str(fake_tesseract) in stdout
    assert "Language: eng (minimum confidence 0.65)" in stdout
    assert "No capture is running. Use --ocr-probe" in stdout
    assert "Aviator Local Bot v1.0.0" in stdout
    assert "AVIATOR LOCAL BOT" in stdout
    events = _json_events(stderr)
    assert any(event["event"] == "database_ready" for event in events)
    starting = next(
        event for event in events if event["event"] == "application_starting"
    )
    assert starting["phase"] == 7
    assert starting["version"] == "1.0.0"
    assert database_path.is_file()
    assert log_path.is_file()
    assert Database(database_path).schema_version() == 1


def test_main_status_reports_missing_tesseract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    _set_isolated_paths(tmp_path, monkeypatch)

    def missing(_command: str) -> Path:
        raise OCRUnavailableError("not installed")

    monkeypatch.setattr(app_main, "resolve_tesseract_command", missing)

    exit_code, stdout, _ = _invoke_main(capsys)

    assert exit_code == 0
    assert "OCR Executable: NOT FOUND" in stdout
    assert "AVIATOR_TESSERACT_CMD" in stdout
    assert "No capture is running" in stdout


def test_main_reports_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    monkeypatch.setenv("AVIATOR_LOG_LEVEL", "TRACE")

    exit_code, _, stderr = _invoke_main(capsys)

    assert exit_code == 2
    assert "Configuration error" in stderr
    assert "AVIATOR_LOG_LEVEL" in stderr


def test_main_rejects_save_flags_without_probe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)

    for argv in (
        ["--save-frame", "frame.png"],
        ["--save-processed", "processed.png"],
    ):
        exit_code, stdout, stderr = _invoke_main(capsys, argv)
        assert exit_code == 2
        assert stdout == ""
        assert "require --ocr-probe" in stderr


def test_main_unknown_argument_exits_with_usage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        app_main.main(["--no-such-option"])

    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_main_ocr_probe_accepted_saves_images_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    database_path, log_path = _set_isolated_paths(tmp_path, monkeypatch)
    result = _probe_result()
    calls: list[object] = []
    monkeypatch.setattr(
        app_main, "run_ocr_probe", lambda config: calls.append(config) or result
    )
    frame_path = tmp_path / "captures" / "frame.png"
    processed_path = tmp_path / "captures" / "processed.png"

    exit_code, stdout, stderr = _invoke_main(
        capsys,
        [
            "--ocr-probe",
            "--save-frame",
            str(frame_path),
            "--save-processed",
            str(processed_path),
        ],
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert "OCR PROBE" in stdout
    assert "Status: ACCEPTED" in stdout
    assert "Multiplier: 2.45" in stdout
    assert f"Saved Frame: {frame_path}" in stdout
    assert f"Saved Processed: {processed_path}" in stdout
    assert "AVIATOR LOCAL BOT" not in stdout
    assert frame_path.is_file()
    assert processed_path.is_file()
    events = _json_events(stderr)
    completed = next(
        event for event in events if event["event"] == "ocr_probe_completed"
    )
    assert completed["accepted"] is True
    assert completed["text"] == "2.45x"
    assert completed["multiplier"] == 2.45
    assert "ocr_probe_started" in {event["event"] for event in events}
    assert database_path.is_file()
    assert log_path.is_file()


def test_main_ocr_probe_rejected_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    _set_isolated_paths(tmp_path, monkeypatch)
    reading = OCRReading(
        raw_text="2.45x",
        text="2.45x",
        confidence=0.4,
        multiplier=2.45,
        status=OCRStatus.LOW_CONFIDENCE,
    )
    result = _probe_result(reading)
    monkeypatch.setattr(app_main, "run_ocr_probe", lambda _config: result)

    exit_code, stdout, stderr = _invoke_main(capsys, ["--ocr-probe"])

    assert exit_code == app_main.PROBE_REJECTED_EXIT_CODE == 3
    assert "Status: LOW CONFIDENCE" in stdout
    assert "Confidence: 0.400 (minimum 0.650)" in stdout
    events = _json_events(stderr)
    completed = next(
        event for event in events if event["event"] == "ocr_probe_completed"
    )
    assert completed["accepted"] is False
    assert completed["status"] == "low_confidence"


@pytest.mark.parametrize(
    ("error", "expected_code", "expected_stderr", "expected_event"),
    [
        (
            OCRUnavailableError("missing tesseract"),
            2,
            "OCR unavailable: missing tesseract",
            "ocr_unavailable",
        ),
        (
            ScreenCaptureError("monitor unavailable"),
            1,
            "Screen capture error: monitor unavailable",
            "capture_failed",
        ),
        (
            OCRExecutionError("tesseract timed out"),
            1,
            "OCR error: tesseract timed out",
            "ocr_failed",
        ),
        (
            ImageProcessingError("bad capture"),
            1,
            "Image preprocessing error: bad capture",
            "image_preprocessing_failed",
        ),
        (
            OSError("disk full"),
            1,
            "OCR probe I/O error: disk full",
            "ocr_probe_io_failed",
        ),
    ],
)
def test_main_ocr_probe_reports_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    expected_code: int,
    expected_stderr: str,
    expected_event: str,
) -> None:
    _clear_aviator_environment(monkeypatch)
    _set_isolated_paths(tmp_path, monkeypatch)

    def failing_probe(_config: object) -> ProbeResult:
        raise error

    monkeypatch.setattr(app_main, "run_ocr_probe", failing_probe)

    exit_code, stdout, stderr = _invoke_main(capsys, ["--ocr-probe"])

    assert exit_code == expected_code
    assert stdout == ""
    assert expected_stderr in stderr
    events = _json_events(stderr)
    assert expected_event in {event["event"] for event in events}


def test_main_ocr_probe_reports_save_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    _set_isolated_paths(tmp_path, monkeypatch)
    result = _probe_result()
    monkeypatch.setattr(app_main, "run_ocr_probe", lambda _config: result)
    bad_path = tmp_path / "frame.gif"

    exit_code, stdout, stderr = _invoke_main(
        capsys, ["--ocr-probe", "--save-frame", str(bad_path)]
    )

    assert exit_code == 1
    assert stdout == ""
    assert "Could not save probe image" in stderr
    assert "Unsupported image extension" in stderr
    assert not bad_path.exists()
    events = _json_events(stderr)
    assert "probe_image_save_failed" in {event["event"] for event in events}


def test_main_probe_cleans_up_managed_logging_handlers_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    _set_isolated_paths(tmp_path, monkeypatch)

    def failing_probe(_config: object) -> ProbeResult:
        raise OCRUnavailableError("not installed")

    monkeypatch.setattr(app_main, "run_ocr_probe", failing_probe)
    root = logging.getLogger()
    before_handlers = list(root.handlers)

    exit_code, _, _ = _invoke_main(capsys, ["--ocr-probe"])

    assert exit_code == 2
    assert list(root.handlers) == before_handlers


def test_main_history_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    _set_isolated_paths(tmp_path, monkeypatch)
    monkeypatch.setenv("AVIATOR_MIN_HISTORY_ROUNDS", "1")
    source = tmp_path / "rounds.csv"
    source.write_text(
        "round_number,start_time,end_time,crash_multiplier\n"
        "1,2026-01-01T00:00:00+00:00,2026-01-01T00:00:05+00:00,2.5\n"
        "2,2026-01-01T00:01:00+00:00,2026-01-01T00:01:05+00:00,1.2\n",
        encoding="utf-8",
    )
    for argv, expected in (
        (["--backtest"], "Insufficient data"),
        (["--import-history", str(source)], "Imported 2 round(s)"),
        (["--stats"], "Verified rounds: 2"),
        (["--report"], '"recommendation"'),
        (["--analyze"], '"independence"'),
        (["--signals"], "SIGNAL TEST (2 verified rounds)"),
        (["--backtest"], "CHRONOLOGICAL BACKTEST"),
        (["--export-history", str(tmp_path / "out.csv")], "Exported 2 round(s)"),
    ):
        exit_code, stdout, _ = _invoke_main(capsys, argv)
        assert exit_code == 0
        assert expected in stdout

    exit_code, _, stderr = _invoke_main(
        capsys, ["--import-history", str(tmp_path / "missing.csv")]
    )
    assert exit_code == 1
    assert "History error" in stderr


@pytest.mark.parametrize(
    "argv", [["--max-rounds", "1"], ["--monitor", "--duration", "0"]]
)
def test_main_rejects_bad_monitor_limits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    exit_code, _, _ = _invoke_main(capsys, argv)
    assert exit_code == 2
