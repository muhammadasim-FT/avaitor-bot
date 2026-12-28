from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

import main as app_main
from database.connection import Database
from logging_config import _remove_managed_handlers


def _clear_aviator_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("AVIATOR_"):
            monkeypatch.delenv(key, raising=False)


def test_main_bootstraps_database_and_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    database_path = tmp_path / "data" / "bootstrap.db"
    log_path = tmp_path / "logs" / "bootstrap.log"
    monkeypatch.setenv("AVIATOR_DB_PATH", str(database_path))
    monkeypatch.setenv("AVIATOR_LOG_FILE", str(log_path))

    root = logging.getLogger()
    previous_level = root.level
    try:
        exit_code = app_main.main()
    finally:
        _remove_managed_handlers(root)
        root.setLevel(previous_level)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Phase: 1 - Foundation" in captured.out
    assert "Execution Mode: SIMULATION ONLY" in captured.out
    assert "Database: READY" in captured.out
    assert '"event": "database_ready"' in captured.err
    assert database_path.is_file()
    assert log_path.is_file()
    assert Database(database_path).schema_version() == 1


def test_main_reports_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_aviator_environment(monkeypatch)
    monkeypatch.setenv("AVIATOR_LOG_LEVEL", "TRACE")

    assert app_main.main() == 2
    captured = capsys.readouterr()
    assert "Configuration error" in captured.err
    assert "AVIATOR_LOG_LEVEL" in captured.err
