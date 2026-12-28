from __future__ import annotations

import queue
from pathlib import Path

import pytest

import app
from config import load_config
from database.connection import Database


def test_estimates_are_described_as_past_rounds() -> None:
    lines = app.estimate_lines(
        {
            "recommendation": "SKIP",
            "data_quality": "FAIR",
            "targets": [
                {"target": 2.0, "estimated_probability": 0.5,
                 "confidence_interval": [0.4, 0.6], "sample_size": 90},
                {"target": 3.0, "estimated_probability": None},
            ],
        }
    )
    assert lines[1] == "2x reached in 50% of past rounds (40%-60%, 90 rounds)"
    assert len(lines) == 2


def test_worker_reports_and_stops(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Reader:
        def __init__(self, _config: object) -> None:
            pass

        def check_ready(self) -> None:
            pass

    monkeypatch.setattr(app, "OCRReader", Reader)
    monkeypatch.setattr(app, "Win32Windows", lambda: None)
    monkeypatch.setattr(app, "load_region", lambda _path: None)

    def run(*_args: object, **kwargs: object) -> Path:
        while not kwargs["should_stop"]():
            pass
        kwargs["output"]("observed")
        return Path("session")

    messages: queue.Queue = queue.Queue()
    config = load_config(environ={"AVIATOR_DB_PATH": str(database.path)})
    worker = app.Worker(config, database, messages, run=run)
    worker.start()
    worker.stop()
    worker.join(5)
    assert not worker.running
    assert [messages.get_nowait()[0] for _ in range(3)] == ["log", "log", "stopped"]
