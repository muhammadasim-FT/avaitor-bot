from __future__ import annotations

import json
import logging
from pathlib import Path

from logging_config import JsonFormatter, _remove_managed_handlers, setup_logging


def test_json_formatter_emits_structured_fields() -> None:
    record = logging.LogRecord(
        name="aviator.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="round detected",
        args=(),
        exc_info=None,
    )
    record.event = "round_detected"
    record.round_id = 42

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "INFO"
    assert payload["logger"] == "aviator.test"
    assert payload["message"] == "round detected"
    assert payload["event"] == "round_detected"
    assert payload["round_id"] == 42
    assert payload["timestamp"].endswith("+00:00")


def test_setup_logging_writes_json_lines_to_file(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "aviator.log"
    root = logging.getLogger()
    previous_level = root.level
    try:
        setup_logging("DEBUG", log_path)
        logging.getLogger("aviator.test").debug(
            "phase one ready", extra={"event": "ready"}
        )

        for handler in root.handlers:
            handler.flush()
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        payload = json.loads(lines[-1])
        assert payload["level"] == "DEBUG"
        assert payload["message"] == "phase one ready"
        assert payload["event"] == "ready"
    finally:
        _remove_managed_handlers(root)
        root.setLevel(previous_level)
