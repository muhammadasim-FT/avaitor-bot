from __future__ import annotations

import os
from pathlib import Path

import pytest

from config import (
    BASE_DIR,
    SIMULATION_ONLY,
    CaptureConfig,
    ConfigError,
    OCRConfig,
    ScreenRegion,
    StrategyConfig,
    load_config,
)


def test_defaults_with_empty_environment() -> None:
    config = load_config(environ={})

    assert config.database_path == (BASE_DIR / "data" / "aviator.db").resolve()
    assert config.log_level == "INFO"
    assert config.log_file == (BASE_DIR / "data" / "aviator.log").resolve()
    assert config.base_dir == BASE_DIR
    assert config.capture == CaptureConfig()
    assert config.ocr == OCRConfig()
    assert config.strategy == StrategyConfig()


def test_simulation_only_is_a_code_level_lock() -> None:
    assert SIMULATION_ONLY is True
    config = load_config(
        environ={"AVIATOR_LIVE_BETTING": "true", "AVIATOR_MODE": "LIVE"}
    )
    assert not hasattr(config, "live_betting")
    assert not hasattr(config, "mode")


def test_custom_environment_overrides_every_section() -> None:
    env = {
        "AVIATOR_DB_PATH": "var/custom.db",
        "AVIATOR_LOG_LEVEL": "debug",
        "AVIATOR_LOG_FILE": "logs/bot.log",
        "AVIATOR_CAPTURE_MONITOR": "2",
        "AVIATOR_CAPTURE_INTERVAL_SECONDS": "0.5",
        "AVIATOR_REGION_LEFT": "100",
        "AVIATOR_REGION_TOP": "50",
        "AVIATOR_REGION_WIDTH": "640",
        "AVIATOR_REGION_HEIGHT": "360",
        "AVIATOR_TESSERACT_CMD": "C:/Tools/Tesseract/tesseract.exe",
        "AVIATOR_OCR_LANGUAGE": "eng",
        "AVIATOR_OCR_MIN_CONFIDENCE": "0.8",
        "AVIATOR_OCR_PSM": "8",
        "AVIATOR_OCR_CHAR_WHITELIST": "0123456789.x",
        "AVIATOR_SIMULATED_STAKE": "2.5",
        "AVIATOR_MIN_ESTIMATED_PROBABILITY": "0.7",
        "AVIATOR_CASHOUT_TARGETS": "3.0, 1.5, 2.0",
        "AVIATOR_MAX_CONSECUTIVE_LOSSES": "4",
        "AVIATOR_MAX_SESSION_LOSS": "25",
        "AVIATOR_MAX_BETS_PER_SESSION": "12",
        "AVIATOR_MIN_HISTORY_ROUNDS": "80",
    }

    config = load_config(environ=env)

    assert config.database_path == (BASE_DIR / "var" / "custom.db").resolve()
    assert config.log_level == "DEBUG"
    assert config.log_file == (BASE_DIR / "logs" / "bot.log").resolve()
    assert config.capture == CaptureConfig(
        monitor=2,
        region=ScreenRegion(left=100, top=50, width=640, height=360),
        interval_seconds=0.5,
    )
    assert config.capture.region is not None
    assert config.capture.region.as_dict() == {
        "left": 100,
        "top": 50,
        "width": 640,
        "height": 360,
    }
    assert config.ocr == OCRConfig(
        tesseract_cmd="C:/Tools/Tesseract/tesseract.exe",
        language="eng",
        min_confidence=0.8,
        page_segmentation_mode=8,
        char_whitelist="0123456789.x",
    )
    assert config.strategy == StrategyConfig(
        simulated_stake=2.5,
        min_estimated_probability=0.7,
        cash_out_targets=(1.5, 2.0, 3.0),
        max_consecutive_losses=4,
        max_session_loss=25.0,
        max_bets_per_session=12,
        min_history_rounds=80,
    )


def test_absolute_database_path_is_preserved(tmp_path: Path) -> None:
    absolute = tmp_path / "nested" / "aviator.db"
    config = load_config(environ={"AVIATOR_DB_PATH": str(absolute)})
    assert config.database_path == absolute.resolve()


def test_blank_log_file_disables_file_logging() -> None:
    config = load_config(environ={"AVIATOR_LOG_FILE": ""})
    assert config.log_file is None


def test_blank_region_values_mean_full_monitor() -> None:
    config = load_config(
        environ={
            "AVIATOR_REGION_LEFT": " ",
            "AVIATOR_REGION_TOP": "",
            "AVIATOR_REGION_WIDTH": "",
            "AVIATOR_REGION_HEIGHT": "",
        }
    )
    assert config.capture.region is None


def test_dotenv_file_is_loaded_when_explicit_environ_not_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "environ", {})
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "AVIATOR_LOG_LEVEL=DEBUG\n"
        "AVIATOR_SIMULATED_STAKE=4.0\n"
        "AVIATOR_CASHOUT_TARGETS=2.0,1.5\n",
        encoding="utf-8",
    )

    config = load_config(env_file)

    assert config.log_level == "DEBUG"
    assert config.strategy.simulated_stake == 4.0
    assert config.strategy.cash_out_targets == (1.5, 2.0)


def test_missing_explicit_env_file_raises() -> None:
    with pytest.raises(ConfigError, match="Environment file not found"):
        load_config(Path("definitely-missing.env"))


@pytest.mark.parametrize(
    ("env", "expected_message"),
    [
        ({"AVIATOR_LOG_LEVEL": "TRACE"}, "AVIATOR_LOG_LEVEL"),
        ({"AVIATOR_LOG_LEVEL": " "}, "AVIATOR_LOG_LEVEL"),
        ({"AVIATOR_DB_PATH": "   "}, "AVIATOR_DB_PATH"),
        ({"AVIATOR_DB_PATH": ""}, "AVIATOR_DB_PATH"),
        ({"AVIATOR_CAPTURE_MONITOR": "0"}, "capture.monitor"),
        ({"AVIATOR_CAPTURE_MONITOR": "1.5"}, "AVIATOR_CAPTURE_MONITOR"),
        ({"AVIATOR_CAPTURE_MONITOR": ""}, "AVIATOR_CAPTURE_MONITOR"),
        ({"AVIATOR_CAPTURE_INTERVAL_SECONDS": "0"}, "capture.interval_seconds"),
        ({"AVIATOR_CAPTURE_INTERVAL_SECONDS": "-0.1"}, "capture.interval_seconds"),
        ({"AVIATOR_CAPTURE_INTERVAL_SECONDS": "nan"}, "finite"),
        (
            {"AVIATOR_CAPTURE_INTERVAL_SECONDS": "fast"},
            "AVIATOR_CAPTURE_INTERVAL_SECONDS",
        ),
        ({"AVIATOR_REGION_LEFT": "10"}, "Incomplete screen region"),
        (
            {
                "AVIATOR_REGION_LEFT": "-1",
                "AVIATOR_REGION_TOP": "0",
                "AVIATOR_REGION_WIDTH": "10",
                "AVIATOR_REGION_HEIGHT": "10",
            },
            "left and top",
        ),
        (
            {
                "AVIATOR_REGION_LEFT": "0",
                "AVIATOR_REGION_TOP": "0",
                "AVIATOR_REGION_WIDTH": "0",
                "AVIATOR_REGION_HEIGHT": "10",
            },
            "width and height",
        ),
        (
            {
                "AVIATOR_REGION_LEFT": "x",
                "AVIATOR_REGION_TOP": "0",
                "AVIATOR_REGION_WIDTH": "10",
                "AVIATOR_REGION_HEIGHT": "10",
            },
            "AVIATOR_REGION_LEFT",
        ),
        ({"AVIATOR_TESSERACT_CMD": " "}, "AVIATOR_TESSERACT_CMD"),
        ({"AVIATOR_OCR_LANGUAGE": " "}, "AVIATOR_OCR_LANGUAGE"),
        ({"AVIATOR_OCR_MIN_CONFIDENCE": "1.1"}, "min_confidence"),
        ({"AVIATOR_OCR_MIN_CONFIDENCE": "-0.1"}, "min_confidence"),
        ({"AVIATOR_OCR_MIN_CONFIDENCE": "high"}, "AVIATOR_OCR_MIN_CONFIDENCE"),
        ({"AVIATOR_OCR_PSM": "14"}, "page_segmentation_mode"),
        ({"AVIATOR_OCR_PSM": "seven"}, "AVIATOR_OCR_PSM"),
        ({"AVIATOR_OCR_CHAR_WHITELIST": ""}, "AVIATOR_OCR_CHAR_WHITELIST"),
        ({"AVIATOR_SIMULATED_STAKE": "0"}, "simulated_stake"),
        ({"AVIATOR_SIMULATED_STAKE": "inf"}, "finite"),
        ({"AVIATOR_SIMULATED_STAKE": "ten"}, "AVIATOR_SIMULATED_STAKE"),
        ({"AVIATOR_MIN_ESTIMATED_PROBABILITY": "0"}, "min_estimated_probability"),
        ({"AVIATOR_MIN_ESTIMATED_PROBABILITY": "1.01"}, "min_estimated_probability"),
        ({"AVIATOR_CASHOUT_TARGETS": ""}, "AVIATOR_CASHOUT_TARGETS"),
        ({"AVIATOR_CASHOUT_TARGETS": "1.5,abc"}, "AVIATOR_CASHOUT_TARGETS"),
        ({"AVIATOR_CASHOUT_TARGETS": "1.5,,2.0"}, "AVIATOR_CASHOUT_TARGETS"),
        ({"AVIATOR_CASHOUT_TARGETS": "1.5,inf"}, "finite"),
        ({"AVIATOR_CASHOUT_TARGETS": "1.0,2.0"}, "> 1.0"),
        ({"AVIATOR_CASHOUT_TARGETS": "1.5,1.5"}, "duplicates"),
        ({"AVIATOR_MAX_CONSECUTIVE_LOSSES": "0"}, "max_consecutive_losses"),
        ({"AVIATOR_MAX_SESSION_LOSS": "0"}, "max_session_loss"),
        ({"AVIATOR_MAX_BETS_PER_SESSION": "0"}, "max_bets_per_session"),
        ({"AVIATOR_MIN_HISTORY_ROUNDS": "0"}, "min_history_rounds"),
        (
            {"AVIATOR_SIMULATED_STAKE": "60", "AVIATOR_MAX_SESSION_LOSS": "50"},
            "must not exceed",
        ),
    ],
)
def test_invalid_configuration_is_rejected(
    env: dict[str, str], expected_message: str
) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(environ=env)
    assert expected_message in str(excinfo.value)


def test_strategy_config_can_be_constructed_directly_with_defaults() -> None:
    strategy = StrategyConfig()
    assert strategy.simulated_stake == 10.0
    assert strategy.cash_out_targets == (1.5, 2.0, 3.0)
    assert strategy.min_history_rounds == 50
