"""Application configuration for Aviator Local Bot.

Values are read from environment variables, optionally populated from a
project-root ``.env`` file. Everything is validated during startup so that a
bad setting fails fast with a clear error instead of surfacing later inside
the capture loop.

The application is permanently simulation-only. There is deliberately no
setting that enables real-money execution.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

APP_NAME = "Aviator Local Bot"
APP_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
SIMULATION_ONLY = True

_DEFAULT_DB_PATH = "data/aviator.db"
_DEFAULT_LOG_FILE = "data/aviator.log"
_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_REGION_VARIABLES = (
    "AVIATOR_REGION_LEFT",
    "AVIATOR_REGION_TOP",
    "AVIATOR_REGION_WIDTH",
    "AVIATOR_REGION_HEIGHT",
)


class ConfigError(ValueError):
    """Raised when a configuration value is missing or invalid."""


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass(frozen=True, slots=True)
class ScreenRegion:
    """A rectangular capture area in physical screen pixels."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.left < 0 or self.top < 0:
            raise ConfigError("capture.region left and top must be >= 0.")
        if self.width <= 0 or self.height <= 0:
            raise ConfigError("capture.region width and height must be > 0.")

    def as_dict(self) -> dict[str, int]:
        """Return a copy suitable for an MSS ``grab`` region argument."""
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    """Screen capture settings.

    ``monitor`` uses MSS numbering: 1 is the primary monitor, 2 and above are
    secondary monitors. ``region`` is an optional crop relative to that
    monitor; when it is ``None`` the whole monitor is captured.
    """

    monitor: int = 1
    region: ScreenRegion | None = None
    interval_seconds: float = 0.25

    def __post_init__(self) -> None:
        if (
            isinstance(self.monitor, bool)
            or not isinstance(self.monitor, int)
            or self.monitor < 1
        ):
            raise ConfigError("capture.monitor must be an integer >= 1.")
        if (
            not _is_finite_number(self.interval_seconds)
            or float(self.interval_seconds) <= 0.0
        ):
            raise ConfigError("capture.interval_seconds must be a finite number > 0.")


@dataclass(frozen=True, slots=True)
class OCRConfig:
    """Tesseract OCR settings. Confidence values are normalised to 0.0-1.0."""

    tesseract_cmd: str = "tesseract"
    language: str = "eng"
    min_confidence: float = 0.65
    page_segmentation_mode: int = 7
    char_whitelist: str = "0123456789.xX"

    def __post_init__(self) -> None:
        if not self.tesseract_cmd.strip():
            raise ConfigError("ocr.tesseract_cmd must not be empty.")
        if not self.language.strip():
            raise ConfigError("ocr.language must not be empty.")
        if (
            not _is_finite_number(self.min_confidence)
            or not 0.0 <= float(self.min_confidence) <= 1.0
        ):
            raise ConfigError("ocr.min_confidence must be in the range 0.0 to 1.0.")
        if (
            isinstance(self.page_segmentation_mode, bool)
            or not isinstance(self.page_segmentation_mode, int)
            or not 0 <= self.page_segmentation_mode <= 13
        ):
            raise ConfigError(
                "ocr.page_segmentation_mode must be an integer from 0 to 13."
            )
        if not self.char_whitelist:
            raise ConfigError("ocr.char_whitelist must not be empty.")


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """Risk limits and target selection inputs for the decision strategy."""

    simulated_stake: float = 10.0
    min_estimated_probability: float = 0.60
    cash_out_targets: tuple[float, ...] = (1.5, 2.0, 3.0)
    max_consecutive_losses: int = 3
    max_session_loss: float = 50.0
    max_bets_per_session: int = 20
    min_history_rounds: int = 50
    house_edge: float = 0.03
    payout_fee: float = 0.0
    virtual_balance: float = 1000.0
    max_stake_fraction: float = 0.05

    def __post_init__(self) -> None:
        if not _is_finite_number(self.house_edge) or not 0.0 <= self.house_edge < 1.0:
            raise ConfigError("strategy.house_edge must be in the range [0.0, 1.0).")
        if not _is_finite_number(self.payout_fee) or not 0.0 <= self.payout_fee < 1.0:
            raise ConfigError("strategy.payout_fee must be in the range [0.0, 1.0).")
        if not _is_finite_number(self.virtual_balance) or self.virtual_balance <= 0.0:
            raise ConfigError("strategy.virtual_balance must be a finite number > 0.")
        if (
            not _is_finite_number(self.max_stake_fraction)
            or not 0.0 < self.max_stake_fraction <= 1.0
        ):
            raise ConfigError("strategy.max_stake_fraction must be in (0.0, 1.0].")
        if (
            not _is_finite_number(self.simulated_stake)
            or float(self.simulated_stake) <= 0.0
        ):
            raise ConfigError("strategy.simulated_stake must be a finite number > 0.")
        if (
            not _is_finite_number(self.min_estimated_probability)
            or not 0.0 < float(self.min_estimated_probability) <= 1.0
        ):
            raise ConfigError(
                "strategy.min_estimated_probability must be in the range (0.0, 1.0]."
            )
        if not self.cash_out_targets:
            raise ConfigError(
                "strategy.cash_out_targets must contain at least one target."
            )
        if any(
            not _is_finite_number(target) or float(target) <= 1.0
            for target in self.cash_out_targets
        ):
            raise ConfigError(
                "Every strategy.cash_out_targets value must be a finite number > 1.0."
            )
        if len(set(self.cash_out_targets)) != len(self.cash_out_targets):
            raise ConfigError("strategy.cash_out_targets must not contain duplicates.")
        if (
            isinstance(self.max_consecutive_losses, bool)
            or not isinstance(self.max_consecutive_losses, int)
            or self.max_consecutive_losses < 1
        ):
            raise ConfigError(
                "strategy.max_consecutive_losses must be an integer >= 1."
            )
        if (
            not _is_finite_number(self.max_session_loss)
            or float(self.max_session_loss) <= 0.0
        ):
            raise ConfigError("strategy.max_session_loss must be a finite number > 0.")
        if (
            isinstance(self.max_bets_per_session, bool)
            or not isinstance(self.max_bets_per_session, int)
            or self.max_bets_per_session < 1
        ):
            raise ConfigError("strategy.max_bets_per_session must be an integer >= 1.")
        if (
            isinstance(self.min_history_rounds, bool)
            or not isinstance(self.min_history_rounds, int)
            or self.min_history_rounds < 1
        ):
            raise ConfigError("strategy.min_history_rounds must be an integer >= 1.")
        if float(self.simulated_stake) > float(self.max_session_loss):
            raise ConfigError(
                "strategy.simulated_stake must not exceed strategy.max_session_loss."
            )


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Thresholds used to recognise where rounds start and end."""

    stable_readings: int = 3
    stable_seconds: float = 1.0
    gap_seconds: float = 1.5
    timeout_seconds: float = 5.0
    max_jump_factor: float = 1.5

    def __post_init__(self) -> None:
        if (
            isinstance(self.stable_readings, bool)
            or not isinstance(self.stable_readings, int)
            or self.stable_readings < 2
        ):
            raise ConfigError("detection.stable_readings must be an integer >= 2.")
        for name in ("stable_seconds", "gap_seconds", "timeout_seconds"):
            value = getattr(self, name)
            if not _is_finite_number(value) or value <= 0.0:
                raise ConfigError(f"detection.{name} must be a finite number > 0.")
        if not _is_finite_number(self.max_jump_factor) or self.max_jump_factor <= 1.0:
            raise ConfigError("detection.max_jump_factor must be a finite number > 1.0.")


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Fully validated application configuration."""

    database_path: Path
    log_level: str
    log_file: Path | None
    capture: CaptureConfig
    ocr: OCRConfig
    strategy: StrategyConfig
    base_dir: Path = BASE_DIR
    detection: DetectionConfig = DetectionConfig()


def _clean(source: Mapping[str, str], name: str) -> str | None:
    raw = source.get(name)
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _required_text(source: Mapping[str, str], name: str, default: str) -> str:
    value = _clean(source, name)
    if value is not None:
        return value
    if name in source:
        raise ConfigError(f"{name} must not be blank.")
    return default


def _parse_int(source: Mapping[str, str], name: str, default: int) -> int:
    value = _clean(source, name)
    if value is None:
        if name in source:
            raise ConfigError(f"{name} must be an integer and must not be blank.")
        return default
    try:
        return int(value, 10)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {value!r}.") from None


def _parse_float(source: Mapping[str, str], name: str, default: float) -> float:
    value = _clean(source, name)
    if value is None:
        if name in source:
            raise ConfigError(f"{name} must be a number and must not be blank.")
        return default
    try:
        parsed = float(value)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {value!r}.") from None
    if not math.isfinite(parsed):
        raise ConfigError(f"{name} must be a finite number, got {value!r}.")
    return parsed


def _parse_csv_floats(
    source: Mapping[str, str], name: str, default: tuple[float, ...]
) -> tuple[float, ...]:
    value = _clean(source, name)
    if value is None:
        if name in source:
            raise ConfigError(
                f"{name} must be a comma-separated list of numbers and must not be blank."
            )
        return default
    parts = [part.strip() for part in value.split(",")]
    if any(not part for part in parts):
        raise ConfigError(
            f"{name} must be a comma-separated list of numbers, got {value!r}."
        )
    try:
        parsed = tuple(float(part) for part in parts)
    except ValueError:
        raise ConfigError(
            f"{name} must be a comma-separated list of numbers, got {value!r}."
        ) from None
    if any(not math.isfinite(item) for item in parsed):
        raise ConfigError(f"{name} must contain only finite numbers, got {value!r}.")
    return tuple(sorted(parsed))


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve(strict=False)


def _parse_region(source: Mapping[str, str]) -> ScreenRegion | None:
    raw_values = {name: _clean(source, name) for name in _REGION_VARIABLES}
    provided = [name for name, value in raw_values.items() if value is not None]
    if not provided:
        return None
    if len(provided) != len(_REGION_VARIABLES):
        missing = ", ".join(name for name, value in raw_values.items() if value is None)
        raise ConfigError(
            "Incomplete screen region: set all four of "
            f"{', '.join(_REGION_VARIABLES)} or leave all blank. Missing: {missing}."
        )
    converted: dict[str, int] = {}
    for name in _REGION_VARIABLES:
        raw = raw_values[name]
        assert raw is not None
        try:
            converted[name] = int(raw, 10)
        except ValueError:
            raise ConfigError(f"{name} must be an integer, got {raw!r}.") from None
    return ScreenRegion(
        left=converted["AVIATOR_REGION_LEFT"],
        top=converted["AVIATOR_REGION_TOP"],
        width=converted["AVIATOR_REGION_WIDTH"],
        height=converted["AVIATOR_REGION_HEIGHT"],
    )


def _parse_capture(source: Mapping[str, str]) -> CaptureConfig:
    try:
        return CaptureConfig(
            monitor=_parse_int(source, "AVIATOR_CAPTURE_MONITOR", 1),
            region=_parse_region(source),
            interval_seconds=_parse_float(
                source, "AVIATOR_CAPTURE_INTERVAL_SECONDS", 0.25
            ),
        )
    except ConfigError as exc:
        raise ConfigError(f"Invalid capture configuration: {exc}") from exc


def _parse_ocr(source: Mapping[str, str]) -> OCRConfig:
    try:
        return OCRConfig(
            tesseract_cmd=_required_text(source, "AVIATOR_TESSERACT_CMD", "tesseract"),
            language=_required_text(source, "AVIATOR_OCR_LANGUAGE", "eng"),
            min_confidence=_parse_float(source, "AVIATOR_OCR_MIN_CONFIDENCE", 0.65),
            page_segmentation_mode=_parse_int(source, "AVIATOR_OCR_PSM", 7),
            char_whitelist=_required_text(
                source, "AVIATOR_OCR_CHAR_WHITELIST", "0123456789.xX"
            ),
        )
    except ConfigError as exc:
        raise ConfigError(f"Invalid OCR configuration: {exc}") from exc


def _parse_strategy(source: Mapping[str, str]) -> StrategyConfig:
    try:
        return StrategyConfig(
            simulated_stake=_parse_float(source, "AVIATOR_SIMULATED_STAKE", 10.0),
            min_estimated_probability=_parse_float(
                source, "AVIATOR_MIN_ESTIMATED_PROBABILITY", 0.60
            ),
            cash_out_targets=_parse_csv_floats(
                source, "AVIATOR_CASHOUT_TARGETS", (1.5, 2.0, 3.0)
            ),
            max_consecutive_losses=_parse_int(
                source, "AVIATOR_MAX_CONSECUTIVE_LOSSES", 3
            ),
            max_session_loss=_parse_float(source, "AVIATOR_MAX_SESSION_LOSS", 50.0),
            max_bets_per_session=_parse_int(source, "AVIATOR_MAX_BETS_PER_SESSION", 20),
            min_history_rounds=_parse_int(source, "AVIATOR_MIN_HISTORY_ROUNDS", 50),
            house_edge=_parse_float(source, "AVIATOR_HOUSE_EDGE", 0.03),
            payout_fee=_parse_float(source, "AVIATOR_PAYOUT_FEE", 0.0),
            virtual_balance=_parse_float(source, "AVIATOR_VIRTUAL_BALANCE", 1000.0),
            max_stake_fraction=_parse_float(source, "AVIATOR_MAX_STAKE_FRACTION", 0.05),
        )
    except ConfigError as exc:
        raise ConfigError(f"Invalid strategy configuration: {exc}") from exc


def _parse_detection(source: Mapping[str, str]) -> DetectionConfig:
    try:
        return DetectionConfig(
            stable_readings=_parse_int(source, "AVIATOR_CRASH_STABLE_READINGS", 3),
            stable_seconds=_parse_float(source, "AVIATOR_CRASH_STABLE_SECONDS", 1.0),
            gap_seconds=_parse_float(source, "AVIATOR_ROUND_GAP_SECONDS", 1.5),
            timeout_seconds=_parse_float(source, "AVIATOR_ROUND_TIMEOUT_SECONDS", 5.0),
            max_jump_factor=_parse_float(source, "AVIATOR_MAX_JUMP_FACTOR", 1.5),
        )
    except ConfigError as exc:
        raise ConfigError(f"Invalid detection configuration: {exc}") from exc


def _parse_logging_paths(source: Mapping[str, str]) -> Path | None:
    if "AVIATOR_LOG_FILE" not in source:
        return _resolve_path(_DEFAULT_LOG_FILE, BASE_DIR)
    raw = str(source["AVIATOR_LOG_FILE"]).strip()
    if not raw:
        return None
    return _resolve_path(raw, BASE_DIR)


def load_config(
    env_file: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load and validate configuration.

    Args:
        env_file: Optional path to a dotenv file. Defaults to ``.env`` in the
            project root when ``environ`` is not supplied.
        environ: Explicit environment mapping. When provided, no dotenv file
            is read; this keeps tests and callers deterministic.

    Raises:
        ConfigError: If any value fails validation.
    """

    if environ is None:
        dotenv_path = env_file if env_file is not None else BASE_DIR / ".env"
        if env_file is not None and not dotenv_path.is_file():
            raise ConfigError(f"Environment file not found: {dotenv_path}")
        if dotenv_path.is_file():
            load_dotenv(dotenv_path=dotenv_path, override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = environ

    database_raw = _required_text(source, "AVIATOR_DB_PATH", _DEFAULT_DB_PATH)
    log_level = _required_text(source, "AVIATOR_LOG_LEVEL", "INFO").upper()
    if log_level not in _LOG_LEVELS:
        raise ConfigError(
            f"AVIATOR_LOG_LEVEL must be one of {', '.join(sorted(_LOG_LEVELS))}, got {log_level!r}."
        )

    return AppConfig(
        database_path=_resolve_path(database_raw, BASE_DIR),
        log_level=log_level,
        log_file=_parse_logging_paths(source),
        capture=_parse_capture(source),
        ocr=_parse_ocr(source),
        strategy=_parse_strategy(source),
        base_dir=BASE_DIR,
        detection=_parse_detection(source),
    )
