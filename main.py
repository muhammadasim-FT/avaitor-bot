"""Entry point for Aviator Local Bot.

Without arguments the application boots the foundation: load and validate
configuration, configure structured logging, initialise the SQLite database,
and print a status banner. With ``--ocr-probe`` it also takes exactly one
screenshot, preprocesses the configured region, runs Tesseract OCR, prints the
single-frame reading, and exits. Continuous monitoring, round detection,
prediction, and simulated betting belong to later phases.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from collections.abc import Sequence

from capture.image_processor import ImageProcessingError
from capture.ocr_reader import OCRError, OCRUnavailableError, resolve_tesseract_command
from capture.probe import format_probe_result, run_ocr_probe, save_image
from capture.screen_reader import ScreenCaptureError
from config import (
    APP_NAME,
    APP_VERSION,
    SIMULATION_ONLY,
    AppConfig,
    ConfigError,
    load_config,
)
from database.connection import Database, DatabaseError
from logging_config import setup_logging

LOGGER = logging.getLogger("aviator.main")
PHASE = 2
PROBE_REJECTED_EXIT_CODE = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Aviator Local Bot - local, simulation-only Aviator monitoring and "
            "decision-support application."
        ),
    )
    parser.add_argument(
        "--ocr-probe",
        action="store_true",
        help=(
            "Capture one frame from the configured monitor/region, run OCR, "
            "print the reading, and exit (0 accepted, 3 rejected, 1 runtime "
            "error, 2 configuration/OCR setup error)."
        ),
    )
    parser.add_argument(
        "--save-frame",
        type=str,
        metavar="PATH",
        help=(
            "With --ocr-probe, save the raw captured image (.png, .jpg, "
            ".jpeg, or .bmp)."
        ),
    )
    parser.add_argument(
        "--save-processed",
        type=str,
        metavar="PATH",
        help=(
            "With --ocr-probe, save the preprocessed binary OCR image (.png "
            "recommended)."
        ),
    )
    return parser


def _ocr_status(config: AppConfig) -> tuple[str, str]:
    """Return a display status and detail for the configured Tesseract command."""
    try:
        executable = resolve_tesseract_command(config.ocr.tesseract_cmd)
    except OCRUnavailableError:
        return (
            "NOT FOUND",
            (
                f"Configured command: {config.ocr.tesseract_cmd!r}. "
                "Install Tesseract 5.x or set AVIATOR_TESSERACT_CMD."
            ),
        )
    return ("FOUND", str(executable))


def _render_status(config: AppConfig, schema_version: int) -> str:
    region = config.capture.region
    if region is None:
        region_text = f"full monitor {config.capture.monitor}"
    else:
        region_text = (
            f"monitor {config.capture.monitor}, "
            f"left={region.left}, top={region.top}, "
            f"width={region.width}, height={region.height}"
        )
    log_file_text = str(config.log_file) if config.log_file is not None else "disabled"
    mode = "SIMULATION ONLY" if SIMULATION_ONLY else "UNEXPECTED"
    ocr_status, ocr_detail = _ocr_status(config)
    lines = [
        "====================================",
        "       AVIATOR LOCAL BOT",
        "====================================",
        "",
        "Phase: 2 - Screen Capture and OCR Proof of Concept",
        "Monitoring: NOT STARTED (Phase 3)",
        f"Execution Mode: {mode}",
        "Database: READY",
        f"  Path: {config.database_path}",
        f"  Schema Version: {schema_version}",
        f"Log Level: {config.log_level}",
        f"Log File: {log_file_text}",
        f"Capture Region: {region_text}",
        f"OCR Executable: {ocr_status}",
        f"  {ocr_detail}",
        (
            f"  Language: {config.ocr.language} "
            f"(minimum confidence {config.ocr.min_confidence:.2f})"
        ),
        "",
        f"{APP_NAME} v{APP_VERSION}",
        "No capture is running. Use --ocr-probe to test one screenshot and OCR pass.",
        "====================================",
    ]
    return "\n".join(lines)


def _run_probe(
    config: AppConfig,
    *,
    save_frame: str | None,
    save_processed: str | None,
) -> int:
    LOGGER.info(
        "ocr_probe_started",
        extra={
            "event": "ocr_probe_started",
            "monitor": config.capture.monitor,
        },
    )
    try:
        result = run_ocr_probe(config)
    except OCRUnavailableError as exc:
        LOGGER.error(
            "ocr_unavailable",
            extra={"event": "ocr_unavailable", "error": str(exc)},
        )
        print(f"OCR unavailable: {exc}", file=sys.stderr)
        return 2
    except ScreenCaptureError as exc:
        LOGGER.error(
            "capture_failed",
            extra={"event": "capture_failed", "error": str(exc)},
        )
        print(f"Screen capture error: {exc}", file=sys.stderr)
        return 1
    except OCRError as exc:
        LOGGER.error(
            "ocr_failed",
            extra={"event": "ocr_failed", "error": str(exc)},
        )
        print(f"OCR error: {exc}", file=sys.stderr)
        return 1
    except ImageProcessingError as exc:
        LOGGER.error(
            "image_preprocessing_failed",
            extra={"event": "image_preprocessing_failed", "error": str(exc)},
        )
        print(f"Image preprocessing error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        LOGGER.error(
            "ocr_probe_io_failed",
            extra={"event": "ocr_probe_io_failed", "error": str(exc)},
        )
        print(f"OCR probe I/O error: {exc}", file=sys.stderr)
        return 1

    saved_lines: list[str] = []
    try:
        if save_frame is not None:
            saved_lines.append(
                f"Saved Frame: {save_image(save_frame, result.frame.image)}"
            )
        if save_processed is not None:
            saved_lines.append(
                f"Saved Processed: {save_image(save_processed, result.processed_image)}"
            )
    except (ImageProcessingError, OSError) as exc:
        LOGGER.error(
            "probe_image_save_failed",
            extra={"event": "probe_image_save_failed", "error": str(exc)},
        )
        print(f"Could not save probe image: {exc}", file=sys.stderr)
        return 1

    frame = result.frame
    reading = result.reading
    LOGGER.info(
        "ocr_probe_completed",
        extra={
            "event": "ocr_probe_completed",
            "monitor": frame.monitor.number,
            "left": frame.area.left,
            "top": frame.area.top,
            "width": frame.area.width,
            "height": frame.area.height,
            "status": reading.status.value,
            "accepted": reading.accepted,
            "raw_text": reading.raw_text,
            "text": reading.text,
            "confidence": round(reading.confidence, 4),
            "multiplier": reading.multiplier,
            "capture_seconds": round(result.capture_seconds, 4),
            "ocr_seconds": round(result.ocr_seconds, 4),
        },
    )
    report = [format_probe_result(result, config), *saved_lines]
    print("\n".join(report))
    return 0 if reading.accepted else PROBE_REJECTED_EXIT_CODE


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args([] if argv is None else list(argv))
    if (args.save_frame is not None or args.save_processed is not None) and not (
        args.ocr_probe
    ):
        print(
            "--save-frame and --save-processed require --ocr-probe.",
            file=sys.stderr,
        )
        return 2

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        setup_logging(config.log_level, config.log_file)
    except (OSError, ValueError) as exc:
        print(f"Logging setup failed: {exc}", file=sys.stderr)
        return 2

    LOGGER.info(
        "application_starting",
        extra={
            "event": "application_starting",
            "version": APP_VERSION,
            "phase": PHASE,
        },
    )

    database = Database(config.database_path)
    try:
        database.initialize()
        schema_version = database.schema_version()
    except (DatabaseError, OSError, sqlite3.Error) as exc:
        LOGGER.error(
            "database_initialization_failed",
            extra={"event": "database_initialization_failed", "error": str(exc)},
        )
        print(f"Database error: {exc}", file=sys.stderr)
        return 1

    LOGGER.info(
        "database_ready",
        extra={
            "event": "database_ready",
            "database_path": str(config.database_path),
            "schema_version": schema_version,
        },
    )

    if args.ocr_probe:
        return _run_probe(
            config,
            save_frame=args.save_frame,
            save_processed=args.save_processed,
        )

    print(_render_status(config, schema_version))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130) from None
