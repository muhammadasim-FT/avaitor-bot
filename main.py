"""Entry point for Aviator Local Bot.

Phase 1 only boots the foundation: load and validate configuration, configure
structured logging, and initialise the SQLite database. Screen capture, OCR,
analysis and simulation are added in later phases.
"""

from __future__ import annotations

import logging
import sqlite3
import sys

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
    lines = [
        "====================================",
        "       AVIATOR LOCAL BOT",
        "====================================",
        "",
        "Phase: 1 - Foundation",
        "Monitoring: NOT STARTED (Phase 2)",
        f"Execution Mode: {mode}",
        "Database: READY",
        f"  Path: {config.database_path}",
        f"  Schema Version: {schema_version}",
        f"Log Level: {config.log_level}",
        f"Log File: {log_file_text}",
        f"Capture Region: {region_text}",
        "",
        f"{APP_NAME} v{APP_VERSION}",
        "Foundation checks passed. Exiting cleanly; no capture is running yet.",
        "====================================",
    ]
    return "\n".join(lines)


def main() -> int:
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
        extra={"event": "application_starting", "version": APP_VERSION, "phase": 1},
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
    print(_render_status(config, schema_version))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130) from None
