"""Entry point for Aviator Local Bot.

Without arguments the application boots the foundation: load and validate
configuration, configure structured logging, initialise the SQLite database,
and print a status banner. With ``--ocr-probe`` it also takes exactly one
screenshot, preprocesses the configured region, runs Tesseract OCR, prints the
single-frame reading, and exits. ``--monitor`` watches the region continuously,
records rounds and runs simulated bets. ``--stats``, ``--backtest``,
``--import-history`` and ``--export-history`` work on the stored history.
Nothing here ever clicks, types, or places a real bet.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from capture.image_processor import ImageProcessingError
from capture.ocr_reader import OCRError, OCRUnavailableError, resolve_tesseract_command
from capture.probe import format_probe_result, run_ocr_probe, save_image
from analysis.report import LiveReporter, build_analysis, build_report
from automation.game_controller import GameController
from capture.ocr_reader import OCRReader
from capture.screen_reader import ScreenCaptureError, ScreenReader
from config import (
    APP_NAME,
    APP_VERSION,
    SIMULATION_ONLY,
    AppConfig,
    ConfigError,
    load_config,
)
from database.connection import Database, DatabaseError
from database.models import VerificationStatus, list_rounds
from engine.backtester import BettingRecord, run_backtest
from engine.history import (
    HistoryError,
    export_history_csv,
    import_history,
    load_crash_history,
    read_history_csv,
    summarize_history,
)
from engine.multiplier_detector import MultiplierDetector
from engine.predictor import estimate
from engine.signals import consecutive_runs, evaluate_signals, rolling_stats
from live.browser import BrowserError, open_in_chrome
from live.observation import run_observation
from live.region_selector import select_region
from live.window import (
    DEFAULT_TITLE,
    Win32Windows,
    WindowRegion,
    WindowUnavailable,
    load_region,
    save_region,
)
from logging_config import setup_logging

LOGGER = logging.getLogger("aviator.main")
PHASE = 7
PROBE_REJECTED_EXIT_CODE = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Aviator Local Bot - local, simulation-only Aviator monitoring and "
            "decision-support application."
        ),
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--monitor",
        action="store_true",
        help="Watch the region, record rounds and simulate bets until Ctrl+C.",
    )
    actions.add_argument(
        "--stats", action="store_true", help="Summarise stored history and estimates."
    )
    actions.add_argument(
        "--signals",
        action="store_true",
        help="Test whether any pattern in past rounds changes the next outcome.",
    )
    actions.add_argument(
        "--select-region",
        action="store_true",
        help="Drag the multiplier area inside the Chrome game window and save it.",
    )
    actions.add_argument(
        "--observe",
        action="store_true",
        help="LIVE_OBSERVATION: watch the Chrome window; no bets, real or virtual.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="With --observe, also make virtual entries with a virtual balance.",
    )
    parser.add_argument(
        "--open",
        metavar="URL",
        help="With --observe, open this page in Chrome first, then track it.",
    )
    parser.add_argument(
        "--window-title",
        default=DEFAULT_TITLE,
        help="With --select-region, text in the Chrome window title.",
    )
    actions.add_argument(
        "--report", action="store_true", help="Print the prediction report as JSON."
    )
    actions.add_argument(
        "--analyze",
        action="store_true",
        help="Print distribution, anomaly, independence and strategy analysis as JSON.",
    )
    actions.add_argument(
        "--backtest",
        action="store_true",
        help="Replay stored history chronologically against simple baselines.",
    )
    actions.add_argument(
        "--import-history", metavar="CSV", help="Import verified rounds from a CSV file."
    )
    actions.add_argument(
        "--export-history", metavar="CSV", help="Export verified rounds to a CSV file."
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        metavar="N",
        help="With --monitor, stop after N verified rounds.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        metavar="SECONDS",
        help="With --monitor, stop after this many seconds.",
    )
    actions.add_argument(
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
        "Phase: 7 - Integrated",
        "Monitoring: NOT STARTED (use --monitor)",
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
        "See --help for --monitor, --stats, --backtest and history import/export.",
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


def _run_monitor(
    config: AppConfig,
    database: Database,
    *,
    max_rounds: int | None,
    duration: float | None,
) -> int:
    try:
        ocr = OCRReader(config.ocr)
        ocr.check_ready()
        data_dir = config.database_path.parent
        reporter = LiveReporter(
            database,
            config.strategy,
            data_dir / "report.json",
            data_dir / "research_signals.jsonl",
        )
        controller = GameController(config, database, on_verified=reporter.round_verified)
        print("SIMULATION ONLY - watching the screen. Press Ctrl+C to stop.")
        try:
            with ScreenReader() as screen:
                detector = MultiplierDetector(config.capture, screen, ocr)
                controller.run(detector.sample, max_rounds=max_rounds, duration=duration)
        finally:
            reporter.close()
    except OCRUnavailableError as exc:
        print(f"OCR unavailable: {exc}", file=sys.stderr)
        return 2
    except (ScreenCaptureError, OCRError, ImageProcessingError, sqlite3.Error) as exc:
        LOGGER.error("monitor_failed", extra={"event": "monitor_failed", "error": str(exc)})
        print(f"Monitoring failed: {exc}", file=sys.stderr)
        return 1
    state = controller.session.state
    print(
        f"Rounds verified: {controller.verified_rounds}, "
        f"incomplete: {controller.abandoned_rounds}. "
        f"Simulated bets: {state.bets}, wins: {controller.session.wins}, "
        f"net: {state.net:+.2f}."
    )
    return 0


def _open_and_prepare(
    args: argparse.Namespace, region_path: Path
) -> WindowRegion | None:
    """Open the page, wait for the user, and reuse or select the game region."""
    open_in_chrome(args.open)
    input("Sign in or choose demo mode in Chrome. When the game is running, press Enter...")
    windows = Win32Windows()
    try:
        region = load_region(region_path)
    except WindowUnavailable:
        region = None
    if region is not None:
        window = windows.find(region.title)
        if window is not None and (window.width, window.height) == (
            region.window_width,
            region.window_height,
        ):
            return region
        print("The saved region does not fit this window; select it again.")
    region = select_region(windows, args.window_title)
    if region is not None:
        save_region(region_path, region)
    return region


def _run_live(
    args: argparse.Namespace, config: AppConfig, database: Database
) -> int:
    region_path = config.database_path.parent / "region.json"
    try:
        if args.select_region:
            region = select_region(Win32Windows(), args.window_title)
            if region is None:
                print("Cancelled; nothing saved.")
                return 1
            save_region(region_path, region)
            print(f"Saved {region.width}x{region.height} region to {region_path}")
            return 0
        ocr = OCRReader(config.ocr)
        ocr.check_ready()
        if args.open is not None:
            region = _open_and_prepare(args, region_path)
            if region is None:
                print("Cancelled; nothing observed.")
                return 1
        else:
            region = load_region(region_path)
        print(
            "LIVE_SIMULATION - virtual money only. Ctrl+C to stop."
            if args.simulate
            else "LIVE_OBSERVATION - no bets are placed or simulated. Ctrl+C to stop."
        )
        session_dir = run_observation(
            config,
            database,
            Win32Windows(),
            region,
            ocr,
            max_rounds=args.max_rounds,
            duration=args.duration,
            simulate=args.simulate,
        )
    except OCRUnavailableError as exc:
        print(f"OCR unavailable: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("Cancelled.", file=sys.stderr)
        return 130
    except (
        BrowserError,
        WindowUnavailable,
        ScreenCaptureError,
        OCRError,
        ImageProcessingError,
        sqlite3.Error,
        OSError,
    ) as exc:
        LOGGER.error("observation_failed", extra={"event": "observation_failed", "error": str(exc)})
        print(f"Observation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Session report: {session_dir / 'session_report.json'}")
    return 0


def _render_stats(config: AppConfig, database: Database) -> str:
    summary = summarize_history(database)
    lines = [f"Verified rounds: {summary.verified} (incomplete: {summary.incomplete})"]
    if summary.verified:
        lines.append(
            f"Crash multiplier: median {summary.median:.2f}x, mean {summary.mean:.2f}x, "
            f"range {summary.minimum:g}x-{summary.maximum:g}x"
        )
        with database.connection() as conn:
            history = load_crash_history(conn)
        lines.append("Historical frequency (95% interval) vs theoretical baseline:")
        for target in config.strategy.cash_out_targets:
            e = estimate(history, target, config.strategy.house_edge)
            lines.append(
                f"  >= {target:g}x: {e.probability:.3f} ({e.lower:.3f}-{e.upper:.3f}), "
                f"baseline {e.baseline:.3f}"
            )
    lines.append("These describe past rounds. They do not predict the next one.")
    return "\n".join(lines)


def _render_signals(config: AppConfig, database: Database) -> str:
    with database.connection() as conn:
        # Every status, so that unverified rounds break the sequence.
        rounds = list_rounds(conn)
    history = [
        r.crash_multiplier
        for r in rounds
        if r.verification_status is VerificationStatus.VERIFIED
        and r.crash_multiplier is not None
    ]
    results = evaluate_signals(
        consecutive_runs(rounds), config.strategy.cash_out_targets
    )
    lines = [f"SIGNAL TEST ({len(history)} verified rounds)"]
    for stats in rolling_stats(history):
        lines.append(
            f"Last {stats.window}: median {stats.median:.2f}x, mean {stats.mean:.2f}x"
        )
    if not results:
        return "\n".join([*lines, "Not enough consecutive rounds to test any signal."])
    lines.append("Chance of reaching the target when the signal is on vs off:")
    for r in results:
        verdict = "HOLDS UP" if r.holds_up else "no evidence"
        now = " [on now]" if r.active_now else ""
        lines.append(
            f"  {r.signal:<30} >= {r.target:g}x: {r.on_rate:.2f} (n={r.on_rounds}) "
            f"vs {r.off_rate:.2f} (n={r.off_rounds})  p={r.p_value:.3f}  {verdict}{now}"
        )
    found = sum(r.holds_up for r in results)
    lines.append(
        f"{found} of {len(results)} signal/target pairs hold up."
        if found
        else "No signal holds up: past rounds give no usable hint about the next one."
    )
    return "\n".join(lines)


def _record_line(record: BettingRecord) -> str:
    roi = record.return_on_stake
    roi_text = f"{roi:+.1%}" if roi is not None else "n/a"
    return (
        f"  {record.name:<14} bets {record.bets:>5}  wins {record.wins:>5}  "
        f"net {record.net:>+10.2f}  return {roi_text}"
    )


def _render_backtest(config: AppConfig, database: Database) -> str:
    with database.connection() as conn:
        history = load_crash_history(conn)
    report = run_backtest(history, config.strategy)
    if not report.evaluated:
        return (
            f"Insufficient data: {report.rounds} verified round(s); more than "
            f"{config.strategy.min_history_rounds} are needed."
        )
    lines = [
        "CHRONOLOGICAL BACKTEST (simulation only)",
        f"Rounds: {report.rounds}, evaluated: {report.evaluated}",
        _record_line(report.strategy),
        *[_record_line(record) for record in report.baselines],
        "Forecast Brier score (lower is better), estimate vs baseline:",
        *[
            f"  >= {c.target:g}x: {c.estimate_brier:.4f} vs {c.baseline_brier:.4f} "
            f"(predicted {c.mean_predicted:.3f}, observed {c.observed_rate:.3f})"
            for c in report.calibrations
        ],
        "Past results do not show that any strategy will be profitable.",
    ]
    return "\n".join(lines)


def _run_history_command(
    args: argparse.Namespace, config: AppConfig, database: Database
) -> int:
    try:
        if args.stats:
            print(_render_stats(config, database))
        elif args.report:
            print(json.dumps(build_report(database, config.strategy), indent=2))
        elif args.analyze:
            print(json.dumps(build_analysis(database, config.strategy), indent=2))
        elif args.signals:
            print(_render_signals(config, database))
        elif args.backtest:
            print(_render_backtest(config, database))
        elif args.import_history is not None:
            rows = read_history_csv(args.import_history)
            imported, duplicates = import_history(database, rows)
            print(f"Imported {imported} round(s); skipped {duplicates} duplicate(s).")
        else:
            count = export_history_csv(database, args.export_history)
            print(f"Exported {count} round(s) to {args.export_history}")
    except (HistoryError, OSError, UnicodeError, sqlite3.Error) as exc:
        print(f"History error: {exc}", file=sys.stderr)
        return 1
    return 0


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

    if (args.max_rounds is not None or args.duration is not None) and not (
        args.monitor or args.observe
    ):
        print("--max-rounds and --duration require --monitor or --observe.", file=sys.stderr)
        return 2
    if (args.max_rounds is not None and args.max_rounds < 1) or (
        args.duration is not None and not args.duration > 0
    ):
        print("--max-rounds and --duration must be positive.", file=sys.stderr)
        return 2

    if args.simulate and not args.observe:
        print("--simulate requires --observe.", file=sys.stderr)
        return 2
    if args.open is not None and not args.observe:
        print("--open requires --observe.", file=sys.stderr)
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

    if args.observe or args.select_region:
        return _run_live(args, config, database)
    if args.monitor:
        return _run_monitor(
            config, database, max_rounds=args.max_rounds, duration=args.duration
        )
    if (
        args.stats
        or args.signals
        or args.report
        or args.analyze
        or args.backtest
        or args.import_history is not None
        or args.export_history is not None
    ):
        return _run_history_command(args, config, database)

    print(_render_status(config, schema_version))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130) from None
