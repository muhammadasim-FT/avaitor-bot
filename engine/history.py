"""Verified round history: recovery, validation, CSV import/export and summary."""

from __future__ import annotations

import csv
import math
import sqlite3
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from database.connection import Database
from database.models import (
    DecisionType,
    SimulationOutcome,
    VerificationStatus,
    create_round,
    get_decision_for_round,
    get_round_by_number,
    get_simulation_result,
    list_rounds,
    mark_round_incomplete,
    record_simulation_result,
    to_db_timestamp,
    verify_round,
)

CSV_COLUMNS = ("round_number", "start_time", "end_time", "crash_multiplier")


class HistoryError(ValueError):
    """Raised when imported history is not valid."""


@dataclass(frozen=True, slots=True)
class HistoryRow:
    round_number: int | None
    start_time: datetime
    end_time: datetime
    crash_multiplier: float


@dataclass(frozen=True, slots=True)
class HistorySummary:
    verified: int
    incomplete: int
    mean: float | None = None
    median: float | None = None
    minimum: float | None = None
    maximum: float | None = None


def load_crash_history(conn: sqlite3.Connection) -> list[float]:
    """Verified crash multipliers, oldest first."""
    rounds = list_rounds(conn, status=VerificationStatus.VERIFIED)
    return [r.crash_multiplier for r in rounds if r.crash_multiplier is not None]


def close_round_without_result(conn: sqlite3.Connection, round_id: int) -> None:
    """Mark a round incomplete and void any unsettled simulated bet on it."""
    mark_round_incomplete(conn, round_id)
    decision = get_decision_for_round(conn, round_id)
    if (
        decision is not None
        and decision.id is not None
        and decision.decision is DecisionType.BET
        and get_simulation_result(conn, decision.id) is None
    ):
        record_simulation_result(
            conn,
            decision_id=decision.id,
            actual_outcome=SimulationOutcome.VOID,
            simulated_profit_loss=0.0,
        )


def recover_pending_rounds(database: Database) -> int:
    """Close rounds left ``pending`` by an earlier run that stopped abruptly."""
    with database.transaction() as conn:
        pending = list_rounds(conn, status=VerificationStatus.PENDING)
        for record in pending:
            assert record.id is not None
            close_round_without_result(conn, record.id)
    return len(pending)


def summarize_history(database: Database) -> HistorySummary:
    with database.connection() as conn:
        values = load_crash_history(conn)
        incomplete = len(list_rounds(conn, status=VerificationStatus.INCOMPLETE))
    if not values:
        return HistorySummary(0, incomplete)
    return HistorySummary(
        verified=len(values),
        incomplete=incomplete,
        mean=statistics.fmean(values),
        median=statistics.median(values),
        minimum=min(values),
        maximum=max(values),
    )


def _parse_row(raw: dict[str, str | None], line: int) -> HistoryRow:
    try:
        number_text = (raw.get("round_number") or "").strip()
        number = int(number_text) if number_text else None
        if number is not None and number < 1:
            raise ValueError("round_number must be positive")
        start = datetime.fromisoformat((raw["start_time"] or "").strip())
        end = datetime.fromisoformat((raw["end_time"] or "").strip())
        to_db_timestamp(start)
        to_db_timestamp(end)
        crash = float((raw["crash_multiplier"] or "").strip())
        if not math.isfinite(crash) or crash < 1.0:
            raise ValueError("crash_multiplier must be a finite number >= 1.0")
        if end < start:
            raise ValueError("end_time is earlier than start_time")
    except (KeyError, TypeError, ValueError) as exc:
        raise HistoryError(f"Line {line}: {exc}") from exc
    return HistoryRow(number, start, end, crash)


def read_history_csv(path: Path | str) -> list[HistoryRow]:
    """Read and validate every row before anything is written."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(CSV_COLUMNS[1:]) - set(reader.fieldnames or ())
        if missing:
            raise HistoryError(f"Missing CSV columns: {', '.join(sorted(missing))}.")
        return [_parse_row(row, reader.line_num) for row in reader]


def import_history(database: Database, rows: Sequence[HistoryRow]) -> tuple[int, int]:
    """Insert new rounds in one transaction. Returns ``(imported, duplicates)``."""
    imported = duplicates = 0
    with database.transaction() as conn:
        seen = {
            (r.start_time, r.crash_multiplier)
            for r in list_rounds(conn, status=VerificationStatus.VERIFIED)
        }
        for row in rows:
            key = (row.start_time, row.crash_multiplier)
            existing = (
                get_round_by_number(conn, row.round_number)
                if row.round_number is not None
                else None
            )
            if existing is not None and existing.crash_multiplier != row.crash_multiplier:
                raise HistoryError(
                    f"Round number {row.round_number} conflicts with stored data."
                )
            if existing is not None or key in seen:
                duplicates += 1
                continue
            record = create_round(
                conn, start_time=row.start_time, round_number=row.round_number
            )
            assert record.id is not None
            verify_round(
                conn, record.id, crash_multiplier=row.crash_multiplier, end_time=row.end_time
            )
            seen.add(key)
            imported += 1
    return imported, duplicates


def export_history_csv(database: Database, path: Path | str) -> int:
    with database.connection() as conn:
        rounds = list_rounds(conn, status=VerificationStatus.VERIFIED)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for r in rounds:
            assert r.end_time is not None
            writer.writerow(
                [
                    r.round_number if r.round_number is not None else "",
                    to_db_timestamp(r.start_time),
                    to_db_timestamp(r.end_time),
                    r.crash_multiplier,
                ]
            )
    return len(rounds)
