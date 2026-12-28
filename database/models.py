"""Domain records and small repository helpers for the SQLite schema.

All timestamps are stored as timezone-aware UTC ISO-8601 text and returned as
``datetime`` objects in UTC. Repository functions accept an open
``sqlite3.Connection`` so callers decide whether a write is part of a larger
transaction.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from database.connection import SCHEMA_VERSION

__all__ = [
    "SCHEMA_VERSION",
    "Decision",
    "DecisionType",
    "Observation",
    "RecordNotFoundError",
    "Round",
    "RoundStateError",
    "SimulationOutcome",
    "SimulationResult",
    "VerificationStatus",
    "create_round",
    "from_db_timestamp",
    "get_decision",
    "get_decision_for_round",
    "get_round",
    "get_round_by_number",
    "get_simulation_result",
    "list_observations",
    "list_rounds",
    "mark_round_incomplete",
    "record_decision",
    "record_observation",
    "record_simulation_result",
    "to_db_timestamp",
    "utc_now",
    "verify_round",
]


class VerificationStatus(StrEnum):
    """Lifecycle of a detected round's crash result."""

    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"
    INCOMPLETE = "incomplete"


class DecisionType(StrEnum):
    """Recommendation recorded for a round."""

    BET = "BET"
    SKIP = "SKIP"


class SimulationOutcome(StrEnum):
    """Settled result of a simulated bet."""

    CASHED_OUT = "CASHED_OUT"
    LOST = "LOST"
    VOID = "VOID"


class RecordNotFoundError(LookupError):
    """Raised when a requested database record does not exist."""


class RoundStateError(ValueError):
    """Raised when an operation is not allowed for a record's current state."""


@dataclass(frozen=True, slots=True)
class Round:
    start_time: datetime
    verification_status: VerificationStatus = VerificationStatus.PENDING
    round_number: int | None = None
    end_time: datetime | None = None
    crash_multiplier: float | None = None
    id: int | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    round_id: int
    multiplier: float
    captured_at: datetime
    ocr_confidence: float
    id: int | None = None


@dataclass(frozen=True, slots=True)
class Decision:
    round_id: int
    decision: DecisionType
    estimated_probability: float | None
    selected_target: float | None
    simulated_stake: float
    timestamp: datetime
    id: int | None = None


@dataclass(frozen=True, slots=True)
class SimulationResult:
    decision_id: int
    actual_outcome: SimulationOutcome
    simulated_profit_loss: float
    result_timestamp: datetime
    id: int | None = None


def utc_now() -> datetime:
    """Return the current timezone-aware UTC time."""
    return datetime.now(UTC)


def to_db_timestamp(value: datetime) -> str:
    """Normalise a timezone-aware datetime to UTC ISO-8601 text."""
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime instance.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware.")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def from_db_timestamp(value: str) -> datetime:
    """Parse stored ISO-8601 text into a timezone-aware UTC datetime."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Stored timestamp is missing timezone information: {value!r}")
    return parsed.astimezone(UTC)


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _require_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


_ROUND_COLUMNS = (
    "id, round_number, start_time, end_time, crash_multiplier, verification_status"
)
_OBSERVATION_COLUMNS = "id, round_id, multiplier, captured_at, ocr_confidence"
_DECISION_COLUMNS = "id, round_id, decision, estimated_probability, selected_target, simulated_stake, timestamp"
_RESULT_COLUMNS = (
    "id, decision_id, actual_outcome, simulated_profit_loss, result_timestamp"
)


def _round_from_row(row: sqlite3.Row) -> Round:
    return Round(
        id=row["id"],
        round_number=row["round_number"],
        start_time=from_db_timestamp(row["start_time"]),
        end_time=from_db_timestamp(row["end_time"])
        if row["end_time"] is not None
        else None,
        crash_multiplier=row["crash_multiplier"],
        verification_status=VerificationStatus(row["verification_status"]),
    )


def _observation_from_row(row: sqlite3.Row) -> Observation:
    return Observation(
        id=row["id"],
        round_id=row["round_id"],
        multiplier=row["multiplier"],
        captured_at=from_db_timestamp(row["captured_at"]),
        ocr_confidence=row["ocr_confidence"],
    )


def _decision_from_row(row: sqlite3.Row) -> Decision:
    return Decision(
        id=row["id"],
        round_id=row["round_id"],
        decision=DecisionType(row["decision"]),
        estimated_probability=row["estimated_probability"],
        selected_target=row["selected_target"],
        simulated_stake=row["simulated_stake"],
        timestamp=from_db_timestamp(row["timestamp"]),
    )


def _result_from_row(row: sqlite3.Row) -> SimulationResult:
    return SimulationResult(
        id=row["id"],
        decision_id=row["decision_id"],
        actual_outcome=SimulationOutcome(row["actual_outcome"]),
        simulated_profit_loss=row["simulated_profit_loss"],
        result_timestamp=from_db_timestamp(row["result_timestamp"]),
    )


# ---------------------------------------------------------------------------
# Rounds
# ---------------------------------------------------------------------------


def create_round(
    conn: sqlite3.Connection,
    *,
    start_time: datetime,
    round_number: int | None = None,
) -> Round:
    """Insert a new round in ``pending`` state.

    Raises:
        sqlite3.IntegrityError: If a non-null ``round_number`` already exists.
    """
    if round_number is not None:
        _require_positive_int(round_number, "round_number")
    start_ts = to_db_timestamp(start_time)
    cursor = conn.execute(
        "INSERT INTO rounds (round_number, start_time, verification_status) VALUES (?, ?, ?)",
        (round_number, start_ts, VerificationStatus.PENDING.value),
    )
    return _get_round_or_raise(conn, int(cursor.lastrowid))


def _get_round_or_raise(conn: sqlite3.Connection, round_id: int) -> Round:
    round_record = get_round(conn, round_id)
    if round_record is None:
        raise RecordNotFoundError(f"Round {round_id} does not exist.")
    return round_record


def get_round(conn: sqlite3.Connection, round_id: int) -> Round | None:
    """Return a round by primary key, or ``None``."""
    row = conn.execute(
        f"SELECT {_ROUND_COLUMNS} FROM rounds WHERE id = ?", (round_id,)
    ).fetchone()
    return _round_from_row(row) if row is not None else None


def get_round_by_number(conn: sqlite3.Connection, round_number: int) -> Round | None:
    """Return a round by its game round number, or ``None``."""
    row = conn.execute(
        f"SELECT {_ROUND_COLUMNS} FROM rounds WHERE round_number = ?", (round_number,)
    ).fetchone()
    return _round_from_row(row) if row is not None else None


def list_rounds(
    conn: sqlite3.Connection,
    *,
    status: VerificationStatus | None = None,
) -> list[Round]:
    """Return rounds in chronological start order, optionally filtered by status."""
    if status is None:
        rows = conn.execute(
            f"SELECT {_ROUND_COLUMNS} FROM rounds ORDER BY start_time ASC, id ASC"
        ).fetchall()
    else:
        status_value = VerificationStatus(status).value
        rows = conn.execute(
            f"SELECT {_ROUND_COLUMNS} FROM rounds WHERE verification_status = ? "
            "ORDER BY start_time ASC, id ASC",
            (status_value,),
        ).fetchall()
    return [_round_from_row(row) for row in rows]


def verify_round(
    conn: sqlite3.Connection,
    round_id: int,
    *,
    crash_multiplier: float,
    end_time: datetime,
) -> Round:
    """Mark a pending/incomplete round as verified with its final crash result.

    Repeating the exact same verification is idempotent. Attempting to change
    an already verified result, or to verify a rejected round, raises
    :class:`RoundStateError`.
    """
    _require_positive_int(round_id, "round_id")
    crash = _require_finite(crash_multiplier, "crash_multiplier")
    if crash < 1.0:
        raise ValueError("crash_multiplier must be >= 1.0.")
    end_ts = to_db_timestamp(end_time)
    existing = _get_round_or_raise(conn, round_id)

    if existing.verification_status is VerificationStatus.VERIFIED:
        if (
            existing.crash_multiplier == crash
            and existing.end_time == from_db_timestamp(end_ts)
        ):
            return existing
        raise RoundStateError(
            f"Round {round_id} is already verified with a different result."
        )
    if existing.verification_status is VerificationStatus.REJECTED:
        raise RoundStateError(f"Rejected round {round_id} cannot be verified.")
    if end_ts < to_db_timestamp(existing.start_time):
        raise ValueError("end_time must not be earlier than start_time.")

    cursor = conn.execute(
        "UPDATE rounds SET end_time = ?, crash_multiplier = ?, verification_status = ? "
        "WHERE id = ? AND verification_status IN ('pending', 'incomplete')",
        (end_ts, crash, VerificationStatus.VERIFIED.value, round_id),
    )
    if cursor.rowcount != 1:
        raise RoundStateError(
            f"Round {round_id} could not be verified from its current state."
        )
    return _get_round_or_raise(conn, round_id)


def mark_round_incomplete(conn: sqlite3.Connection, round_id: int) -> Round:
    """Close a pending round whose crash result was never confirmed."""
    _require_positive_int(round_id, "round_id")
    existing = _get_round_or_raise(conn, round_id)
    if existing.verification_status is VerificationStatus.INCOMPLETE:
        return existing
    if existing.verification_status is not VerificationStatus.PENDING:
        raise RoundStateError(f"Round {round_id} is not pending.")
    conn.execute(
        "UPDATE rounds SET verification_status = ? WHERE id = ?",
        (VerificationStatus.INCOMPLETE.value, round_id),
    )
    return _get_round_or_raise(conn, round_id)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def record_observation(
    conn: sqlite3.Connection,
    *,
    round_id: int,
    multiplier: float,
    captured_at: datetime,
    ocr_confidence: float,
) -> Observation:
    """Store one OCR reading of the live multiplier.

    Raises:
        sqlite3.IntegrityError: If ``round_id`` does not reference an existing round.
    """
    _require_positive_int(round_id, "round_id")
    value = _require_finite(multiplier, "multiplier")
    if value < 1.0:
        raise ValueError("multiplier must be >= 1.0.")
    confidence = _require_finite(ocr_confidence, "ocr_confidence")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("ocr_confidence must be between 0.0 and 1.0.")
    captured_ts = to_db_timestamp(captured_at)
    cursor = conn.execute(
        "INSERT INTO observations (round_id, multiplier, captured_at, ocr_confidence) "
        "VALUES (?, ?, ?, ?)",
        (round_id, value, captured_ts, confidence),
    )
    row = conn.execute(
        f"SELECT {_OBSERVATION_COLUMNS} FROM observations WHERE id = ?",
        (cursor.lastrowid,),
    ).fetchone()
    assert row is not None
    return _observation_from_row(row)


def list_observations(conn: sqlite3.Connection, round_id: int) -> list[Observation]:
    """Return a round's observations in capture order."""
    rows = conn.execute(
        f"SELECT {_OBSERVATION_COLUMNS} FROM observations WHERE round_id = ? "
        "ORDER BY captured_at ASC, id ASC",
        (round_id,),
    ).fetchall()
    return [_observation_from_row(row) for row in rows]


# ---------------------------------------------------------------------------
# Decisions and simulated results
# ---------------------------------------------------------------------------


def record_decision(
    conn: sqlite3.Connection,
    *,
    round_id: int,
    decision: DecisionType | str,
    estimated_probability: float | None,
    selected_target: float | None,
    simulated_stake: float,
    timestamp: datetime | None = None,
) -> Decision:
    """Persist one BET/SKIP decision for a round.

    A round can have at most one decision (enforced by ``UNIQUE(round_id)``).
    BET requires a probability, a target and a positive stake. SKIP requires
    no target and a zero stake; its estimated probability may be present or
    ``None`` when there was not enough data to estimate one.

    Raises:
        sqlite3.IntegrityError: If the round already has a decision or does not exist.
    """
    _require_positive_int(round_id, "round_id")
    try:
        decision_value = DecisionType(decision)
    except ValueError as exc:
        raise ValueError("decision must be 'BET' or 'SKIP'.") from exc

    probability: float | None = None
    if estimated_probability is not None:
        probability = _require_finite(estimated_probability, "estimated_probability")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("estimated_probability must be between 0.0 and 1.0.")

    target: float | None = None
    if selected_target is not None:
        target = _require_finite(selected_target, "selected_target")
        if target <= 1.0:
            raise ValueError("selected_target must be > 1.0.")

    stake = _require_finite(simulated_stake, "simulated_stake")
    if stake < 0.0:
        raise ValueError("simulated_stake must be >= 0.0.")

    if decision_value is DecisionType.BET:
        if probability is None or target is None or stake <= 0.0:
            raise ValueError(
                "BET requires estimated_probability, selected_target and simulated_stake > 0."
            )
    else:
        if target is not None or stake != 0.0:
            raise ValueError(
                "SKIP requires selected_target=None and simulated_stake=0.0."
            )

    decision_ts = to_db_timestamp(timestamp if timestamp is not None else utc_now())
    cursor = conn.execute(
        "INSERT INTO decisions (round_id, decision, estimated_probability, selected_target, "
        "simulated_stake, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (round_id, decision_value.value, probability, target, stake, decision_ts),
    )
    row = conn.execute(
        f"SELECT {_DECISION_COLUMNS} FROM decisions WHERE id = ?", (cursor.lastrowid,)
    ).fetchone()
    assert row is not None
    return _decision_from_row(row)


def get_decision(conn: sqlite3.Connection, decision_id: int) -> Decision | None:
    """Return a decision by primary key, or ``None``."""
    row = conn.execute(
        f"SELECT {_DECISION_COLUMNS} FROM decisions WHERE id = ?", (decision_id,)
    ).fetchone()
    return _decision_from_row(row) if row is not None else None


def get_decision_for_round(conn: sqlite3.Connection, round_id: int) -> Decision | None:
    """Return the single decision recorded for a round, or ``None``."""
    row = conn.execute(
        f"SELECT {_DECISION_COLUMNS} FROM decisions WHERE round_id = ?", (round_id,)
    ).fetchone()
    return _decision_from_row(row) if row is not None else None


def record_simulation_result(
    conn: sqlite3.Connection,
    *,
    decision_id: int,
    actual_outcome: SimulationOutcome | str,
    simulated_profit_loss: float,
    result_timestamp: datetime | None = None,
) -> SimulationResult:
    """Persist the settled outcome of a simulated BET decision.

    Only BET decisions can receive a result. ``CASHED_OUT`` requires a
    positive profit/loss, ``LOST`` a negative one and ``VOID`` exactly zero.

    Raises:
        RecordNotFoundError: If the decision does not exist.
        RoundStateError: If the decision is a SKIP.
        sqlite3.IntegrityError: If the decision already has a result.
    """
    _require_positive_int(decision_id, "decision_id")
    try:
        outcome = SimulationOutcome(actual_outcome)
    except ValueError as exc:
        raise ValueError(
            "actual_outcome must be 'CASHED_OUT', 'LOST' or 'VOID'."
        ) from exc

    profit_loss = _require_finite(simulated_profit_loss, "simulated_profit_loss")
    if outcome is SimulationOutcome.CASHED_OUT and profit_loss <= 0.0:
        raise ValueError("CASHED_OUT requires a positive simulated_profit_loss.")
    if outcome is SimulationOutcome.LOST and profit_loss >= 0.0:
        raise ValueError("LOST requires a negative simulated_profit_loss.")
    if outcome is SimulationOutcome.VOID and profit_loss != 0.0:
        raise ValueError("VOID requires simulated_profit_loss == 0.0.")

    decision = get_decision(conn, decision_id)
    if decision is None:
        raise RecordNotFoundError(f"Decision {decision_id} does not exist.")
    if decision.decision is not DecisionType.BET:
        raise RoundStateError(
            "Simulation results can only be recorded for BET decisions."
        )

    result_ts = to_db_timestamp(
        result_timestamp if result_timestamp is not None else utc_now()
    )
    cursor = conn.execute(
        "INSERT INTO simulation_results (decision_id, actual_outcome, simulated_profit_loss, "
        "result_timestamp) VALUES (?, ?, ?, ?)",
        (decision_id, outcome.value, profit_loss, result_ts),
    )
    row = conn.execute(
        f"SELECT {_RESULT_COLUMNS} FROM simulation_results WHERE id = ?",
        (cursor.lastrowid,),
    ).fetchone()
    assert row is not None
    return _result_from_row(row)


def get_simulation_result(
    conn: sqlite3.Connection, decision_id: int
) -> SimulationResult | None:
    """Return the settled result for a decision, or ``None``."""
    row = conn.execute(
        f"SELECT {_RESULT_COLUMNS} FROM simulation_results WHERE decision_id = ?",
        (decision_id,),
    ).fetchone()
    return _result_from_row(row) if row is not None else None
