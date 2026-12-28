"""SQLite connection management and schema definition.

The database layer is intentionally thin: standard-library ``sqlite3`` only.
Each unit of work opens its own connection so the capture loop can later hand
database writes to a worker without sharing a connection across threads.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    round_number INTEGER UNIQUE,
    start_time TEXT NOT NULL,
    end_time TEXT,
    crash_multiplier REAL,
    verification_status TEXT NOT NULL DEFAULT 'pending',
    CONSTRAINT ck_rounds_status
        CHECK (verification_status IN ('pending', 'rejected', 'incomplete', 'verified')),
    CONSTRAINT ck_rounds_crash_min
        CHECK (crash_multiplier IS NULL OR crash_multiplier >= 1.0),
    CONSTRAINT ck_rounds_verified_complete
        CHECK (
            verification_status <> 'verified'
            OR (crash_multiplier IS NOT NULL AND end_time IS NOT NULL)
        ),
    CONSTRAINT ck_rounds_unverified_no_crash
        CHECK (verification_status = 'verified' OR crash_multiplier IS NULL),
    CONSTRAINT ck_rounds_pending_no_end
        CHECK (verification_status <> 'pending' OR end_time IS NULL),
    CONSTRAINT ck_rounds_time_order
        CHECK (end_time IS NULL OR end_time >= start_time)
);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id INTEGER NOT NULL,
    multiplier REAL NOT NULL,
    captured_at TEXT NOT NULL,
    ocr_confidence REAL NOT NULL,
    CONSTRAINT fk_observations_round
        FOREIGN KEY (round_id) REFERENCES rounds (id) ON DELETE CASCADE,
    CONSTRAINT ck_observations_multiplier
        CHECK (multiplier >= 1.0),
    CONSTRAINT ck_observations_confidence
        CHECK (ocr_confidence >= 0.0 AND ocr_confidence <= 1.0)
);

CREATE INDEX IF NOT EXISTS idx_observations_round_captured
    ON observations (round_id, captured_at);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id INTEGER NOT NULL UNIQUE,
    decision TEXT NOT NULL,
    estimated_probability REAL,
    selected_target REAL,
    simulated_stake REAL NOT NULL DEFAULT 0.0,
    timestamp TEXT NOT NULL,
    CONSTRAINT fk_decisions_round
        FOREIGN KEY (round_id) REFERENCES rounds (id) ON DELETE CASCADE,
    CONSTRAINT ck_decisions_decision
        CHECK (decision IN ('BET', 'SKIP')),
    CONSTRAINT ck_decisions_probability
        CHECK (
            estimated_probability IS NULL
            OR (estimated_probability >= 0.0 AND estimated_probability <= 1.0)
        ),
    CONSTRAINT ck_decisions_target
        CHECK (selected_target IS NULL OR selected_target > 1.0),
    CONSTRAINT ck_decisions_stake
        CHECK (simulated_stake >= 0.0),
    CONSTRAINT ck_decisions_payload
        CHECK (
            (
                decision = 'BET'
                AND estimated_probability IS NOT NULL
                AND selected_target IS NOT NULL
                AND simulated_stake > 0.0
            )
            OR
            (
                decision = 'SKIP'
                AND selected_target IS NULL
                AND simulated_stake = 0.0
            )
        )
);

CREATE INDEX IF NOT EXISTS idx_decisions_timestamp
    ON decisions (timestamp);

CREATE TABLE IF NOT EXISTS simulation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL UNIQUE,
    actual_outcome TEXT NOT NULL,
    simulated_profit_loss REAL NOT NULL,
    result_timestamp TEXT NOT NULL,
    CONSTRAINT fk_simulation_results_decision
        FOREIGN KEY (decision_id) REFERENCES decisions (id) ON DELETE CASCADE,
    CONSTRAINT ck_simulation_results_outcome
        CHECK (actual_outcome IN ('CASHED_OUT', 'LOST', 'VOID')),
    CONSTRAINT ck_simulation_results_profit_loss
        CHECK (
            (actual_outcome = 'CASHED_OUT' AND simulated_profit_loss > 0.0)
            OR (actual_outcome = 'LOST' AND simulated_profit_loss < 0.0)
            OR (actual_outcome = 'VOID' AND simulated_profit_loss = 0.0)
        )
);

CREATE INDEX IF NOT EXISTS idx_simulation_results_timestamp
    ON simulation_results (result_timestamp);
"""


class DatabaseError(RuntimeError):
    """Raised for database lifecycle or schema-version problems."""


class Database:
    """Owns the SQLite file location and short-lived connections to it."""

    def __init__(self, path: Path | str, *, busy_timeout_ms: int = 5000) -> None:
        if (
            isinstance(busy_timeout_ms, bool)
            or not isinstance(busy_timeout_ms, int)
            or busy_timeout_ms < 0
        ):
            raise ValueError("busy_timeout_ms must be a non-negative integer.")
        if str(path).strip() == ":memory:":
            raise ValueError(
                "Database requires a file path; ':memory:' is not supported because "
                "each operation uses a short-lived connection."
            )
        self.path = Path(path)
        self.busy_timeout_ms = busy_timeout_ms

    def connect(self) -> sqlite3.Connection:
        """Open a connection with foreign keys and a busy timeout enabled.

        The connection runs in autocommit mode. Use :meth:`transaction` for
        multi-statement writes so changes commit or roll back as one unit.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(self.path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms:d}")
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield an autocommit connection and close it afterwards."""
        connection = self.connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside ``BEGIN IMMEDIATE`` ... commit/rollback."""
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            if connection.in_transaction:
                connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create or upgrade the schema. Safe to call repeatedly."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self.connect()
        try:
            current_version = int(
                connection.execute("PRAGMA user_version").fetchone()[0]
            )
            if current_version > SCHEMA_VERSION:
                raise DatabaseError(
                    f"Database schema version {current_version} is newer than this "
                    f"application supports (max {SCHEMA_VERSION}): {self.path}"
                )
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA_SQL)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION:d}")
        finally:
            connection.close()

    def schema_version(self) -> int:
        """Return the schema version recorded in the database file."""
        with self.connection() as connection:
            return int(connection.execute("PRAGMA user_version").fetchone()[0])
