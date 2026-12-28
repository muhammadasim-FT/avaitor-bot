from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from database.connection import SCHEMA_VERSION, Database, DatabaseError
from database.models import (
    Decision,
    DecisionType,
    Observation,
    RecordNotFoundError,
    Round,
    RoundStateError,
    SimulationOutcome,
    SimulationResult,
    VerificationStatus,
    create_round,
    from_db_timestamp,
    get_decision,
    get_decision_for_round,
    get_round,
    get_round_by_number,
    get_simulation_result,
    list_observations,
    list_rounds,
    record_decision,
    record_observation,
    record_simulation_result,
    to_db_timestamp,
    verify_round,
)

T0 = datetime(2026, 1, 2, 12, 0, 0, 123456, tzinfo=UTC)

EXPECTED_COLUMNS = {
    "rounds": [
        "id",
        "round_number",
        "start_time",
        "end_time",
        "crash_multiplier",
        "verification_status",
    ],
    "observations": ["id", "round_id", "multiplier", "captured_at", "ocr_confidence"],
    "decisions": [
        "id",
        "round_id",
        "decision",
        "estimated_probability",
        "selected_target",
        "simulated_stake",
        "timestamp",
    ],
    "simulation_results": [
        "id",
        "decision_id",
        "actual_outcome",
        "simulated_profit_loss",
        "result_timestamp",
    ],
}


def _new_round(
    db: Database, *, offset: int = 0, round_number: int | None = None
) -> Round:
    with db.transaction() as conn:
        return create_round(
            conn, start_time=T0 + timedelta(seconds=offset), round_number=round_number
        )


def _verified_round(
    db: Database,
    *,
    offset: int = 0,
    round_number: int | None = None,
    crash: float = 2.0,
) -> Round:
    round_record = _new_round(db, offset=offset, round_number=round_number)
    assert round_record.id is not None
    with db.transaction() as conn:
        return verify_round(
            conn,
            round_record.id,
            crash_multiplier=crash,
            end_time=T0 + timedelta(seconds=offset + 30),
        )


def _bet(db: Database, round_id: int) -> Decision:
    with db.transaction() as conn:
        return record_decision(
            conn,
            round_id=round_id,
            decision=DecisionType.BET,
            estimated_probability=0.7,
            selected_target=2.0,
            simulated_stake=10.0,
            timestamp=T0,
        )


def test_initialize_creates_expected_schema(database: Database) -> None:
    with database.connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert tables == set(EXPECTED_COLUMNS)
        for table, expected_columns in EXPECTED_COLUMNS.items():
            actual_columns = [
                row["name"] for row in conn.execute(f"PRAGMA table_info({table})")
            ]
            assert actual_columns == expected_columns
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert database.schema_version() == SCHEMA_VERSION == 1


def test_initialize_is_idempotent_and_preserves_data(database: Database) -> None:
    verified = _verified_round(database, round_number=77)

    database.initialize()
    database.initialize()

    assert database.schema_version() == SCHEMA_VERSION
    with database.connection() as conn:
        loaded = get_round(conn, verified.id)
        assert loaded == verified


def test_in_memory_database_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="file path"):
        Database(":memory:")


def test_initialize_rejects_database_from_newer_schema(tmp_path: Path) -> None:
    database = Database(tmp_path / "future.db")
    with database.connection() as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")

    with pytest.raises(DatabaseError, match="newer"):
        database.initialize()


def test_round_lifecycle_from_pending_to_verified(database: Database) -> None:
    created = _new_round(database, round_number=101)
    assert created.id is not None
    assert created.verification_status is VerificationStatus.PENDING
    assert created.round_number == 101
    assert created.start_time == T0
    assert created.end_time is None
    assert created.crash_multiplier is None

    with database.transaction() as conn:
        verified = verify_round(
            conn, created.id, crash_multiplier=2.31, end_time=T0 + timedelta(seconds=45)
        )

    assert verified.verification_status is VerificationStatus.VERIFIED
    assert verified.crash_multiplier == 2.31
    assert verified.end_time == T0 + timedelta(seconds=45)
    assert verified.start_time == T0

    with database.connection() as conn:
        assert get_round(conn, created.id) == verified
        assert get_round_by_number(conn, 101) == verified
        assert get_round(conn, 999999) is None
        assert get_round_by_number(conn, 999999) is None
        assert list_rounds(conn) == [verified]
        assert list_rounds(conn, status=VerificationStatus.VERIFIED) == [verified]
        assert list_rounds(conn, status=VerificationStatus.PENDING) == []
        stored = conn.execute(
            "SELECT start_time, end_time FROM rounds WHERE id = ?", (created.id,)
        ).fetchone()
        assert stored["start_time"] == "2026-01-02T12:00:00.123456+00:00"
        assert stored["end_time"] == "2026-01-02T12:00:45.123456+00:00"


def test_verify_round_is_idempotent_but_blocks_conflicting_results(
    database: Database,
) -> None:
    round_record = _new_round(database)
    assert round_record.id is not None
    end_time = T0 + timedelta(seconds=20)

    with database.transaction() as conn:
        first = verify_round(
            conn, round_record.id, crash_multiplier=1.85, end_time=end_time
        )
        repeated = verify_round(
            conn, round_record.id, crash_multiplier=1.85, end_time=end_time
        )
        assert repeated == first

        with pytest.raises(RoundStateError, match="already verified"):
            verify_round(
                conn, round_record.id, crash_multiplier=1.86, end_time=end_time
            )
        with pytest.raises(RoundStateError, match="already verified"):
            verify_round(
                conn,
                round_record.id,
                crash_multiplier=1.85,
                end_time=end_time + timedelta(seconds=1),
            )

        assert get_round(conn, round_record.id) == first


@pytest.mark.parametrize(
    "crash", [0.99, 0.0, -2.0, float("nan"), float("inf"), float("-inf")]
)
def test_verify_round_rejects_implausible_crash_multiplier(
    database: Database, crash: float
) -> None:
    round_record = _new_round(database)
    assert round_record.id is not None
    with pytest.raises(ValueError), database.transaction() as conn:
        verify_round(
            conn,
            round_record.id,
            crash_multiplier=crash,
            end_time=T0 + timedelta(seconds=5),
        )


def test_verify_round_validates_times_and_existence(database: Database) -> None:
    round_record = _new_round(database)
    assert round_record.id is not None

    with (
        pytest.raises(ValueError, match="timezone-aware"),
        database.transaction() as conn,
    ):
        verify_round(
            conn,
            round_record.id,
            crash_multiplier=2.0,
            end_time=datetime(2026, 1, 2, 12, 1, 0),
        )
    with (
        pytest.raises(ValueError, match="earlier than start_time"),
        database.transaction() as conn,
    ):
        verify_round(
            conn,
            round_record.id,
            crash_multiplier=2.0,
            end_time=T0 - timedelta(seconds=1),
        )
    with pytest.raises(RecordNotFoundError), database.transaction() as conn:
        verify_round(
            conn, 424242, crash_multiplier=2.0, end_time=T0 + timedelta(seconds=5)
        )


def test_round_number_is_unique_when_present_and_nullable(database: Database) -> None:
    first = _new_round(database, round_number=55)
    second = _new_round(database, offset=10, round_number=56)
    no_number_a = _new_round(database, offset=20)
    no_number_b = _new_round(database, offset=30)

    assert first.round_number == 55
    assert second.round_number == 56
    assert no_number_a.round_number is None
    assert no_number_b.round_number is None
    assert no_number_a.id != no_number_b.id

    with pytest.raises(sqlite3.IntegrityError):
        _new_round(database, offset=40, round_number=55)
    with pytest.raises(ValueError, match="positive integer"):
        _new_round(database, offset=40, round_number=0)


def test_database_constraints_block_unverified_crash_values(database: Database) -> None:
    start = to_db_timestamp(T0)
    end = to_db_timestamp(T0 + timedelta(seconds=10))

    with database.connection() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, crash_multiplier, verification_status) VALUES (?, 2.0, 'pending')",
                (start,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, verification_status) VALUES (?, 'verified')",
                (start,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, end_time, crash_multiplier, verification_status) "
                "VALUES (?, ?, 2.0, 'rejected')",
                (start, end),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, end_time, verification_status) VALUES (?, ?, 'pending')",
                (start, end),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, end_time, crash_multiplier, verification_status) "
                "VALUES (?, ?, 2.0, 'verified')",
                (end, start),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, end_time, crash_multiplier, verification_status) "
                "VALUES (?, ?, 0.5, 'verified')",
                (start, end),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO rounds (start_time, end_time, crash_multiplier, verification_status) "
                "VALUES (?, ?, 2.0, 'unknown')",
                (start, end),
            )
        assert list_rounds(conn) == []


def test_observations_are_validated_ordered_and_cascaded(database: Database) -> None:
    round_record = _new_round(database)
    assert round_record.id is not None

    with database.transaction() as conn:
        later = record_observation(
            conn,
            round_id=round_record.id,
            multiplier=1.5,
            captured_at=T0 + timedelta(seconds=2),
            ocr_confidence=0.91,
        )
        earlier = record_observation(
            conn,
            round_id=round_record.id,
            multiplier=1.1,
            captured_at=T0 + timedelta(seconds=1),
            ocr_confidence=0.88,
        )

    assert isinstance(later, Observation)
    assert earlier.id != later.id
    with database.connection() as conn:
        observations = list_observations(conn, round_record.id)
        assert [item.multiplier for item in observations] == [1.1, 1.5]
        assert [item.ocr_confidence for item in observations] == [0.88, 0.91]
        assert all(item.captured_at.tzinfo is not None for item in observations)

    invalid_payloads = [
        {"multiplier": 0.99, "ocr_confidence": 0.9},
        {"multiplier": float("inf"), "ocr_confidence": 0.9},
        {"multiplier": 1.2, "ocr_confidence": 1.01},
        {"multiplier": 1.2, "ocr_confidence": -0.01},
        {"multiplier": 1.2, "ocr_confidence": float("nan")},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValueError), database.transaction() as conn:
            record_observation(
                conn,
                round_id=round_record.id,
                captured_at=T0,
                **payload,
            )

    with (
        pytest.raises(ValueError, match="timezone-aware"),
        database.transaction() as conn,
    ):
        record_observation(
            conn,
            round_id=round_record.id,
            multiplier=1.2,
            captured_at=datetime(2026, 1, 2, 12, 0, 0),
            ocr_confidence=0.9,
        )

    with pytest.raises(sqlite3.IntegrityError), database.transaction() as conn:
        record_observation(
            conn,
            round_id=999999,
            multiplier=1.2,
            captured_at=T0,
            ocr_confidence=0.9,
        )

    with database.transaction() as conn:
        conn.execute("DELETE FROM rounds WHERE id = ?", (round_record.id,))
    with database.connection() as conn:
        assert list_observations(conn, round_record.id) == []
        assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0


def test_decisions_enforce_payload_rules_and_one_per_round(database: Database) -> None:
    first_round = _new_round(database)
    second_round = _new_round(database, offset=60)
    third_round = _new_round(database, offset=120)
    assert (
        first_round.id is not None
        and second_round.id is not None
        and third_round.id is not None
    )

    with database.transaction() as conn:
        bet = record_decision(
            conn,
            round_id=first_round.id,
            decision=DecisionType.BET,
            estimated_probability=0.68,
            selected_target=2.0,
            simulated_stake=10.0,
            timestamp=T0,
        )
        skip = record_decision(
            conn,
            round_id=second_round.id,
            decision="SKIP",
            estimated_probability=None,
            selected_target=None,
            simulated_stake=0.0,
            timestamp=T0,
        )
        skip_with_probability = record_decision(
            conn,
            round_id=third_round.id,
            decision=DecisionType.SKIP,
            estimated_probability=0.42,
            selected_target=None,
            simulated_stake=0.0,
            timestamp=T0,
        )

    assert bet.id is not None and skip.id is not None
    assert bet.decision is DecisionType.BET
    assert bet.selected_target == 2.0
    assert bet.estimated_probability == 0.68
    assert bet.simulated_stake == 10.0
    assert bet.timestamp == T0
    assert skip.decision is DecisionType.SKIP
    assert skip.estimated_probability is None
    assert skip.selected_target is None
    assert skip.simulated_stake == 0.0
    assert skip_with_probability.estimated_probability == 0.42

    with database.connection() as conn:
        assert get_decision(conn, bet.id) == bet
        assert get_decision(conn, 999999) is None
        assert get_decision_for_round(conn, first_round.id) == bet
        assert get_decision_for_round(conn, third_round.id) == skip_with_probability
        assert get_decision_for_round(conn, 999999) is None

    with pytest.raises(sqlite3.IntegrityError), database.transaction() as conn:
        record_decision(
            conn,
            round_id=first_round.id,
            decision=DecisionType.SKIP,
            estimated_probability=None,
            selected_target=None,
            simulated_stake=0.0,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "decision": DecisionType.BET,
            "estimated_probability": None,
            "selected_target": 2.0,
            "simulated_stake": 10.0,
        },
        {
            "decision": DecisionType.BET,
            "estimated_probability": 0.7,
            "selected_target": None,
            "simulated_stake": 10.0,
        },
        {
            "decision": DecisionType.BET,
            "estimated_probability": 0.7,
            "selected_target": 2.0,
            "simulated_stake": 0.0,
        },
        {
            "decision": DecisionType.BET,
            "estimated_probability": 1.2,
            "selected_target": 2.0,
            "simulated_stake": 10.0,
        },
        {
            "decision": DecisionType.BET,
            "estimated_probability": 0.7,
            "selected_target": 1.0,
            "simulated_stake": 10.0,
        },
        {
            "decision": DecisionType.BET,
            "estimated_probability": 0.7,
            "selected_target": 2.0,
            "simulated_stake": -1.0,
        },
        {
            "decision": DecisionType.SKIP,
            "estimated_probability": 0.2,
            "selected_target": 2.0,
            "simulated_stake": 0.0,
        },
        {
            "decision": DecisionType.SKIP,
            "estimated_probability": 0.2,
            "selected_target": None,
            "simulated_stake": 1.0,
        },
        {
            "decision": "HOLD",
            "estimated_probability": 0.2,
            "selected_target": None,
            "simulated_stake": 0.0,
        },
    ],
)
def test_invalid_decisions_are_rejected(
    database: Database, payload: dict[str, object]
) -> None:
    round_record = _new_round(database)
    assert round_record.id is not None
    with pytest.raises(ValueError), database.transaction() as conn:
        record_decision(conn, round_id=round_record.id, **payload)


def test_decision_constraints_exist_at_database_level(database: Database) -> None:
    round_record = _verified_round(database, round_number=500)
    assert round_record.id is not None
    ts = to_db_timestamp(T0)
    with database.connection() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decisions (round_id, decision, selected_target, simulated_stake, timestamp) "
                "VALUES (?, 'BET', 2.0, 10.0, ?)",
                (round_record.id, ts),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decisions (round_id, decision, simulated_stake, timestamp) "
                "VALUES (?, 'SKIP', 10.0, ?)",
                (round_record.id, ts),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decisions (round_id, decision, estimated_probability, selected_target, "
                "simulated_stake, timestamp) VALUES (999999, 'BET', 0.7, 2.0, 10.0, ?)",
                (ts,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decisions (round_id, decision, estimated_probability, selected_target, "
                "simulated_stake, timestamp) VALUES (?, 'BET', 1.5, 2.0, 10.0, ?)",
                (round_record.id, ts),
            )
        assert get_decision_for_round(conn, round_record.id) is None


def test_simulation_results_require_bet_and_consistent_outcome(
    database: Database,
) -> None:
    bet_round = _verified_round(database, round_number=201)
    loss_round = _verified_round(database, offset=60, round_number=202)
    void_round = _verified_round(database, offset=120, round_number=203)
    skip_round = _verified_round(database, offset=180, round_number=204)
    assert bet_round.id is not None and loss_round.id is not None
    assert void_round.id is not None and skip_round.id is not None

    bet = _bet(database, bet_round.id)
    loss_bet = _bet(database, loss_round.id)
    void_bet = _bet(database, void_round.id)
    assert bet.id is not None and loss_bet.id is not None and void_bet.id is not None
    with database.transaction() as conn:
        skip = record_decision(
            conn,
            round_id=skip_round.id,
            decision=DecisionType.SKIP,
            estimated_probability=None,
            selected_target=None,
            simulated_stake=0.0,
        )
    assert skip.id is not None

    with database.transaction() as conn:
        won = record_simulation_result(
            conn,
            decision_id=bet.id,
            actual_outcome=SimulationOutcome.CASHED_OUT,
            simulated_profit_loss=10.0,
            result_timestamp=T0 + timedelta(seconds=30),
        )
        lost = record_simulation_result(
            conn,
            decision_id=loss_bet.id,
            actual_outcome="LOST",
            simulated_profit_loss=-10.0,
            result_timestamp=T0 + timedelta(seconds=90),
        )
        void = record_simulation_result(
            conn,
            decision_id=void_bet.id,
            actual_outcome=SimulationOutcome.VOID,
            simulated_profit_loss=0.0,
            result_timestamp=T0 + timedelta(seconds=150),
        )

    assert isinstance(won, SimulationResult)
    assert won.actual_outcome is SimulationOutcome.CASHED_OUT
    assert won.simulated_profit_loss == 10.0
    assert won.result_timestamp == T0 + timedelta(seconds=30)
    assert lost.actual_outcome is SimulationOutcome.LOST
    assert lost.simulated_profit_loss == -10.0
    assert void.actual_outcome is SimulationOutcome.VOID
    assert void.simulated_profit_loss == 0.0

    with database.connection() as conn:
        assert get_simulation_result(conn, bet.id) == won
        assert get_simulation_result(conn, 999999) is None

    with pytest.raises(sqlite3.IntegrityError), database.transaction() as conn:
        record_simulation_result(
            conn,
            decision_id=bet.id,
            actual_outcome=SimulationOutcome.LOST,
            simulated_profit_loss=-10.0,
        )

    with (
        pytest.raises(RoundStateError, match="BET decisions"),
        database.transaction() as conn,
    ):
        record_simulation_result(
            conn,
            decision_id=skip.id,
            actual_outcome=SimulationOutcome.VOID,
            simulated_profit_loss=0.0,
        )

    with pytest.raises(RecordNotFoundError), database.transaction() as conn:
        record_simulation_result(
            conn,
            decision_id=999999,
            actual_outcome=SimulationOutcome.VOID,
            simulated_profit_loss=0.0,
        )


@pytest.mark.parametrize(
    ("outcome", "profit_loss"),
    [
        (SimulationOutcome.CASHED_OUT, 0.0),
        (SimulationOutcome.CASHED_OUT, -5.0),
        (SimulationOutcome.LOST, 0.0),
        (SimulationOutcome.LOST, 5.0),
        (SimulationOutcome.VOID, 1.0),
        (SimulationOutcome.VOID, -1.0),
        ("WON", 5.0),
    ],
)
def test_invalid_simulation_results_are_rejected(
    database: Database, outcome: SimulationOutcome | str, profit_loss: float
) -> None:
    round_record = _verified_round(database)
    assert round_record.id is not None
    bet = _bet(database, round_record.id)
    assert bet.id is not None
    with pytest.raises(ValueError), database.transaction() as conn:
        record_simulation_result(
            conn,
            decision_id=bet.id,
            actual_outcome=outcome,
            simulated_profit_loss=profit_loss,
        )


def test_simulation_result_database_constraints(database: Database) -> None:
    bet_round = _verified_round(database)
    assert bet_round.id is not None
    bet = _bet(database, bet_round.id)
    assert bet.id is not None
    ts = to_db_timestamp(T0)

    with database.connection() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO simulation_results (decision_id, actual_outcome, simulated_profit_loss, "
                "result_timestamp) VALUES (?, 'CASHED_OUT', -1.0, ?)",
                (bet.id, ts),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO simulation_results (decision_id, actual_outcome, simulated_profit_loss, "
                "result_timestamp) VALUES (?, 'WON', 1.0, ?)",
                (bet.id, ts),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO simulation_results (decision_id, actual_outcome, simulated_profit_loss, "
                "result_timestamp) VALUES (999999, 'CASHED_OUT', 1.0, ?)",
                (ts,),
            )
        assert get_simulation_result(conn, bet.id) is None

    with database.transaction() as conn:
        record_simulation_result(
            conn,
            decision_id=bet.id,
            actual_outcome=SimulationOutcome.CASHED_OUT,
            simulated_profit_loss=5.0,
        )
    with database.connection() as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO simulation_results (decision_id, actual_outcome, simulated_profit_loss, "
            "result_timestamp) VALUES (?, 'LOST', -10.0, ?)",
            (bet.id, ts),
        )


def test_deleting_decision_or_round_cascades_results(database: Database) -> None:
    first = _verified_round(database, round_number=301)
    second = _verified_round(database, offset=60, round_number=302)
    assert first.id is not None and second.id is not None
    first_bet = _bet(database, first.id)
    second_bet = _bet(database, second.id)
    assert first_bet.id is not None and second_bet.id is not None
    with database.transaction() as conn:
        record_simulation_result(
            conn,
            decision_id=first_bet.id,
            actual_outcome=SimulationOutcome.CASHED_OUT,
            simulated_profit_loss=10.0,
        )
        record_simulation_result(
            conn,
            decision_id=second_bet.id,
            actual_outcome=SimulationOutcome.LOST,
            simulated_profit_loss=-10.0,
        )

    with database.transaction() as conn:
        conn.execute("DELETE FROM decisions WHERE id = ?", (first_bet.id,))
    with database.connection() as conn:
        assert get_decision(conn, first_bet.id) is None
        assert get_simulation_result(conn, first_bet.id) is None
        assert get_simulation_result(conn, second_bet.id) is not None

    with database.transaction() as conn:
        conn.execute("DELETE FROM rounds WHERE id = ?", (second.id,))
    with database.connection() as conn:
        assert get_decision(conn, second_bet.id) is None
        assert get_simulation_result(conn, second_bet.id) is None
        assert (
            conn.execute("SELECT COUNT(*) FROM simulation_results").fetchone()[0] == 0
        )


def test_transaction_rolls_back_all_writes_on_error(database: Database) -> None:
    with pytest.raises(RuntimeError, match="abort"), database.transaction() as conn:
        created = create_round(conn, start_time=T0, round_number=1)
        assert created.id is not None
        record_observation(
            conn,
            round_id=created.id,
            multiplier=1.25,
            captured_at=T0,
            ocr_confidence=0.9,
        )
        raise RuntimeError("abort")

    with database.connection() as conn:
        assert list_rounds(conn) == []
        assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM sqlite_sequence WHERE name = 'rounds'"
            ).fetchone()[0]
            == 0
        )


def test_timestamps_are_normalised_to_utc(database: Database) -> None:
    offset_time = datetime(
        2026, 1, 2, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )
    assert to_db_timestamp(offset_time) == "2026-01-02T12:00:00.000000+00:00"

    created = _new_round(database, offset=0)
    with database.connection() as conn:
        stored = conn.execute(
            "SELECT start_time FROM rounds WHERE id = ?", (created.id,)
        ).fetchone()[0]
        assert stored == "2026-01-02T12:00:00.123456+00:00"
        assert from_db_timestamp(stored) == T0

    with pytest.raises(ValueError, match="timezone-aware"):
        to_db_timestamp(datetime(2026, 1, 2, 12, 0, 0))
    with pytest.raises(ValueError, match="timezone"):
        from_db_timestamp("2026-01-02T12:00:00")
    with pytest.raises(TypeError):
        to_db_timestamp("2026-01-02T12:00:00+00:00")  # type: ignore[arg-type]
