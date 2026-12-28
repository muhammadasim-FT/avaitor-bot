from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from automation.game_controller import GameController
from capture.screen_reader import ScreenCaptureError
from config import AppConfig, StrategyConfig, load_config
from database.connection import Database
from database.models import (
    DecisionType,
    SimulationOutcome,
    VerificationStatus,
    create_round,
    get_decision_for_round,
    get_simulation_result,
    list_observations,
    list_rounds,
    record_decision,
)
from engine.history import (
    HistoryError,
    export_history_csv,
    import_history,
    read_history_csv,
    recover_pending_rounds,
    summarize_history,
)
from tests.replay import GAP, START, flight, samples

HEADER = "round_number,start_time,end_time,crash_multiplier\n"
ROW = "{n},2026-01-01T00:0{n}:00+00:00,2026-01-01T00:0{n}:05+00:00,{crash}\n"


def _config(database: Database) -> AppConfig:
    config = load_config(environ={"AVIATOR_DB_PATH": str(database.path)})
    return replace(config, strategy=StrategyConfig(min_history_rounds=2))


def _rounds(database: Database, status: VerificationStatus | None = None) -> list:
    with database.connection() as conn:
        return list_rounds(conn, status=status)


def test_controller_records_rounds_decisions_and_results(database: Database) -> None:
    lines: list[str] = []
    controller = GameController(_config(database), database, output=lines.append)
    for sample in samples([*GAP, *flight(4.0), *flight(5.0), *flight(6.0), *flight(1.1)]):
        controller.handle(sample)

    rounds = _rounds(database, VerificationStatus.VERIFIED)
    assert [r.crash_multiplier for r in rounds] == [4.0, 5.0, 6.0, 1.1]
    with database.connection() as conn:
        decisions = [get_decision_for_round(conn, r.id) for r in rounds]
        results = [get_simulation_result(conn, d.id) for d in decisions[2:]]
        assert list_observations(conn, rounds[0].id)
    assert [d.decision for d in decisions] == [DecisionType.SKIP] * 2 + [DecisionType.BET] * 2
    assert [r.actual_outcome for r in results] == [
        SimulationOutcome.CASHED_OUT,
        SimulationOutcome.LOST,
    ]
    assert controller.session.state.net == pytest.approx(10.0)
    assert controller.verified_rounds == 4


def test_stopping_mid_round_voids_the_bet(database: Database) -> None:
    controller = GameController(_config(database), database, output=lambda _: None)
    for sample in samples([*GAP, *flight(4.0), *flight(5.0), 1.0, 1.2]):
        controller.handle(sample)
    controller.stop()

    last = _rounds(database)[-1]
    assert last.verification_status is VerificationStatus.INCOMPLETE
    with database.connection() as conn:
        decision = get_decision_for_round(conn, last.id)
        assert get_simulation_result(conn, decision.id).actual_outcome is SimulationOutcome.VOID
    assert controller.session.state.bets == 0


def test_run_stops_at_max_rounds(database: Database) -> None:
    feed = iter(samples([*GAP, *flight(2.0), *flight(3.0)]))
    controller = GameController(_config(database), database, output=lambda _: None)
    controller.run(lambda: next(feed), max_rounds=1, sleep=lambda _: None)
    assert controller.verified_rounds == 1


def test_run_gives_up_after_repeated_capture_failures(database: Database) -> None:
    def broken():
        raise ScreenCaptureError("gone")

    controller = GameController(_config(database), database, output=lambda _: None)
    with pytest.raises(ScreenCaptureError):
        controller.run(broken, sleep=lambda _: None)


def test_recovery_closes_pending_rounds(database: Database) -> None:
    with database.transaction() as conn:
        record = create_round(conn, start_time=START)
        record_decision(
            conn,
            round_id=record.id,
            decision=DecisionType.BET,
            estimated_probability=0.7,
            selected_target=2.0,
            simulated_stake=10.0,
        )
    assert recover_pending_rounds(database) == 1
    assert recover_pending_rounds(database) == 0
    assert summarize_history(database).incomplete == 1


def test_csv_import_export_round_trip(database: Database, tmp_path: Path) -> None:
    source = tmp_path / "in.csv"
    source.write_text(
        HEADER + ROW.format(n=1, crash=2.5) + ROW.format(n=2, crash=1.0), encoding="utf-8"
    )
    rows = read_history_csv(source)
    assert import_history(database, rows) == (2, 0)
    assert import_history(database, rows) == (0, 2)
    exported = tmp_path / "out" / "history.csv"
    assert export_history_csv(database, exported) == 2
    assert [r.crash_multiplier for r in read_history_csv(exported)] == [2.5, 1.0]
    summary = summarize_history(database)
    assert (summary.verified, summary.median) == (2, 1.75)


def test_conflicting_import_writes_nothing(database: Database, tmp_path: Path) -> None:
    source = tmp_path / "in.csv"
    source.write_text(HEADER + ROW.format(n=1, crash=2.5), encoding="utf-8")
    import_history(database, read_history_csv(source))
    source.write_text(
        HEADER + ROW.format(n=2, crash=3.0) + ROW.format(n=1, crash=9.0), encoding="utf-8"
    )
    with pytest.raises(HistoryError):
        import_history(database, read_history_csv(source))
    assert len(_rounds(database)) == 1


@pytest.mark.parametrize(
    "content",
    [
        "a,b\n1,2\n",
        HEADER + ROW.format(n=1, crash=0.5),
        HEADER + ROW.format(n=1, crash="nan"),
        HEADER + "1,2026-01-01T00:00:00,2026-01-01T00:00:01,2\n",
        HEADER + "1,2026-01-01T00:00:05+00:00,2026-01-01T00:00:01+00:00,2\n",
    ],
)
def test_invalid_csv_is_rejected(tmp_path: Path, content: str) -> None:
    source = tmp_path / "bad.csv"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(HistoryError):
        read_history_csv(source)
