from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from config import StrategyConfig, load_config
from database.connection import Database
from engine.risk import CALIBRATION_WINDOW, RiskSupervisor
from live.simulation import SimulationController
from tests.replay import GAP, flight, samples


def test_supervisor_checks_quality_and_exposure() -> None:
    supervisor = RiskSupervisor(StrategyConfig(virtual_balance=1000, max_stake_fraction=0.05))
    assert supervisor.veto(0.0, "GOOD") is None
    assert "quality" in supervisor.veto(0.0, "POOR")
    assert "exposure" in supervisor.veto(-900.0, "GOOD")


def test_supervisor_suspends_when_estimates_drift() -> None:
    supervisor = RiskSupervisor(StrategyConfig())
    targets = [{"target": 2.0, "estimated_probability": 0.9}]
    results = [supervisor.observe(targets, 1.0) for _ in range(CALIBRATION_WINDOW)]
    assert results[:-1] == [None] * (CALIBRATION_WINDOW - 1)
    assert "suspended" in results[-1]
    assert supervisor.veto(0.0, "GOOD") == results[-1]


@pytest.mark.parametrize(("quality", "bets"), [("GOOD", 2), ("POOR", 0)])
def test_agent_trades_virtually_on_its_own(
    database: Database, tmp_path: Path, quality: str, bets: int
) -> None:
    config = load_config(environ={"AVIATOR_DB_PATH": str(database.path)})
    config = replace(config, strategy=StrategyConfig(min_history_rounds=2))
    signal = {
        "recommendation": "SKIP",
        "data_quality": quality,
        "targets": [{"target": 2.0, "estimated_probability": 0.5}],
    }
    controller = SimulationController(
        config, database, tmp_path / "s", latest_signal=lambda: signal, output=lambda _: None
    )
    for sample in samples([*GAP, *flight(4.0), *flight(5.0), *flight(6.0), *flight(1.1)]):
        controller.handle(sample)
    summary = controller.simulation_summary()
    assert summary["wins"] + summary["losses"] == bets
    assert summary["virtual_balance"] == pytest.approx(1000 + summary["net"])
    assert summary["strategy"]["bets"] == bets
