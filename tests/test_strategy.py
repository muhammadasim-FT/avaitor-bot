from __future__ import annotations

import pytest

from automation.simulated_betting import SimulatedSession, settle
from config import StrategyConfig
from database.models import DecisionType, SimulationOutcome
from engine.backtester import run_backtest
from engine.predictor import calibrate, estimate, wilson_interval
from engine.strategy import SessionState, decide

CONFIG = StrategyConfig(min_history_rounds=4)


def test_wilson_interval_brackets_frequency() -> None:
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_estimate_counts_target_as_hit() -> None:
    e = estimate([1.0, 2.0, 3.0, 1.2], 2.0, 0.03)
    assert (e.hits, e.probability) == (2, 0.5)
    assert e.baseline == pytest.approx(0.485)
    assert e.expected_value == pytest.approx(0.0)


def test_insufficient_data_skips_without_probability() -> None:
    advice = decide([5.0] * 3, SessionState(), CONFIG)
    assert advice.decision is DecisionType.SKIP
    assert advice.probability is None


def test_bets_on_eligible_target_with_highest_value() -> None:
    advice = decide([5.0, 5.0, 5.0, 1.0], SessionState(), CONFIG)
    assert (advice.decision, advice.target, advice.stake) == (DecisionType.BET, 3.0, 10.0)


def test_skips_when_no_target_is_probable_enough() -> None:
    advice = decide([1.0] * 4, SessionState(), CONFIG)
    assert advice.decision is DecisionType.SKIP
    assert advice.probability == 0.0


@pytest.mark.parametrize(
    "state",
    [
        SessionState(consecutive_losses=3),
        SessionState(bets=20),
        SessionState(net=-45.0),
    ],
)
def test_risk_limits_force_skip(state: SessionState) -> None:
    advice = decide([5.0] * 10, state, CONFIG)
    assert advice.decision is DecisionType.SKIP
    assert "limit" in advice.reason


def test_settlement_and_session_totals() -> None:
    session = SimulatedSession()
    session.apply(*settle(2.0, 10.0, 2.0))
    session.apply(*settle(2.0, 10.0, 1.99))
    session.apply(SimulationOutcome.VOID, 0.0)
    assert session.state == SessionState(bets=2, consecutive_losses=1, net=0.0)
    assert session.wins == 1


def test_backtest_does_not_see_the_round_it_bets_on() -> None:
    report = run_backtest([5.0] * 4 + [1.0], CONFIG)
    assert (report.evaluated, report.strategy.bets, report.strategy.wins) == (1, 1, 0)
    assert report.strategy.net == -10.0


def test_backtest_and_calibration_with_too_little_data() -> None:
    assert run_backtest([2.0] * 4, CONFIG).evaluated == 0
    assert calibrate([2.0] * 4, 2.0, 0.03, 4) is None
