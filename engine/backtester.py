"""Chronological backtest: each decision sees only earlier rounds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from automation.simulated_betting import SimulatedSession, settle
from config import StrategyConfig
from database.models import DecisionType
from engine.predictor import Calibration, calibrate
from engine.strategy import decide


@dataclass(frozen=True, slots=True)
class BettingRecord:
    name: str
    bets: int
    wins: int
    net: float
    staked: float

    @property
    def return_on_stake(self) -> float | None:
        return self.net / self.staked if self.staked else None


@dataclass(frozen=True, slots=True)
class BacktestReport:
    rounds: int
    evaluated: int
    strategy: BettingRecord
    baselines: tuple[BettingRecord, ...]
    calibrations: tuple[Calibration, ...]


def run_backtest(history: Sequence[float], config: StrategyConfig) -> BacktestReport:
    """Replay ``history`` (oldest first) as a single simulated session.

    Baselines bet every evaluated round at a fixed target with no limits.
    """
    start = config.min_history_rounds
    evaluated = history[start:]
    session = SimulatedSession()
    seen = list(history[:start])
    for crash in evaluated:
        advice = decide(seen, session.state, config)
        if advice.decision is DecisionType.BET:
            assert advice.target is not None
            session.apply(*settle(advice.target, advice.stake, crash))
        seen.append(crash)

    stake = config.simulated_stake
    baselines = []
    for target in config.cash_out_targets:
        results = [settle(target, stake, crash) for crash in evaluated]
        baselines.append(
            BettingRecord(
                name=f"always {target:g}x",
                bets=len(results),
                wins=sum(1 for _, amount in results if amount > 0),
                net=sum(amount for _, amount in results),
                staked=stake * len(results),
            )
        )
    calibrations = [
        calibrate(history, target, config.house_edge, start)
        for target in config.cash_out_targets
    ]
    return BacktestReport(
        rounds=len(history),
        evaluated=len(evaluated),
        strategy=BettingRecord(
            name="strategy",
            bets=session.state.bets,
            wins=session.wins,
            net=session.state.net,
            staked=stake * session.state.bets,
        ),
        baselines=tuple(baselines),
        calibrations=tuple(c for c in calibrations if c is not None),
    )
