"""LIVE_SIMULATION: the observer plus virtual entries. Nothing is ever clicked."""

from __future__ import annotations

from typing import Any

from analysis.evaluation import net_returns, performance
from database.models import DecisionType, record_decision
from engine.history import load_crash_history
from engine.risk import RiskSupervisor
from engine.round_detector import RoundCrashed, RoundStarted
from engine.strategy import Recommendation, decide
from live.observation import ObservationController

REPORT_EVERY_ROUNDS = 10


class SimulationController(ObservationController):
    """Decide, supervise and settle virtual entries on its own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.supervisor = RiskSupervisor(self.config.strategy)
        self.returns: list[float] = []
        self._entry_rounds: list[float] = []

    def _on_started(self, event: RoundStarted) -> None:
        with self.database.connection() as conn:
            history = load_crash_history(conn)  # earlier rounds only
        super()._on_started(event)
        self._bet = None
        if not event.clean:
            return
        advice = decide(history, self.session.state, self.config.strategy)
        if advice.decision is DecisionType.BET:
            signal = self._current.signal or {}
            reason = self.supervisor.veto(
                self.session.state.net, signal.get("data_quality", "unknown")
            )
            if reason:
                advice = Recommendation(DecisionType.SKIP, reason, advice.probability)
        with self.database.transaction() as conn:
            decision = record_decision(
                conn,
                round_id=self._round_id,
                decision=advice.decision,
                estimated_probability=advice.probability,
                selected_target=advice.target,
                simulated_stake=advice.stake,
                timestamp=event.at,
            )
        if advice.decision is DecisionType.BET:
            self._bet = (decision.id, advice)
            self._current.target = advice.target
            self.output(f"  virtual entry {advice.stake:g} at {advice.target:g}x")
        else:
            self.output(f"  no virtual entry: {advice.reason}")

    def _on_crashed(self, event: RoundCrashed) -> None:
        bet = self._bet
        signal = self._current.signal or {}
        super()._on_crashed(event)
        if bet is not None:
            _, advice = bet
            unit = net_returns(
                _array(event.multiplier), advice.target, self.config.strategy.payout_fee
            )[0]
            self.returns.append(float(unit))
            self._entry_rounds.append(event.multiplier)
        reason = self.supervisor.observe(signal.get("targets", []), event.multiplier)
        if reason:
            self.output(reason)
        self.output(f"  virtual balance {self.balance:.2f}")

    @property
    def balance(self) -> float:
        return self.supervisor.balance(self.session.state.net)

    def simulation_summary(self) -> dict[str, Any]:
        """Results in units of stake, beside a fixed-target baseline."""
        lowest = min(self.config.strategy.cash_out_targets)
        baseline = net_returns(
            _array(*self._entry_rounds), lowest, self.config.strategy.payout_fee
        )
        return {
            "starting_balance": self.config.strategy.virtual_balance,
            "virtual_balance": self.balance,
            "net": self.session.state.net,
            "wins": self.session.wins,
            "losses": self.session.state.bets - self.session.wins,
            "suspended": self.supervisor.suspended,
            "strategy": performance(net_returns_from(self.returns)),
            f"baseline_always_{lowest:g}x_same_rounds": performance(baseline),
        }


def _array(*values: float):
    import numpy as np

    return np.asarray(values, dtype=float)


def net_returns_from(returns: list[float]):
    return _array(*returns)
