"""BET/SKIP recommendation for the *next* round, for simulation only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from config import StrategyConfig
from database.models import DecisionType
from engine.predictor import Estimate, estimate


@dataclass(frozen=True, slots=True)
class SessionState:
    """Running totals that the risk limits are checked against."""

    bets: int = 0
    consecutive_losses: int = 0
    net: float = 0.0


@dataclass(frozen=True, slots=True)
class Recommendation:
    decision: DecisionType
    reason: str
    probability: float | None = None
    target: float | None = None
    stake: float = 0.0
    estimate: Estimate | None = None


def _limit_reached(state: SessionState, config: StrategyConfig) -> str | None:
    if state.consecutive_losses >= config.max_consecutive_losses:
        return "consecutive loss limit reached"
    if state.bets >= config.max_bets_per_session:
        return "session bet limit reached"
    if config.simulated_stake - state.net > config.max_session_loss + 1e-9:
        return "session loss limit would be exceeded"
    return None


def decide(
    history: Sequence[float], state: SessionState, config: StrategyConfig
) -> Recommendation:
    """Recommend using only ``history``, which must precede the round.

    A target is eligible when its historical frequency reaches the configured
    minimum probability; the eligible target with the highest estimated value
    is chosen.
    """
    limit = _limit_reached(state, config)
    if limit is not None:
        return Recommendation(DecisionType.SKIP, limit)
    if len(history) < config.min_history_rounds:
        return Recommendation(
            DecisionType.SKIP,
            f"insufficient data ({len(history)}/{config.min_history_rounds} rounds)",
        )
    estimates = [
        estimate(history, target, config.house_edge) for target in config.cash_out_targets
    ]
    eligible = [e for e in estimates if e.probability >= config.min_estimated_probability]
    if not eligible:
        best = max(estimates, key=lambda e: e.probability)
        return Recommendation(
            DecisionType.SKIP,
            "no target reaches the minimum estimated probability",
            probability=best.probability,
            estimate=best,
        )
    chosen = max(eligible, key=lambda e: e.expected_value)
    return Recommendation(
        DecisionType.BET,
        f"{chosen.hits}/{chosen.observations} rounds reached {chosen.target:g}x",
        probability=chosen.probability,
        target=chosen.target,
        stake=config.simulated_stake,
        estimate=chosen,
    )
