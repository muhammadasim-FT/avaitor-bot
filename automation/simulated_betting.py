"""Settlement and bookkeeping for bets that exist only in this program."""

from __future__ import annotations

from dataclasses import dataclass, field

from database.models import SimulationOutcome
from engine.strategy import SessionState


def settle(target: float, stake: float, crash_multiplier: float) -> tuple[SimulationOutcome, float]:
    """A cash-out at ``target`` succeeds when the round reaches it."""
    if target <= 1.0 or stake <= 0.0 or crash_multiplier < 1.0:
        raise ValueError("require target > 1.0, stake > 0 and crash_multiplier >= 1.0.")
    if crash_multiplier >= target:
        return SimulationOutcome.CASHED_OUT, stake * (target - 1.0)
    return SimulationOutcome.LOST, -stake


@dataclass(slots=True)
class SimulatedSession:
    """One session's running totals."""

    state: SessionState = field(default_factory=SessionState)
    wins: int = 0

    def apply(self, outcome: SimulationOutcome, profit_loss: float) -> None:
        if outcome is SimulationOutcome.VOID:
            return
        lost = outcome is SimulationOutcome.LOST
        self.wins += 0 if lost else 1
        self.state = SessionState(
            bets=self.state.bets + 1,
            consecutive_losses=self.state.consecutive_losses + 1 if lost else 0,
            net=self.state.net + profit_loss,
        )
