"""Supervisor that can veto a virtual entry, whatever the strategy says."""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from config import StrategyConfig

CALIBRATION_WINDOW = 50
MAX_CALIBRATION_GAP = 0.20


class RiskSupervisor:
    """Check balance, exposure, data quality and recent calibration."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self.suspended: str | None = None
        self._scores: dict[float, deque[tuple[float, bool]]] = {}

    def balance(self, net: float) -> float:
        return self.config.virtual_balance + net

    def veto(self, net: float, data_quality: str) -> str | None:
        """Return why no virtual entry is allowed, or ``None``."""
        if self.suspended:
            return self.suspended
        if data_quality in ("INSUFFICIENT", "POOR", "unknown"):
            return f"data quality is {data_quality}"
        balance = self.balance(net)
        if self.config.simulated_stake > balance * self.config.max_stake_fraction + 1e-9:
            return "stake exceeds the exposure limit for the virtual balance"
        return None

    def observe(self, targets: Sequence[Mapping[str, Any]], crash: float) -> str | None:
        """Score the estimates made before a round; suspend if they drift.

        Returns the reason the first time signals are suspended.
        """
        for entry in targets:
            probability = entry.get("estimated_probability")
            if probability is None:
                continue
            window = self._scores.setdefault(
                entry["target"], deque(maxlen=CALIBRATION_WINDOW)
            )
            window.append((probability, crash >= entry["target"]))
            if self.suspended or len(window) < CALIBRATION_WINDOW:
                continue
            gap = abs(
                statistics.fmean(p for p, _ in window)
                - statistics.fmean(hit for _, hit in window)
            )
            if gap > MAX_CALIBRATION_GAP:
                self.suspended = (
                    f"suspended: estimates for {entry['target']:g}x were off by "
                    f"{gap:.0%} over the last {CALIBRATION_WINDOW} rounds"
                )
                return self.suspended
        return None
