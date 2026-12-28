"""Scripted samples for round-detection and controller tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from engine.multiplier_detector import Sample

START = datetime(2026, 1, 1, tzinfo=UTC)
GAP: list[float | None] = [None] * 5


def samples(values: list[float | None], step: float = 0.5) -> list[Sample]:
    return [
        Sample(START + timedelta(seconds=i * step), v, 0.9 if v is not None else 0.0)
        for i, v in enumerate(values)
    ]


def flight(crash: float) -> list[float | None]:
    """A rising round that freezes at ``crash`` and then disappears."""
    rising = [v for v in (1.0, 1.2, 1.5, 2.0, 2.6, 3.4) if v < crash]
    return [*rising, crash, crash, crash, crash, *GAP]
