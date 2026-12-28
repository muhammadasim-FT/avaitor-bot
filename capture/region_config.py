"""Translate monitor selection and configured crop regions into physical pixels.

``config.ScreenRegion`` is expressed relative to the selected monitor in
physical screen pixels. This module turns that relative rectangle into an
absolute virtual-screen rectangle that MSS can capture, and reports malformed
or out-of-bounds geometry before any pixels are read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from config import ScreenRegion

__all__ = [
    "CaptureArea",
    "MonitorInfo",
    "RegionConfigError",
    "monitors_from_mss",
    "resolve_capture_area",
    "select_monitor",
]


class RegionConfigError(ValueError):
    """Raised when a monitor or capture region cannot be resolved safely."""


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    """One physical display in the virtual desktop.

    ``left`` and ``top`` may be negative when a secondary monitor sits to the
    left of or above the primary monitor. ``number`` follows MSS numbering:
    1 is the first physical monitor and 0 (the combined virtual desktop) is
    never represented here.
    """

    number: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.number, bool)
            or not isinstance(self.number, int)
            or self.number < 1
        ):
            raise RegionConfigError("monitor number must be an integer >= 1.")
        if (
            isinstance(self.width, bool)
            or not isinstance(self.width, int)
            or self.width <= 0
        ):
            raise RegionConfigError("monitor width must be a positive integer.")
        if (
            isinstance(self.height, bool)
            or not isinstance(self.height, int)
            or self.height <= 0
        ):
            raise RegionConfigError("monitor height must be a positive integer.")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def as_mss_region(self) -> dict[str, int]:
        """Return this monitor's rectangle in MSS monitor-dictionary form."""
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class CaptureArea:
    """Absolute virtual-screen rectangle passed to MSS."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.width, bool)
            or not isinstance(self.width, int)
            or self.width <= 0
        ):
            raise RegionConfigError("capture width must be a positive integer.")
        if (
            isinstance(self.height, bool)
            or not isinstance(self.height, int)
            or self.height <= 0
        ):
            raise RegionConfigError("capture height must be a positive integer.")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def as_mss_region(self) -> dict[str, int]:
        """Return this rectangle in the mapping form accepted by ``MSS.grab``."""
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


def _raw_int(raw: Mapping[str, Any], key: str, number: int) -> int:
    if key not in raw:
        raise RegionConfigError(f"MSS monitor {number} is missing {key!r}.")
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise RegionConfigError(
            f"MSS monitor {number} field {key!r} must be an integer, got {value!r}."
        )
    return value


def monitors_from_mss(
    raw_monitors: Sequence[Mapping[str, Any]],
) -> tuple[MonitorInfo, ...]:
    """Convert MSS's monitor list into validated physical-monitor records.

    MSS puts the combined virtual desktop at index 0 and physical monitors at
    index 1 and above. The virtual desktop entry is skipped so that monitor
    numbers in this application match the user's configured MSS numbers.
    """
    if not raw_monitors:
        raise RegionConfigError("MSS returned no monitors.")
    physical = list(raw_monitors)[1:]
    if not physical:
        raise RegionConfigError("MSS returned no physical monitors.")

    monitors: list[MonitorInfo] = []
    for number, raw in enumerate(physical, start=1):
        if not isinstance(raw, Mapping):
            raise RegionConfigError(
                f"MSS monitor {number} must be a mapping, got {type(raw).__name__}."
            )
        name_value = raw.get("name", "")
        monitors.append(
            MonitorInfo(
                number=number,
                left=_raw_int(raw, "left", number),
                top=_raw_int(raw, "top", number),
                width=_raw_int(raw, "width", number),
                height=_raw_int(raw, "height", number),
                is_primary=bool(raw.get("is_primary", False)),
                name=str(name_value) if name_value is not None else "",
            )
        )
    return tuple(monitors)


def select_monitor(monitors: Sequence[MonitorInfo], number: int) -> MonitorInfo:
    """Return the monitor with the requested 1-based MSS number."""
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise RegionConfigError("monitor number must be an integer >= 1.")
    if not monitors:
        raise RegionConfigError("No monitors are available.")
    if number > len(monitors):
        raise RegionConfigError(
            f"Monitor {number} was requested, but only {len(monitors)} "
            "physical monitor(s) are available."
        )
    monitor = monitors[number - 1]
    if monitor.number != number:
        raise RegionConfigError(
            f"Monitor list is not in MSS order: expected monitor {number}, "
            f"found {monitor.number}."
        )
    return monitor


def resolve_capture_area(
    monitor: MonitorInfo, region: ScreenRegion | None
) -> CaptureArea:
    """Resolve a monitor-relative region into absolute screen coordinates.

    ``region=None`` selects the whole monitor. Otherwise the region must fit
    completely inside the monitor; clipping is deliberately rejected because
    a silently truncated crop would change what the OCR stage sees.
    """
    if region is None:
        return CaptureArea(
            left=monitor.left,
            top=monitor.top,
            width=monitor.width,
            height=monitor.height,
        )
    if not isinstance(region, ScreenRegion):
        raise TypeError("region must be a ScreenRegion or None.")
    if region.left + region.width > monitor.width:
        raise RegionConfigError(
            f"Capture region right edge ({region.left + region.width}) exceeds "
            f"monitor {monitor.number} width ({monitor.width}). Region coordinates "
            "are relative to the selected monitor."
        )
    if region.top + region.height > monitor.height:
        raise RegionConfigError(
            f"Capture region bottom edge ({region.top + region.height}) exceeds "
            f"monitor {monitor.number} height ({monitor.height}). Region coordinates "
            "are relative to the selected monitor."
        )
    return CaptureArea(
        left=monitor.left + region.left,
        top=monitor.top + region.top,
        width=region.width,
        height=region.height,
    )
