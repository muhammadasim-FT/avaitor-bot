"""Screen capture through MSS with explicit monitor/region handling.

The reader returns BGR ``uint8`` images for OpenCV. MSS selects its native
backend, sets per-monitor DPI awareness on Windows, and interprets every
rectangle in physical screen pixels, so configured regions are never scaled by
the OS. A reader may be opened once and reused; alternatively ``capture_screen``
performs a single self-contained capture.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Self

import mss
import numpy as np
from mss.exception import ScreenShotError

from capture.region_config import (
    CaptureArea,
    MonitorInfo,
    RegionConfigError,
    monitors_from_mss,
    resolve_capture_area,
    select_monitor,
)
from config import CaptureConfig

__all__ = [
    "CapturedFrame",
    "ScreenCaptureError",
    "ScreenReader",
    "capture_screen",
]

LOGGER = logging.getLogger("aviator.capture.screen_reader")


class ScreenCaptureError(RuntimeError):
    """Raised when a screen capture cannot be performed."""


@dataclass(frozen=True, slots=True, eq=False)
class CapturedFrame:
    """One captured BGR frame together with the geometry and UTC timestamp."""

    image: np.ndarray
    captured_at: datetime
    monitor: MonitorInfo
    area: CaptureArea

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class ScreenReader:
    """Capture screenshots using a lazily opened MSS instance.

    Args:
        sct_factory: Optional zero-argument factory returning an MSS-compatible
            object. It exists for tests; production code uses ``mss.mss``.
    """

    def __init__(self, sct_factory: Callable[[], Any] | None = None) -> None:
        self._sct_factory = sct_factory if sct_factory is not None else mss.mss
        self._sct: Any | None = None

    def __enter__(self) -> Self:
        self._get_sct()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_sct(self) -> Any:
        if self._sct is None:
            try:
                self._sct = self._sct_factory()
            except (ScreenShotError, OSError) as exc:
                raise ScreenCaptureError(
                    f"Could not initialise screen capture: {exc}"
                ) from exc
        return self._sct

    def close(self) -> None:
        """Release the MSS handle. Safe to call more than once."""
        sct, self._sct = self._sct, None
        if sct is not None:
            close = getattr(sct, "close", None)
            if callable(close):
                try:
                    close()
                except (ScreenShotError, OSError):
                    LOGGER.debug(
                        "screen_reader_close_failed",
                        extra={"event": "screen_reader_close_failed"},
                        exc_info=True,
                    )

    def list_monitors(self) -> tuple[MonitorInfo, ...]:
        """Return the available physical monitors in MSS numbering order."""
        sct = self._get_sct()
        try:
            raw_monitors = sct.monitors
        except (ScreenShotError, OSError) as exc:
            raise ScreenCaptureError(f"Could not enumerate monitors: {exc}") from exc
        try:
            return monitors_from_mss(raw_monitors)
        except RegionConfigError as exc:
            raise ScreenCaptureError(str(exc)) from exc

    def capture(self, capture_config: CaptureConfig) -> CapturedFrame:
        """Capture the configured monitor or monitor-relative region."""
        if not isinstance(capture_config, CaptureConfig):
            raise TypeError("capture_config must be a CaptureConfig instance.")
        monitors = self.list_monitors()
        try:
            monitor = select_monitor(monitors, capture_config.monitor)
            area = resolve_capture_area(monitor, capture_config.region)
        except RegionConfigError as exc:
            raise ScreenCaptureError(str(exc)) from exc

        sct = self._get_sct()
        try:
            screenshot = sct.grab(area.as_mss_region())
        except (ScreenShotError, OSError) as exc:
            raise ScreenCaptureError(
                f"Screen capture failed for monitor {monitor.number} "
                f"({area.width}x{area.height} at {area.left},{area.top}): {exc}"
            ) from exc

        try:
            bgra = np.asarray(screenshot, dtype=np.uint8)
        except (TypeError, ValueError) as exc:
            raise ScreenCaptureError(
                f"Screen capture returned an unreadable image: {exc}"
            ) from exc
        expected_shape = (area.height, area.width)
        if (
            bgra.ndim != 3
            or bgra.shape[0] != expected_shape[0]
            or bgra.shape[1] != expected_shape[1]
        ):
            raise ScreenCaptureError(
                "Screen capture returned an unexpected image shape: "
                f"expected ({area.height}, {area.width}, 4), got {bgra.shape}."
            )
        if bgra.shape[2] < 3:
            raise ScreenCaptureError(
                f"Screen capture image has too few channels: {bgra.shape[2]}."
            )
        image = np.ascontiguousarray(bgra[:, :, :3])
        captured_at = datetime.now(UTC)
        return CapturedFrame(
            image=image,
            captured_at=captured_at,
            monitor=monitor,
            area=area,
        )


def capture_screen(capture_config: CaptureConfig) -> CapturedFrame:
    """Open MSS, take one capture, and release it immediately."""
    with ScreenReader() as reader:
        return reader.capture(capture_config)
