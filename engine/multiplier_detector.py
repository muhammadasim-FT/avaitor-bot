"""Turn the configured screen region into a stream of multiplier samples.

A sample carries a value only when the OCR reading was ``ACCEPTED``. Anything
else is "unknown" (``value is None``): never a crash and never a result.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from capture.ocr_reader import OCRExecutionError, OCRReader
from capture.screen_reader import ScreenReader
from config import CaptureConfig

LOGGER = logging.getLogger("aviator.engine.multiplier_detector")


@dataclass(frozen=True, slots=True)
class Sample:
    """One look at the screen."""

    captured_at: datetime
    value: float | None = None
    confidence: float = 0.0


class MultiplierDetector:
    """Capture one frame, OCR it, and report a :class:`Sample`."""

    def __init__(
        self, capture: CaptureConfig, screen: ScreenReader, ocr: OCRReader
    ) -> None:
        self._capture = capture
        self._screen = screen
        self._ocr = ocr

    def sample(self) -> Sample:
        """Read the region once.

        Raises:
            ScreenCaptureError: If the screen cannot be captured.
            OCRUnavailableError: If Tesseract cannot be launched.
        """
        frame = self._screen.capture(self._capture)
        try:
            reading = self._ocr.second_opinion(self._ocr.read(frame.image), frame.image)
        except OCRExecutionError as exc:
            LOGGER.warning(
                "ocr_frame_failed",
                extra={"event": "ocr_frame_failed", "error": str(exc)},
            )
            return Sample(frame.captured_at)
        if not reading.accepted:
            return Sample(frame.captured_at)
        return Sample(frame.captured_at, reading.multiplier, reading.confidence)
