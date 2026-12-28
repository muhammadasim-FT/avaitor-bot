"""Single-frame screen-capture + OCR probe used to validate Phase 2.

The probe takes exactly one screenshot, preprocesses it, runs Tesseract once,
and formats the resulting observation. It is a diagnostic tool: it does not
track rounds, write to the database, or make any betting decision.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from capture.image_processor import ImageProcessingError, preprocess_for_ocr
from capture.ocr_reader import OCRReader, OCRReading
from capture.screen_reader import CapturedFrame, ScreenReader
from config import AppConfig

__all__ = ["ProbeResult", "format_probe_result", "run_ocr_probe", "save_image"]

_SAVE_ENCODINGS = {
    ".png": ".png",
    ".jpg": ".jpg",
    ".jpeg": ".jpg",
    ".bmp": ".bmp",
}


@dataclass(frozen=True, slots=True, eq=False)
class ProbeResult:
    """Everything produced by one OCR probe run."""

    frame: CapturedFrame
    processed_image: np.ndarray
    reading: OCRReading
    capture_seconds: float
    ocr_seconds: float


def run_ocr_probe(
    config: AppConfig,
    *,
    screen_reader: ScreenReader | None = None,
    ocr_reader: OCRReader | None = None,
) -> ProbeResult:
    """Capture once, preprocess once, and OCR once.

    Args:
        config: Fully validated application configuration.
        screen_reader: Optional pre-created screen reader (for tests or reuse).
            When omitted a reader is opened and closed for this probe.
        ocr_reader: Optional pre-created OCR reader (for tests or reuse). When
            omitted a reader is created from ``config.ocr``.

    Raises:
        OCRUnavailableError: If Tesseract is missing or language data is absent.
        ScreenCaptureError: If screen capture fails.
        OCRExecutionError: If Tesseract fails or times out.
        ImageProcessingError: If the captured image cannot be preprocessed.
    """
    if not isinstance(config, AppConfig):
        raise TypeError("config must be an AppConfig instance.")

    reader = ocr_reader if ocr_reader is not None else OCRReader(config.ocr)
    reader.check_ready()

    owns_screen_reader = screen_reader is None
    capture_reader = screen_reader if screen_reader is not None else ScreenReader()
    try:
        capture_started = time.perf_counter()
        frame = capture_reader.capture(config.capture)
        capture_seconds = time.perf_counter() - capture_started
    finally:
        if owns_screen_reader:
            capture_reader.close()

    ocr_started = time.perf_counter()
    processed = preprocess_for_ocr(frame.image)
    reading = reader.read(processed, preprocess=False)
    reading = reader.second_opinion(reading, frame.image)
    ocr_seconds = time.perf_counter() - ocr_started
    return ProbeResult(
        frame=frame,
        processed_image=processed,
        reading=reading,
        capture_seconds=capture_seconds,
        ocr_seconds=ocr_seconds,
    )


def save_image(path: Path | str, image: np.ndarray) -> Path:
    """Write a BGR or grayscale image based on the target file extension.

    Supports ``.png``, ``.jpg``, ``.jpeg`` and ``.bmp``. Uses ``cv2.imencode``
    plus ``Path.write_bytes`` so Unicode Windows paths work reliably.
    """
    destination = Path(path)
    suffix = destination.suffix.lower()
    encoding = _SAVE_ENCODINGS.get(suffix)
    if encoding is None:
        raise ImageProcessingError(
            "Unsupported image extension "
            f"{destination.suffix!r}; use .png, .jpg, .jpeg or .bmp."
        )
    if not isinstance(image, np.ndarray) or image.size == 0 or image.dtype != np.uint8:
        raise ImageProcessingError("image must be a non-empty uint8 numpy array.")
    try:
        ok, encoded = cv2.imencode(encoding, image)
    except cv2.error as exc:
        raise ImageProcessingError(f"Could not encode image: {exc}") from exc
    if not ok:
        raise ImageProcessingError(f"Could not encode image for {destination}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encoded.tobytes())
    return destination


def format_probe_result(result: ProbeResult, config: AppConfig) -> str:
    """Render a human-readable probe report."""
    frame = result.frame
    reading = result.reading
    monitor = frame.monitor
    area = frame.area
    primary = " (primary)" if monitor.is_primary else ""
    name = f" {monitor.name}" if monitor.name else ""
    raw_ocr = repr(reading.raw_text) if reading.raw_text else "<empty>"
    normalized = repr(reading.text) if reading.text else "<empty>"
    multiplier = f"{reading.multiplier:g}" if reading.multiplier is not None else "none"
    status = reading.status.value.replace("_", " ").upper()
    if config.capture.region is None:
        region_source = "full monitor"
    else:
        region_source = "configured crop"
    lines = [
        "OCR PROBE",
        f"Captured (UTC): {frame.captured_at.isoformat()}",
        (
            f"Monitor: {monitor.number}{primary}{name} "
            f"({monitor.width}x{monitor.height} at {monitor.left},{monitor.top})"
        ),
        (
            f"Capture Area: left={area.left}, top={area.top}, "
            f"width={area.width}, height={area.height} ({region_source})"
        ),
        f"Raw OCR: {raw_ocr}",
        f"Normalized Text: {normalized}",
        (
            f"Confidence: {reading.confidence:.3f} "
            f"(minimum {config.ocr.min_confidence:.3f})"
        ),
        f"Multiplier: {multiplier}",
        f"Status: {status}",
        (
            f"Timing: capture {result.capture_seconds:.3f}s, "
            f"preprocess + OCR {result.ocr_seconds:.3f}s"
        ),
    ]
    return "\n".join(lines)
