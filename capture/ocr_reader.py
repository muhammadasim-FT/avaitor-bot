"""Tesseract OCR wrapper and single-frame multiplier reading.

This module is the Phase 2 proof of concept: it locates Tesseract, preprocesses
one image, runs OCR with a numeric whitelist, and reports a confidence-scored
multiplier candidate. It deliberately does not classify game phases, track
rounds, or persist anything; those are later-phase responsibilities.

A reading is only ``ACCEPTED`` when the text matches the strict multiplier
shape ``<number>x`` (for example ``2.45x``), the number is finite and at least
``1.0``, and Tesseract's mean word confidence meets ``OCRConfig.min_confidence``.
Anything else is reported as rejected with a status explaining why. OCR output
is treated as an uncertain observation, never as ground truth.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract

from capture.image_processor import preprocess_for_ocr, tighten_to_glyphs
from config import BASE_DIR, OCRConfig

__all__ = [
    "DEFAULT_OCR_TIMEOUT_SECONDS",
    "OCRError",
    "OCRExecutionError",
    "OCRReader",
    "OCRReading",
    "OCRStatus",
    "OCRUnavailableError",
    "normalize_ocr_text",
    "parse_multiplier_text",
    "reading_from_words",
    "resolve_tesseract_command",
    "words_from_tesseract_data",
]

DEFAULT_OCR_TIMEOUT_SECONDS = 5.0
_EXPECTED_TESSERACT_NAMES = frozenset({"tesseract", "tesseract.exe"})
_MULTIPLIER_PATTERN = re.compile(r"^(?P<value>[0-9]+(?:\.[0-9]+)?)[xX]$")


class OCRError(RuntimeError):
    """Base class for OCR runtime problems."""


class OCRUnavailableError(OCRError):
    """Raised when Tesseract or requested language data is not available."""


class OCRExecutionError(OCRError):
    """Raised when Tesseract starts but fails or times out."""


class OCRStatus(StrEnum):
    """Outcome of validating one OCR attempt."""

    ACCEPTED = "accepted"
    NO_TEXT = "no_text"
    INVALID_FORMAT = "invalid_format"
    LOW_CONFIDENCE = "low_confidence"


@dataclass(frozen=True, slots=True)
class OCRReading:
    """One OCR attempt with its raw text, normalized text and validation state."""

    raw_text: str
    text: str
    confidence: float
    multiplier: float | None
    status: OCRStatus

    @property
    def accepted(self) -> bool:
        """True only for a well-formed multiplier above the confidence floor."""
        return self.status is OCRStatus.ACCEPTED


def normalize_ocr_text(raw_text: str) -> str:
    """Remove whitespace and normalise an upper-case ``X`` suffix to ``x``.

    Other characters are left intact so invalid OCR output remains visible in
    diagnostics instead of being silently coerced into a number.
    """
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")
    return re.sub(r"\s+", "", raw_text).replace("X", "x")


def parse_multiplier_text(text: str) -> float | None:
    """Parse strict multiplier text such as ``2.45x``; return ``None`` if invalid.

    The suffix ``x``/``X`` is required, bare numbers are rejected, at least one
    digit must precede the decimal point, and the resulting value must be
    finite and ``>= 1.0``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    match = _MULTIPLIER_PATTERN.fullmatch(text.strip())
    if match is None:
        return None
    value = float(match.group("value"))
    if not math.isfinite(value) or value < 1.0:
        return None
    return value


def _validate_min_confidence(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError("min_confidence must be a finite number in [0.0, 1.0].")
    return float(value)


def reading_from_words(
    words: Sequence[tuple[str, float]], min_confidence: float
) -> OCRReading:
    """Build a validated reading from already-normalised OCR words.

    Args:
        words: ``(text, confidence)`` pairs where confidence is in ``[0.0, 1.0]``.
        min_confidence: Minimum mean word confidence for acceptance.
    """
    threshold = _validate_min_confidence(min_confidence)
    accepted_words: list[tuple[str, float]] = []
    for raw_word, raw_confidence in words:
        word = str(raw_word).strip()
        if not word:
            continue
        confidence = float(raw_confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("word confidence must be a finite number in [0.0, 1.0].")
        accepted_words.append((word, confidence))

    raw_text = " ".join(word for word, _ in accepted_words)
    text = normalize_ocr_text(raw_text)
    if not accepted_words:
        return OCRReading(
            raw_text="",
            text="",
            confidence=0.0,
            multiplier=None,
            status=OCRStatus.NO_TEXT,
        )

    confidence = sum(value for _, value in accepted_words) / len(accepted_words)
    multiplier = parse_multiplier_text(text)
    if multiplier is None:
        status = OCRStatus.INVALID_FORMAT
    elif confidence < threshold:
        status = OCRStatus.LOW_CONFIDENCE
    else:
        status = OCRStatus.ACCEPTED
    return OCRReading(
        raw_text=raw_text,
        text=text,
        confidence=confidence,
        multiplier=multiplier,
        status=status,
    )


def words_from_tesseract_data(data: Mapping[str, Any]) -> list[tuple[str, float]]:
    """Extract non-empty words from ``pytesseract.image_to_data`` output.

    Tesseract reports confidences on a 0-100 scale (and -1 for non-word rows);
    this helper drops negative rows, ignores blank tokens, and converts the
    remaining confidences to ``[0.0, 1.0]``.
    """
    texts = data.get("text", [])
    confidences = data.get("conf", [])
    words: list[tuple[str, float]] = []
    for raw_text, raw_confidence in zip(texts, confidences, strict=False):
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if not text:
            continue
        try:
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(confidence) or confidence < 0.0:
            continue
        words.append((text, min(max(confidence / 100.0, 0.0), 1.0)))
    return words


def _well_known_tesseract_paths() -> tuple[Path, ...]:
    paths: list[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        paths.append(
            Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe"
        )
        paths.append(Path(local_app_data) / "Tesseract-OCR" / "tesseract.exe")
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        program_files = os.environ.get(variable)
        if program_files:
            paths.append(Path(program_files) / "Tesseract-OCR" / "tesseract.exe")
    return tuple(paths)


def resolve_tesseract_command(configured: str) -> Path:
    """Resolve the configured Tesseract command to an existing executable.

    A name such as ``tesseract`` is looked up on ``PATH`` first. If it is not
    there, the standard per-user and machine-wide Windows installation folders
    are checked, which lets a normal Tesseract installer work without manually
    editing ``PATH`` or ``.env``. An explicit path must exist as given
    (relative paths are resolved from the project root).

    Raises:
        OCRUnavailableError: If no executable can be found.
    """
    if not isinstance(configured, str):
        raise TypeError("tesseract command must be a string.")
    raw = configured.strip()
    if not raw:
        raise OCRUnavailableError(
            "Tesseract command is empty; set AVIATOR_TESSERACT_CMD to the executable."
        )

    expanded = os.path.expandvars(os.path.expanduser(raw))
    candidate = Path(expanded)
    path_like = (
        any(separator in expanded for separator in ("/", "\\"))
        or candidate.is_absolute()
        or bool(candidate.drive)
    )
    if path_like:
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        candidate = candidate.resolve(strict=False)
        if candidate.is_file():
            return candidate
        raise OCRUnavailableError(
            f"Tesseract executable not found at {candidate} "
            f"(configured as {configured!r})."
        )

    on_path = shutil.which(expanded)
    if on_path is not None:
        return Path(on_path)

    if Path(expanded).name.lower() in _EXPECTED_TESSERACT_NAMES:
        for standard_path in _well_known_tesseract_paths():
            if standard_path.is_file():
                return standard_path

    raise OCRUnavailableError(
        f"Tesseract executable {configured!r} was not found on PATH or in the "
        "standard Windows installation folders. Install Tesseract 5.x or set "
        "AVIATOR_TESSERACT_CMD to its full path."
    )


class OCRReader:
    """Run Tesseract on images and return validated single-frame readings.

    ``pytesseract`` keeps the executable path in module-level state, so this
    class sets it once at construction. Intended for one reader per process.
    """

    def __init__(
        self,
        config: OCRConfig,
        *,
        timeout_seconds: float = DEFAULT_OCR_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(config, OCRConfig):
            raise TypeError("config must be an OCRConfig instance.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) <= 0.0
        ):
            raise ValueError("timeout_seconds must be a finite number > 0.")
        self.config = config
        self.timeout_seconds = float(timeout_seconds)
        self.executable = resolve_tesseract_command(config.tesseract_cmd)
        pytesseract.pytesseract.tesseract_cmd = str(self.executable)

    @property
    def tesseract_config(self) -> str:
        """Command-line options passed to Tesseract for each OCR call."""
        return (
            f"--oem 3 --psm {self.config.page_segmentation_mode} "
            f"-c tessedit_char_whitelist={self.config.char_whitelist}"
        )

    def check_ready(self) -> str:
        """Verify Tesseract starts and has the configured language data.

        Returns:
            The Tesseract version string.

        Raises:
            OCRUnavailableError: If Tesseract cannot start or language data is
                missing.
        """
        try:
            version = str(pytesseract.get_tesseract_version())
            languages = list(pytesseract.get_languages(config=""))
        except pytesseract.TesseractNotFoundError as exc:
            raise OCRUnavailableError(
                f"Tesseract could not be started at {self.executable}."
            ) from exc
        except pytesseract.TesseractError as exc:
            raise OCRUnavailableError(
                f"Tesseract could not start correctly: {exc}"
            ) from exc
        except OSError as exc:
            raise OCRUnavailableError(
                f"Could not execute Tesseract at {self.executable}: {exc}"
            ) from exc

        requested = [
            part.strip() for part in self.config.language.split("+") if part.strip()
        ]
        missing = [language for language in requested if language not in languages]
        if missing:
            available = ", ".join(languages) if languages else "none"
            raise OCRUnavailableError(
                "Tesseract language data is missing for: "
                f"{', '.join(missing)} (available: {available}). Install the "
                "language pack or change AVIATOR_OCR_LANGUAGE."
            )
        return version

    def second_opinion(self, first: OCRReading, image: np.ndarray) -> OCRReading:
        """Re-read a rejected frame with a different preparation of the image.

        Tesseract often reads a multiplier correctly yet reports very low
        confidence (repeated zeros especially). The reading is accepted when
        both passes produce the same valid text, or when the first pass found no
        multiplier and the second is confident. Otherwise ``first`` is kept.

        Args:
            first: Result of the normal pass.
            image: The unprocessed captured image.
        """
        if first.accepted:
            return first
        prepared = tighten_to_glyphs(image)
        if prepared is None:
            return first
        second = self.read(prepared, preprocess=False)
        if second.multiplier is None:
            return first
        agrees = first.text == second.text
        if not agrees and not (first.multiplier is None and second.accepted):
            return first
        return replace(
            second,
            confidence=max(first.confidence, second.confidence) if agrees else second.confidence,
            status=OCRStatus.ACCEPTED,
        )

    def read(self, image: np.ndarray, *, preprocess: bool = True) -> OCRReading:
        """OCR one image and validate the multiplier candidate.

        Args:
            image: BGR/BGRA/grayscale ``uint8`` image when ``preprocess`` is
                True, or an already prepared image when it is False.
            preprocess: Run :func:`preprocess_for_ocr` before OCR.

        Raises:
            OCRUnavailableError: If Tesseract cannot be launched.
            OCRExecutionError: If Tesseract fails or times out.
            ImageProcessingError: If preprocessing receives an invalid image.
        """
        prepared = preprocess_for_ocr(image) if preprocess else image
        try:
            data = pytesseract.image_to_data(
                prepared,
                lang=self.config.language,
                config=self.tesseract_config,
                output_type=pytesseract.Output.DICT,
                timeout=self.timeout_seconds,
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise OCRUnavailableError(
                f"Tesseract could not be started at {self.executable}."
            ) from exc
        except pytesseract.TesseractError as exc:
            raise OCRExecutionError(f"Tesseract failed: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise OCRExecutionError(
                f"Tesseract OCR timed out after {self.timeout_seconds:g} seconds."
            ) from exc
        except OSError as exc:
            raise OCRUnavailableError(
                f"Could not execute Tesseract at {self.executable}: {exc}"
            ) from exc

        if not isinstance(data, Mapping):
            raise OCRExecutionError(
                f"Tesseract returned an unexpected result type: {type(data).__name__}."
            )
        words = words_from_tesseract_data(data)
        return reading_from_words(words, self.config.min_confidence)
