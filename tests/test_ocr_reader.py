from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract
import pytest

import capture.ocr_reader as ocr_reader_module
from capture.image_processor import preprocess_for_ocr
from capture.ocr_reader import (
    DEFAULT_OCR_TIMEOUT_SECONDS,
    OCRExecutionError,
    OCRReader,
    OCRReading,
    OCRStatus,
    OCRUnavailableError,
    normalize_ocr_text,
    parse_multiplier_text,
    reading_from_words,
    resolve_tesseract_command,
    words_from_tesseract_data,
)
from config import OCRConfig
from tests.image_factory import render_multiplier_image


@pytest.fixture(autouse=True)
def restore_pytesseract_command() -> Any:
    original = pytesseract.pytesseract.tesseract_cmd
    try:
        yield
    finally:
        pytesseract.pytesseract.tesseract_cmd = original


def _fake_reader(tmp_path: Path, **config_overrides: Any) -> OCRReader:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"fake")
    values: dict[str, Any] = {"tesseract_cmd": str(executable)}
    values.update(config_overrides)
    return OCRReader(OCRConfig(**values))


# ---------------------------------------------------------------------------
# Pure parsing and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2.45x", 2.45),
        ("2.45X", 2.45),
        ("1x", 1.0),
        ("1.0x", 1.0),
        ("10.50x", 10.5),
        (" 3.7x ", 3.7),
        ("1000x", 1000.0),
        ("01.50x", 1.5),
    ],
)
def test_parse_multiplier_text_accepts_valid_values(text: str, expected: float) -> None:
    assert parse_multiplier_text(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x",
        "2.45",
        "2.45 x",
        ".5x",
        "1.x",
        "1.2.3x",
        "0.99x",
        "0x",
        "abc",
        "2.45xx",
        "-2.0x",
        "1,50x",
        "1.5y",
        "NaNx",
        "infx",
        "٢.٥x",
        "9" * 400 + "x",
    ],
)
def test_parse_multiplier_text_rejects_invalid_values(text: str) -> None:
    assert parse_multiplier_text(text) is None


def test_parse_multiplier_text_requires_string() -> None:
    with pytest.raises(TypeError, match="string"):
        parse_multiplier_text(2.45)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" 2.45 X ", "2.45x"),
        ("1 . 2 4 x", "1.24x"),
        ("10.50x\n", "10.50x"),
        ("2.45Y", "2.45Y"),
        ("", ""),
    ],
)
def test_normalize_ocr_text(raw: str, expected: str) -> None:
    assert normalize_ocr_text(raw) == expected


def test_normalize_ocr_text_requires_string() -> None:
    with pytest.raises(TypeError, match="string"):
        normalize_ocr_text(None)  # type: ignore[arg-type]


def test_reading_from_words_accepts_confident_multiplier() -> None:
    reading = reading_from_words([("2.45x", 0.9)], 0.65)

    assert reading == OCRReading(
        raw_text="2.45x",
        text="2.45x",
        confidence=0.9,
        multiplier=2.45,
        status=OCRStatus.ACCEPTED,
    )
    assert reading.accepted is True


def test_reading_from_words_joins_split_tokens_and_averages_confidence() -> None:
    reading = reading_from_words([("2.45", 0.8), ("X", 0.6)], 0.65)

    assert reading.raw_text == "2.45 X"
    assert reading.text == "2.45x"
    assert reading.confidence == pytest.approx(0.7)
    assert reading.multiplier == 2.45
    assert reading.status is OCRStatus.ACCEPTED


def test_reading_from_words_skips_blank_tokens() -> None:
    reading = reading_from_words([("", 0.1), ("  ", 0.2), ("1.50x", 0.8)], 0.65)

    assert reading.raw_text == "1.50x"
    assert reading.confidence == pytest.approx(0.8)
    assert reading.status is OCRStatus.ACCEPTED


def test_reading_from_words_confidence_threshold_is_inclusive() -> None:
    assert reading_from_words([("2.00x", 0.65)], 0.65).accepted is True
    reading = reading_from_words([("2.00x", 0.6499)], 0.65)
    assert reading.status is OCRStatus.LOW_CONFIDENCE
    assert reading.accepted is False
    # A well-formed but under-confident reading still exposes its parsed value.
    assert reading.multiplier == 2.0


def test_reading_from_words_reports_invalid_format_before_confidence() -> None:
    reading = reading_from_words([("24", 0.99)], 0.65)

    assert reading.text == "24"
    assert reading.multiplier is None
    assert reading.confidence == pytest.approx(0.99)
    assert reading.status is OCRStatus.INVALID_FORMAT
    assert reading.accepted is False

    low_confidence_invalid = reading_from_words([("2.45xx", 0.1)], 0.65)
    assert low_confidence_invalid.status is OCRStatus.INVALID_FORMAT


def test_reading_from_words_reports_no_text() -> None:
    assert reading_from_words([], 0.65) == OCRReading(
        raw_text="",
        text="",
        confidence=0.0,
        multiplier=None,
        status=OCRStatus.NO_TEXT,
    )
    assert reading_from_words([(" ", 0.9)], 0.65).status is OCRStatus.NO_TEXT


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan"), float("inf")])
def test_reading_from_words_rejects_invalid_word_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="word confidence"):
        reading_from_words([("2.45x", confidence)], 0.65)


@pytest.mark.parametrize(
    "min_confidence", [-0.1, 1.1, float("nan"), float("inf"), True, "0.65"]
)
def test_reading_from_words_rejects_invalid_min_confidence(
    min_confidence: object,
) -> None:
    with pytest.raises(ValueError, match="min_confidence"):
        reading_from_words([("2.45x", 0.9)], min_confidence)  # type: ignore[arg-type]


def test_reading_from_words_requires_numeric_confidence() -> None:
    with pytest.raises(ValueError):
        reading_from_words([("2.45x", "high")], 0.65)  # type: ignore[list-item]


def test_words_from_tesseract_data_filters_non_words_and_normalises_scale() -> None:
    data = {
        "text": ["", "2.45x", "  ", "x", "noise", "high"],
        "conf": ["-1", "91.5", "80", "0", "oops", "150"],
    }

    words = words_from_tesseract_data(data)

    assert words == [("2.45x", 0.915), ("x", 0.0), ("high", 1.0)]


def test_words_from_tesseract_data_handles_missing_or_unequal_columns() -> None:
    assert words_from_tesseract_data({}) == []
    assert words_from_tesseract_data({"text": ["1.5x"], "conf": []}) == []
    assert words_from_tesseract_data({"text": ["1.5x", "2.0x"], "conf": ["80"]}) == [
        ("1.5x", 0.8)
    ]
    assert words_from_tesseract_data({"text": [None], "conf": ["80"]}) == []


# ---------------------------------------------------------------------------
# Tesseract command resolution and OCRReader
# ---------------------------------------------------------------------------


def test_resolve_tesseract_command_finds_explicit_executable(tmp_path: Path) -> None:
    executable = tmp_path / "custom" / "tesseract.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"fake")

    resolved = resolve_tesseract_command(str(executable))

    assert resolved == executable.resolve()


def test_resolve_tesseract_command_rejects_missing_explicit_path(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing" / "tesseract.exe"
    with pytest.raises(OCRUnavailableError, match="not found at"):
        resolve_tesseract_command(str(missing))


def test_resolve_tesseract_command_uses_path_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "path-tesseract.exe"
    executable.write_bytes(b"fake")
    calls: list[str] = []

    def fake_which(name: str) -> str | None:
        calls.append(name)
        return str(executable) if name == "my-tesseract" else None

    monkeypatch.setattr(ocr_reader_module.shutil, "which", fake_which)

    assert resolve_tesseract_command("my-tesseract") == executable
    assert calls == ["my-tesseract"]


def test_resolve_tesseract_command_falls_back_to_standard_install_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing.exe"
    installed = tmp_path / "Tesseract-OCR" / "tesseract.exe"
    installed.parent.mkdir()
    installed.write_bytes(b"fake")
    monkeypatch.setattr(ocr_reader_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        ocr_reader_module,
        "_well_known_tesseract_paths",
        lambda: (missing, installed),
    )

    assert resolve_tesseract_command("tesseract") == installed
    assert resolve_tesseract_command("TESSERACT.EXE") == installed


def test_resolve_tesseract_command_does_not_fallback_for_custom_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = tmp_path / "tesseract.exe"
    installed.write_bytes(b"fake")
    monkeypatch.setattr(ocr_reader_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        ocr_reader_module, "_well_known_tesseract_paths", lambda: (installed,)
    )

    with pytest.raises(OCRUnavailableError, match="AVIATOR_TESSERACT_CMD"):
        resolve_tesseract_command("other-ocr")


def test_resolve_tesseract_command_rejects_blank_and_non_string() -> None:
    with pytest.raises(OCRUnavailableError, match="empty"):
        resolve_tesseract_command("   ")
    with pytest.raises(TypeError, match="string"):
        resolve_tesseract_command(None)  # type: ignore[arg-type]


def test_ocr_reader_validates_arguments_and_sets_global_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"fake")
    monkeypatch.setattr(
        "capture.ocr_reader.resolve_tesseract_command", lambda _cmd: executable
    )

    with pytest.raises(TypeError, match="OCRConfig"):
        OCRReader("bad")  # type: ignore[arg-type]
    for timeout in (0, -1, float("nan"), float("inf"), True, "5"):
        with pytest.raises(ValueError, match="timeout_seconds"):
            OCRReader(OCRConfig(), timeout_seconds=timeout)  # type: ignore[arg-type]

    reader = OCRReader(OCRConfig())
    assert reader.executable == executable
    assert reader.timeout_seconds == DEFAULT_OCR_TIMEOUT_SECONDS
    assert pytesseract.pytesseract.tesseract_cmd == str(executable)
    assert reader.tesseract_config == (
        "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789.xX"
    )


def test_ocr_reader_builds_config_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"fake")
    monkeypatch.setattr(
        "capture.ocr_reader.resolve_tesseract_command", lambda _cmd: executable
    )
    reader = OCRReader(
        OCRConfig(
            language="eng+osd",
            page_segmentation_mode=13,
            char_whitelist="0123456789x",
        ),
        timeout_seconds=2.5,
    )

    assert reader.timeout_seconds == 2.5
    assert reader.tesseract_config == (
        "--oem 3 --psm 13 -c tessedit_char_whitelist=0123456789x"
    )


def test_check_ready_returns_version_and_checks_languages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"fake")
    monkeypatch.setattr(
        "capture.ocr_reader.resolve_tesseract_command", lambda _cmd: executable
    )
    reader = OCRReader(OCRConfig(language="eng+osd"))
    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_tesseract_version", lambda: "5.5.6"
    )
    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_languages",
        lambda config="": ["eng", "osd"],
    )

    assert reader.check_ready() == "5.5.6"


def test_check_ready_reports_missing_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"fake")
    monkeypatch.setattr(
        "capture.ocr_reader.resolve_tesseract_command", lambda _cmd: executable
    )
    reader = OCRReader(OCRConfig(language="eng+deu"))
    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_tesseract_version", lambda: "5.5.6"
    )
    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_languages",
        lambda config="": ["eng", "osd"],
    )

    with pytest.raises(OCRUnavailableError, match="deu") as excinfo:
        reader.check_ready()
    assert "eng, osd" in str(excinfo.value)


def test_check_ready_wraps_launch_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "tesseract.exe"
    executable.write_bytes(b"fake")
    monkeypatch.setattr(
        "capture.ocr_reader.resolve_tesseract_command", lambda _cmd: executable
    )
    reader = OCRReader(OCRConfig())

    def not_found() -> Any:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_tesseract_version", not_found
    )
    with pytest.raises(OCRUnavailableError, match="could not be started"):
        reader.check_ready()

    def bad_install() -> Any:
        raise pytesseract.TesseractError(1, "failed to init")

    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_tesseract_version", bad_install
    )
    with pytest.raises(OCRUnavailableError, match="could not start correctly"):
        reader.check_ready()

    def os_error() -> Any:
        raise OSError("denied")

    monkeypatch.setattr(
        "capture.ocr_reader.pytesseract.get_tesseract_version", os_error
    )
    with pytest.raises(OCRUnavailableError, match="Could not execute"):
        reader.check_ready()


def test_read_preprocesses_and_passes_expected_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _fake_reader(tmp_path)
    source = np.zeros((10, 20, 3), dtype=np.uint8)
    prepared = np.full((30, 50), 255, dtype=np.uint8)
    calls: list[tuple[object, dict[str, Any]]] = []

    def fake_preprocess(image: np.ndarray) -> np.ndarray:
        assert image is source
        return prepared

    def fake_image_to_data(image: object, **kwargs: Any) -> dict[str, Any]:
        calls.append((image, kwargs))
        return {
            "text": ["", "2.45x"],
            "conf": ["-1", "90"],
        }

    monkeypatch.setattr(ocr_reader_module, "preprocess_for_ocr", fake_preprocess)
    monkeypatch.setattr(
        ocr_reader_module.pytesseract, "image_to_data", fake_image_to_data
    )

    reading = reader.read(source)

    assert reading.status is OCRStatus.ACCEPTED
    assert reading.multiplier == 2.45
    assert reading.confidence == pytest.approx(0.9)
    assert len(calls) == 1
    image_arg, kwargs = calls[0]
    assert image_arg is prepared
    assert kwargs == {
        "lang": "eng",
        "config": reader.tesseract_config,
        "output_type": pytesseract.Output.DICT,
        "timeout": DEFAULT_OCR_TIMEOUT_SECONDS,
    }


def test_read_can_skip_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _fake_reader(tmp_path)
    prepared = np.full((30, 50), 255, dtype=np.uint8)
    seen: list[object] = []

    def fail_preprocess(_image: np.ndarray) -> np.ndarray:
        raise AssertionError("preprocessing should not be called")

    def fake_image_to_data(image: object, **_kwargs: Any) -> dict[str, Any]:
        seen.append(image)
        return {"text": ["2.45x"], "conf": ["91"]}

    monkeypatch.setattr(ocr_reader_module, "preprocess_for_ocr", fail_preprocess)
    monkeypatch.setattr(
        ocr_reader_module.pytesseract, "image_to_data", fake_image_to_data
    )

    reading = reader.read(prepared, preprocess=False)

    assert reading.accepted is True
    assert seen == [prepared]


def test_read_wraps_tesseract_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _fake_reader(tmp_path)
    image = np.zeros((10, 10), dtype=np.uint8)
    monkeypatch.setattr(ocr_reader_module, "preprocess_for_ocr", lambda img: img)

    def raise_error(error: Exception) -> Any:
        def fake_image_to_data(*_args: Any, **_kwargs: Any) -> Any:
            raise error

        return fake_image_to_data

    cases: list[tuple[Exception, type[Exception], str]] = [
        (
            pytesseract.TesseractNotFoundError(),
            OCRUnavailableError,
            "could not be started",
        ),
        (
            pytesseract.TesseractError(1, "boom"),
            OCRExecutionError,
            "Tesseract failed",
        ),
        (
            subprocess.TimeoutExpired(cmd="tesseract", timeout=5),
            OCRExecutionError,
            "timed out",
        ),
        (OSError("cannot execute"), OCRUnavailableError, "Could not execute"),
    ]
    for error, expected_type, message in cases:
        monkeypatch.setattr(
            ocr_reader_module.pytesseract,
            "image_to_data",
            raise_error(error),
        )
        with pytest.raises(expected_type, match=message):
            reader.read(image)


def test_read_rejects_unexpected_tesseract_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _fake_reader(tmp_path)
    image = np.zeros((10, 10), dtype=np.uint8)
    monkeypatch.setattr(ocr_reader_module, "preprocess_for_ocr", lambda img: img)
    monkeypatch.setattr(
        ocr_reader_module.pytesseract,
        "image_to_data",
        lambda *_args, **_kwargs: ["not", "a", "mapping"],
    )

    with pytest.raises(OCRExecutionError, match="unexpected result type"):
        reader.read(image)


# ---------------------------------------------------------------------------
# Real Tesseract integration (skipped automatically when unavailable)
# ---------------------------------------------------------------------------


def test_real_tesseract_reports_version_and_languages(
    real_reader: OCRReader,
) -> None:
    version = real_reader.check_ready()
    assert version
    assert any(character.isdigit() for character in version)


@pytest.mark.parametrize(
    ("text", "image_kwargs"),
    [
        ("2.45x", {}),
        (
            "3.70x",
            {"background": (225, 232, 240), "foreground": (15, 15, 15)},
        ),
        (
            "10.50x",
            {
                "size": (300, 110),
                "font_size": 56,
                "background": (32, 16, 14),
                "foreground": (250, 220, 45),
                "noise_std": 3.0,
                "jpeg_quality": 85,
            },
        ),
    ],
)
def test_real_tesseract_reads_synthetic_multipliers(
    real_reader: OCRReader, text: str, image_kwargs: dict[str, Any]
) -> None:
    image = render_multiplier_image(text, **image_kwargs)

    reading = real_reader.read(image)

    assert reading.raw_text.replace(" ", "").replace("X", "x") == text
    assert reading.text == text
    assert reading.multiplier == pytest.approx(float(text[:-1]))
    assert reading.confidence >= real_reader.config.min_confidence
    assert reading.status is OCRStatus.ACCEPTED
    assert reading.accepted is True


def test_real_tesseract_reads_already_preprocessed_image(
    real_reader: OCRReader,
) -> None:
    image = render_multiplier_image("6.25x", background=(20, 40, 70))
    processed = preprocess_for_ocr(image)

    reading = real_reader.read(processed, preprocess=False)

    assert reading.accepted is True
    assert reading.multiplier == pytest.approx(6.25)


def test_real_tesseract_low_confidence_threshold_rejects_reading(
    real_tesseract_command: Path,
) -> None:
    reader = OCRReader(
        OCRConfig(
            tesseract_cmd=str(real_tesseract_command),
            min_confidence=1.0,
        )
    )
    image = render_multiplier_image("2.45x")

    reading = reader.read(image)

    assert reading.status is OCRStatus.LOW_CONFIDENCE
    assert reading.accepted is False
    assert reading.multiplier == pytest.approx(2.45)


def test_real_tesseract_blank_image_is_not_accepted(real_reader: OCRReader) -> None:
    image = render_multiplier_image("", background=(15, 25, 45), size=(320, 120))

    reading = real_reader.read(image)

    assert reading.accepted is False
    assert reading.multiplier is None
    assert reading.status in {OCRStatus.NO_TEXT, OCRStatus.INVALID_FORMAT}


def test_real_tesseract_missing_language_is_reported(
    real_tesseract_command: Path,
) -> None:
    reader = OCRReader(
        OCRConfig(tesseract_cmd=str(real_tesseract_command), language="zzz_missing")
    )
    try:
        reader.check_ready()
    except OCRUnavailableError as exc:
        assert "zzz_missing" in str(exc)
    else:  # pragma: no cover - only when the odd language actually exists
        pytest.skip("The synthetic missing language unexpectedly exists.")


@pytest.mark.parametrize("text", ["1.00x", "2.00x", "3.00x", "100.00x"])
def test_second_opinion_recovers_low_confidence_values(
    real_reader: OCRReader, text: str
) -> None:
    image = render_multiplier_image(text, font_size=85)
    reading = real_reader.second_opinion(real_reader.read(image), image)
    assert (reading.accepted, reading.text) == (True, text)


@pytest.mark.parametrize(
    ("first", "second", "accepted"),
    [
        (("2.00x", 0.1), ("2.00x", 0.2), True),
        (("2.80x", 0.1), ("2.00x", 0.9), False),
        (("junk", 0.9), ("2.00x", 0.9), True),
        (("junk", 0.9), ("2.00x", 0.2), False),
        (("2.00x", 0.1), ("junk", 0.9), False),
    ],
)
def test_second_opinion_rules(
    monkeypatch: pytest.MonkeyPatch,
    first: tuple[str, float],
    second: tuple[str, float],
    accepted: bool,
) -> None:
    reader = object.__new__(OCRReader)
    monkeypatch.setattr(
        reader, "read", lambda _image, **_kw: reading_from_words([second], 0.65), raising=False
    )
    image = np.full((60, 120), 255, dtype=np.uint8)
    image[20:40, 30:90] = 0
    result = reader.second_opinion(reading_from_words([first], 0.65), image)
    assert result.accepted is accepted
