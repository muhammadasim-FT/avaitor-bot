from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from mss.screenshot import ScreenShot

import capture.probe as probe_module
from capture.image_processor import ImageProcessingError
from capture.ocr_reader import (
    OCRReader,
    OCRReading,
    OCRStatus,
    OCRUnavailableError,
)
from capture.probe import ProbeResult, format_probe_result, run_ocr_probe, save_image
from capture.region_config import CaptureArea, MonitorInfo
from capture.screen_reader import CapturedFrame, ScreenCaptureError, ScreenReader
from config import AppConfig, load_config
from tests.image_factory import render_multiplier_image

FIXED_TIME = datetime(2026, 1, 2, 12, 0, 0, 123456, tzinfo=UTC)


def _config(**environment: str) -> AppConfig:
    return load_config(environ=dict(environment))


def _frame(
    *,
    monitor: MonitorInfo | None = None,
    area: CaptureArea | None = None,
    image: np.ndarray | None = None,
) -> CapturedFrame:
    return CapturedFrame(
        image=np.zeros((180, 480, 3), dtype=np.uint8) if image is None else image,
        captured_at=FIXED_TIME,
        monitor=monitor or MonitorInfo(1, 0, 0, 1366, 768, True, "Primary"),
        area=area or CaptureArea(100, 60, 480, 180),
    )


def _accepted_reading() -> OCRReading:
    return OCRReading(
        raw_text="2.45x",
        text="2.45x",
        confidence=0.9,
        multiplier=2.45,
        status=OCRStatus.ACCEPTED,
    )


class FakeScreenReader:
    def __init__(self, frame: CapturedFrame) -> None:
        self.frame = frame
        self.capture_calls: list[Any] = []
        self.close_calls = 0
        self.capture_error: Exception | None = None

    def capture(self, capture_config: Any) -> CapturedFrame:
        self.capture_calls.append(capture_config)
        if self.capture_error is not None:
            raise self.capture_error
        return self.frame

    def close(self) -> None:
        self.close_calls += 1


class FakeOCRReader:
    def __init__(
        self,
        reading: OCRReading | None = None,
        *,
        ready_error: Exception | None = None,
        events: list[str] | None = None,
    ) -> None:
        self.reading = reading or _accepted_reading()
        self.ready_error = ready_error
        self.events = events if events is not None else []
        self.ready_calls = 0
        self.read_calls: list[tuple[np.ndarray, bool]] = []

    def check_ready(self) -> str:
        self.events.append("check_ready")
        self.ready_calls += 1
        if self.ready_error is not None:
            raise self.ready_error
        return "test-version"

    def second_opinion(self, first: OCRReading, image: np.ndarray) -> OCRReading:
        return first

    def read(self, image: np.ndarray, *, preprocess: bool = True) -> OCRReading:
        self.events.append("read")
        self.read_calls.append((image, preprocess))
        return self.reading


def test_run_ocr_probe_orchestrates_injected_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    frame = _frame()
    processed = np.full((20, 30), 255, dtype=np.uint8)
    reading = _accepted_reading()

    class RecordingScreenReader(FakeScreenReader):
        def capture(self, capture_config: Any) -> CapturedFrame:
            events.append("capture")
            return super().capture(capture_config)

    class RecordingOCRReader(FakeOCRReader):
        def check_ready(self) -> str:
            result = super().check_ready()
            events.append("ready_done")
            return result

        def read(self, image: np.ndarray, *, preprocess: bool = True) -> OCRReading:
            result = super().read(image, preprocess=preprocess)
            events.append("read_done")
            return result

    screen = RecordingScreenReader(frame)
    ocr = RecordingOCRReader(reading, events=events)

    def fake_preprocess(image: np.ndarray) -> np.ndarray:
        events.append("preprocess")
        assert image is frame.image
        return processed

    monkeypatch.setattr(probe_module, "preprocess_for_ocr", fake_preprocess)
    config = _config(
        AVIATOR_CAPTURE_MONITOR="2",
        AVIATOR_REGION_LEFT="100",
        AVIATOR_REGION_TOP="50",
        AVIATOR_REGION_WIDTH="400",
        AVIATOR_REGION_HEIGHT="200",
    )

    result = run_ocr_probe(config, screen_reader=screen, ocr_reader=ocr)  # type: ignore[arg-type]

    assert events == [
        "check_ready",
        "ready_done",
        "capture",
        "preprocess",
        "read",
        "read_done",
    ]
    assert ocr.ready_calls == 1
    assert screen.capture_calls == [config.capture]
    assert screen.close_calls == 0
    assert ocr.read_calls == [(processed, False)]
    assert result.frame is frame
    assert result.processed_image is processed
    assert result.reading is reading
    assert result.capture_seconds >= 0.0
    assert result.ocr_seconds >= 0.0


def test_run_ocr_probe_owns_and_closes_default_screen_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _frame()
    created: list[FakeScreenReader] = []

    class FactoryScreenReader(FakeScreenReader):
        def __init__(self) -> None:
            super().__init__(frame)
            created.append(self)

    monkeypatch.setattr(probe_module, "ScreenReader", FactoryScreenReader)
    ocr = FakeOCRReader()

    result = run_ocr_probe(_config(), ocr_reader=ocr)  # type: ignore[arg-type]

    assert len(created) == 1
    assert created[0].capture_calls == [_config().capture]
    assert created[0].close_calls == 1
    assert result.reading.accepted is True


def test_run_ocr_probe_closes_owned_reader_when_capture_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakeScreenReader] = []

    class FailingScreenReader(FakeScreenReader):
        def __init__(self) -> None:
            super().__init__(_frame())
            self.capture_error = ScreenCaptureError("capture boom")
            created.append(self)

    monkeypatch.setattr(probe_module, "ScreenReader", FailingScreenReader)
    ocr = FakeOCRReader()

    with pytest.raises(ScreenCaptureError, match="capture boom"):
        run_ocr_probe(_config(), ocr_reader=ocr)  # type: ignore[arg-type]

    assert len(created) == 1
    assert created[0].close_calls == 1
    assert ocr.read_calls == []


def test_run_ocr_probe_checks_ready_before_capture() -> None:
    events: list[str] = []
    screen = FakeScreenReader(_frame())
    ocr = FakeOCRReader(ready_error=OCRUnavailableError("no tesseract"), events=events)

    with pytest.raises(OCRUnavailableError, match="no tesseract"):
        run_ocr_probe(_config(), screen_reader=screen, ocr_reader=ocr)  # type: ignore[arg-type]

    assert events == ["check_ready"]
    assert screen.capture_calls == []
    assert screen.close_calls == 0


def test_run_ocr_probe_constructs_default_ocr_reader_from_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: list[FakeOCRReader] = []

    class FactoryOCRReader(FakeOCRReader):
        def __init__(self, config: Any) -> None:
            super().__init__()
            self.config = config
            constructed.append(self)

    monkeypatch.setattr(probe_module, "OCRReader", FactoryOCRReader)
    config = _config(AVIATOR_OCR_MIN_CONFIDENCE="0.8")
    screen = FakeScreenReader(_frame())

    run_ocr_probe(config, screen_reader=screen)  # type: ignore[arg-type]

    assert len(constructed) == 1
    assert constructed[0].config == config.ocr
    assert constructed[0].ready_calls == 1
    assert len(constructed[0].read_calls) == 1


def test_run_ocr_probe_rejects_wrong_config_type() -> None:
    with pytest.raises(TypeError, match="AppConfig"):
        run_ocr_probe("not-a-config")  # type: ignore[arg-type]


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".jpeg", ".bmp", ".PNG"])
def test_save_image_supports_common_extensions(tmp_path: Path, suffix: str) -> None:
    image = np.zeros((12, 20, 3), dtype=np.uint8)
    image[:, :, 0] = 10
    image[:, :, 1] = 120
    image[:, :, 2] = 230
    destination = tmp_path / "nested" / "folder" / f"frame{suffix}"

    saved = save_image(destination, image)

    assert saved == destination
    assert destination.is_file()
    assert destination.stat().st_size > 0
    loaded = cv2.imread(str(destination), cv2.IMREAD_COLOR)
    assert loaded is not None
    assert loaded.shape == image.shape
    if suffix.lower() == ".png":
        assert np.array_equal(loaded, image)


def test_save_image_handles_grayscale_unicode_and_string_path(tmp_path: Path) -> None:
    image = np.full((12, 20), 255, dtype=np.uint8)
    image[4:8, 4:16] = 0
    destination = tmp_path / "café_测试" / "processed.png"

    saved = save_image(str(destination), image)

    assert isinstance(saved, Path)
    assert destination.is_file()
    encoded = np.frombuffer(destination.read_bytes(), dtype=np.uint8)
    loaded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    assert loaded is not None
    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)


@pytest.mark.parametrize("name", ["frame.gif", "frame", "frame.txt", ".png"])
def test_save_image_rejects_unsupported_extension(tmp_path: Path, name: str) -> None:
    destination = tmp_path / "nested" / name
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(ImageProcessingError, match="Unsupported image extension"):
        save_image(destination, image)

    assert not destination.exists()
    assert not destination.parent.exists()


@pytest.mark.parametrize(
    "image",
    [
        None,
        "not-an-image",
        np.array([], dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float32),
    ],
)
def test_save_image_rejects_invalid_images(tmp_path: Path, image: object) -> None:
    with pytest.raises(ImageProcessingError, match="non-empty uint8"):
        save_image(tmp_path / "frame.png", image)  # type: ignore[arg-type]


def test_save_image_reports_write_errors(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_bytes(b"file")
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(OSError):
        save_image(blocker / "frame.png", image)


def test_format_probe_result_for_accepted_reading() -> None:
    config = _config(
        AVIATOR_REGION_LEFT="100",
        AVIATOR_REGION_TOP="60",
        AVIATOR_REGION_WIDTH="480",
        AVIATOR_REGION_HEIGHT="180",
    )
    frame = _frame()
    result = ProbeResult(
        frame=frame,
        processed_image=np.zeros((10, 10), dtype=np.uint8),
        reading=_accepted_reading(),
        capture_seconds=0.0123,
        ocr_seconds=0.4567,
    )

    rendered = format_probe_result(result, config)

    assert rendered == (
        "OCR PROBE\n"
        "Captured (UTC): 2026-01-02T12:00:00.123456+00:00\n"
        "Monitor: 1 (primary) Primary (1366x768 at 0,0)\n"
        "Capture Area: left=100, top=60, width=480, height=180 (configured crop)\n"
        "Raw OCR: '2.45x'\n"
        "Normalized Text: '2.45x'\n"
        "Confidence: 0.900 (minimum 0.650)\n"
        "Multiplier: 2.45\n"
        "Status: ACCEPTED\n"
        "Timing: capture 0.012s, preprocess + OCR 0.457s"
    )


def test_format_probe_result_for_rejected_reading_and_full_monitor() -> None:
    config = _config()
    frame = _frame(
        monitor=MonitorInfo(2, -1920, 0, 1920, 1080),
        area=CaptureArea(-1920, 0, 1920, 1080),
    )
    reading = OCRReading(
        raw_text="2.45 x",
        text="2.45x",
        confidence=0.5,
        multiplier=2.45,
        status=OCRStatus.LOW_CONFIDENCE,
    )
    result = ProbeResult(
        frame=frame,
        processed_image=np.zeros((10, 10), dtype=np.uint8),
        reading=reading,
        capture_seconds=0.0,
        ocr_seconds=0.5,
    )

    rendered = format_probe_result(result, config)

    assert "Monitor: 2 (-1920,0)" not in rendered
    assert "Monitor: 2 (1920x1080 at -1920,0)" in rendered
    assert (
        "Capture Area: left=-1920, top=0, width=1920, height=1080 (full monitor)"
        in rendered
    )
    assert "Raw OCR: '2.45 x'" in rendered
    assert "Normalized Text: '2.45x'" in rendered
    assert "Confidence: 0.500 (minimum 0.650)" in rendered
    assert "Multiplier: 2.45" in rendered
    assert "Status: LOW CONFIDENCE" in rendered


def test_format_probe_result_for_no_text() -> None:
    reading = OCRReading(
        raw_text="",
        text="",
        confidence=0.0,
        multiplier=None,
        status=OCRStatus.NO_TEXT,
    )
    result = ProbeResult(
        frame=_frame(),
        processed_image=np.zeros((10, 10), dtype=np.uint8),
        reading=reading,
        capture_seconds=0.0,
        ocr_seconds=0.0,
    )

    rendered = format_probe_result(result, _config())

    assert "Raw OCR: <empty>" in rendered
    assert "Normalized Text: <empty>" in rendered
    assert "Multiplier: none" in rendered
    assert "Status: NO TEXT" in rendered


def test_real_capture_ocr_pipeline_with_synthetic_scene(real_reader: OCRReader) -> None:
    tile = render_multiplier_image(
        "2.45x", background=(14, 22, 48), foreground=(245, 245, 245)
    )
    region = {"left": 120, "top": 90, "width": 480, "height": 180}
    bgra = cv2.cvtColor(tile, cv2.COLOR_BGR2BGRA)
    shot = ScreenShot(bytearray(np.ascontiguousarray(bgra).tobytes()), region)

    class FakeSct:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 1366, "height": 768},
                {
                    "left": 0,
                    "top": 0,
                    "width": 1366,
                    "height": 768,
                    "is_primary": True,
                },
            ]
            self.grab_calls: list[dict[str, int]] = []
            self.closed = 0

        def grab(self, area: dict[str, int]) -> ScreenShot:
            self.grab_calls.append(dict(area))
            return shot

        def close(self) -> None:
            self.closed += 1

    fake_sct = FakeSct()
    config = _config(
        AVIATOR_REGION_LEFT="120",
        AVIATOR_REGION_TOP="90",
        AVIATOR_REGION_WIDTH="480",
        AVIATOR_REGION_HEIGHT="180",
        AVIATOR_TESSERACT_CMD=str(real_reader.executable),
    )

    with ScreenReader(lambda: fake_sct) as screen_reader:  # type: ignore[arg-type]
        result = run_ocr_probe(
            config, screen_reader=screen_reader, ocr_reader=real_reader
        )

    assert fake_sct.grab_calls == [region]
    assert fake_sct.closed == 1
    assert np.array_equal(result.frame.image, tile)
    assert result.frame.monitor.number == 1
    assert result.frame.area.as_mss_region() == region
    assert result.processed_image.dtype == np.uint8
    assert result.processed_image.ndim == 2
    assert result.reading.text == "2.45x"
    assert result.reading.multiplier == pytest.approx(2.45)
    assert result.reading.accepted is True
