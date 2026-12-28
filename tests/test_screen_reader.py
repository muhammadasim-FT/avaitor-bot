from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar, Self

import numpy as np
import pytest
from mss.exception import ScreenShotError
from mss.screenshot import ScreenShot

import capture.screen_reader as screen_reader_module
from capture.screen_reader import (
    CapturedFrame,
    ScreenCaptureError,
    ScreenReader,
    capture_screen,
)
from config import CaptureConfig, ScreenRegion


def _raw_monitors() -> list[dict[str, int]]:
    return [
        {"left": -1920, "top": 0, "width": 3286, "height": 1080},
        {"left": 0, "top": 0, "width": 1366, "height": 768, "is_primary": 1},
        {"left": -1920, "top": 0, "width": 1920, "height": 1080},
    ]


class FakeSct:
    def __init__(self, monitors: Any | None = None) -> None:
        self._monitors = _raw_monitors() if monitors is None else monitors
        self.grab_calls: list[dict[str, int]] = []
        self.closed = 0
        self.grab_error: Exception | None = None
        self.monitors_error: Exception | None = None
        self.shot_override: Any = None
        self.close_error: Exception | None = None

    @property
    def monitors(self) -> Any:
        if self.monitors_error is not None:
            raise self.monitors_error
        return self._monitors

    def grab(self, region: dict[str, int]) -> Any:
        self.grab_calls.append(dict(region))
        if self.grab_error is not None:
            raise self.grab_error
        if self.shot_override is not None:
            return self.shot_override
        width = region["width"]
        height = region["height"]
        # BGRA: B=10, G=20, R=30, A=255 for every pixel.
        return ScreenShot(bytearray([10, 20, 30, 255]) * (width * height), region)

    def close(self) -> None:
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


@pytest.fixture
def fake_sct() -> FakeSct:
    return FakeSct()


def test_reader_enumerates_physical_monitors(fake_sct: FakeSct) -> None:
    with ScreenReader(lambda: fake_sct) as reader:
        monitors = reader.list_monitors()

    assert [m.number for m in monitors] == [1, 2]
    assert monitors[0].is_primary is True
    assert fake_sct.closed == 1


def test_reader_captures_whole_primary_monitor_as_bgr(fake_sct: FakeSct) -> None:
    before = datetime.now(UTC)
    with ScreenReader(lambda: fake_sct) as reader:
        frame = reader.capture(CaptureConfig())
    after = datetime.now(UTC)

    assert isinstance(frame, CapturedFrame)
    assert frame.image.shape == (768, 1366, 3)
    assert frame.image.dtype == np.uint8
    assert frame.image.flags.c_contiguous
    assert tuple(frame.image[0, 0]) == (10, 20, 30)
    assert (frame.width, frame.height) == (1366, 768)
    assert frame.monitor.number == 1
    assert frame.area.as_mss_region() == {
        "left": 0,
        "top": 0,
        "width": 1366,
        "height": 768,
    }
    assert frame.captured_at.tzinfo is UTC
    assert before <= frame.captured_at <= after
    assert fake_sct.grab_calls == [{"left": 0, "top": 0, "width": 1366, "height": 768}]


def test_reader_offsets_region_relative_to_selected_monitor(fake_sct: FakeSct) -> None:
    config = CaptureConfig(
        monitor=2,
        region=ScreenRegion(left=100, top=50, width=400, height=200),
    )
    with ScreenReader(lambda: fake_sct) as reader:
        frame = reader.capture(config)

    assert frame.image.shape == (200, 400, 3)
    assert frame.monitor.number == 2
    assert frame.monitor.left == -1920
    assert frame.area.as_mss_region() == {
        "left": -1820,
        "top": 50,
        "width": 400,
        "height": 200,
    }
    assert fake_sct.grab_calls == [
        {"left": -1820, "top": 50, "width": 400, "height": 200}
    ]


def test_reader_opens_lazily_and_reuses_handle(fake_sct: FakeSct) -> None:
    calls = 0

    def factory() -> FakeSct:
        nonlocal calls
        calls += 1
        return fake_sct

    reader = ScreenReader(factory)
    assert calls == 0
    reader.list_monitors()
    reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 20, 10)))
    reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 30, 15)))
    assert calls == 1
    assert fake_sct.closed == 0

    reader.close()
    reader.close()
    assert calls == 1
    assert fake_sct.closed == 1


def test_reader_ignores_close_errors(fake_sct: FakeSct) -> None:
    fake_sct.close_error = OSError("close failed")
    with ScreenReader(lambda: fake_sct) as reader:
        reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 10, 10)))
    assert fake_sct.closed == 1


def test_reader_wraps_capture_init_failure() -> None:
    def failing_factory() -> Any:
        raise ScreenShotError("no display")

    reader = ScreenReader(failing_factory)
    with pytest.raises(ScreenCaptureError, match="Could not initialise") as excinfo:
        reader.list_monitors()
    assert isinstance(excinfo.value.__cause__, ScreenShotError)


def test_reader_wraps_monitor_enumeration_failure(fake_sct: FakeSct) -> None:
    error = OSError("desktop unavailable")
    fake_sct.monitors_error = error

    reader = ScreenReader(lambda: fake_sct)
    with pytest.raises(ScreenCaptureError, match="enumerate monitors") as excinfo:
        reader.list_monitors()
    assert excinfo.value.__cause__ is error


def test_reader_wraps_grab_failure(fake_sct: FakeSct) -> None:
    fake_sct.grab_error = ScreenShotError("grab failed")
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="Screen capture failed"),
    ):
        reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 10, 10)))


def test_reader_rejects_missing_monitor_before_grabbing(fake_sct: FakeSct) -> None:
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="Monitor 3"),
    ):
        reader.capture(CaptureConfig(monitor=3))
    assert fake_sct.grab_calls == []


def test_reader_rejects_region_outside_monitor(fake_sct: FakeSct) -> None:
    config = CaptureConfig(region=ScreenRegion(left=1300, top=0, width=100, height=10))
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="exceeds"),
    ):
        reader.capture(config)
    assert fake_sct.grab_calls == []


def test_reader_rejects_non_capture_config(fake_sct: FakeSct) -> None:
    calls = 0

    def factory() -> FakeSct:
        nonlocal calls
        calls += 1
        return fake_sct

    reader = ScreenReader(factory)
    with pytest.raises(TypeError, match="CaptureConfig"):
        reader.capture("bad")  # type: ignore[arg-type]
    assert calls == 0


def test_reader_rejects_unexpected_image_shape(fake_sct: FakeSct) -> None:
    # FakeSct returns a valid 4-channel screenshot with the wrong dimensions.
    fake_sct.shot_override = ScreenShot(
        bytearray(4 * 5 * 5), {"left": 0, "top": 0, "width": 5, "height": 5}
    )
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="unexpected image shape"),
    ):
        reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 10, 10)))


def test_reader_rejects_non_three_dimensional_image(fake_sct: FakeSct) -> None:
    class FlatShot:
        __array_interface__: ClassVar[dict[str, object]] = {
            "version": 3,
            "shape": (10, 10),
            "typestr": "|u1",
            "data": bytes(100),
        }

    fake_sct.shot_override = FlatShot()
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="unexpected image shape"),
    ):
        reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 10, 10)))


def test_reader_rejects_unreadable_image(fake_sct: FakeSct) -> None:
    class BadShot:
        __array_interface__ = "broken"

    fake_sct.shot_override = BadShot()
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="unreadable image"),
    ):
        reader.capture(CaptureConfig(region=ScreenRegion(0, 0, 10, 10)))


def test_reader_rejects_malformed_monitor_data() -> None:
    fake_sct = FakeSct(monitors=[{"left": 0, "top": 0, "width": 100, "height": 100}])
    with (
        ScreenReader(lambda: fake_sct) as reader,
        pytest.raises(ScreenCaptureError, match="no physical monitors"),
    ):
        reader.list_monitors()


def test_capture_screen_helper_opens_and_closes_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    sentinel = object()

    class FakeReader:
        def __init__(self) -> None:
            events.append("init")

        def __enter__(self) -> Self:
            events.append("enter")
            return self

        def __exit__(self, *_: object) -> None:
            events.append("exit")

        def capture(self, config: CaptureConfig) -> object:
            events.append(f"capture:{config.monitor}")
            return sentinel

    monkeypatch.setattr(screen_reader_module, "ScreenReader", FakeReader)
    result = capture_screen(CaptureConfig(monitor=2))

    assert result is sentinel
    assert events == ["init", "enter", "capture:2", "exit"]
