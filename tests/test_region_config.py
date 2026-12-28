from __future__ import annotations

import pytest

from capture.region_config import (
    CaptureArea,
    MonitorInfo,
    RegionConfigError,
    monitors_from_mss,
    resolve_capture_area,
    select_monitor,
)
from config import ScreenRegion


def _raw_monitors() -> list[dict[str, object]]:
    return [
        {"left": -1920, "top": 0, "width": 3286, "height": 1080},
        {
            "left": 0,
            "top": 0,
            "width": 1366,
            "height": 768,
            "is_primary": True,
            "name": "Primary",
        },
        {"left": -1920, "top": 0, "width": 1920, "height": 1080},
    ]


def test_monitors_from_mss_skips_virtual_desktop_and_numbers_physical_monitors() -> (
    None
):
    monitors = monitors_from_mss(_raw_monitors())

    assert [m.number for m in monitors] == [1, 2]
    assert monitors[0] == MonitorInfo(
        number=1,
        left=0,
        top=0,
        width=1366,
        height=768,
        is_primary=True,
        name="Primary",
    )
    assert monitors[1] == MonitorInfo(
        number=2, left=-1920, top=0, width=1920, height=1080
    )
    assert monitors[0].right == 1366
    assert monitors[0].bottom == 768
    assert monitors[1].left == -1920


def test_monitor_and_capture_area_serialise_for_mss() -> None:
    monitor = MonitorInfo(number=2, left=-1920, top=40, width=1920, height=1080)
    assert monitor.as_mss_region() == {
        "left": -1920,
        "top": 40,
        "width": 1920,
        "height": 1080,
    }
    area = CaptureArea(left=-1800, top=100, width=400, height=200)
    assert area.as_mss_region() == {
        "left": -1800,
        "top": 100,
        "width": 400,
        "height": 200,
    }
    assert (area.right, area.bottom) == (-1400, 300)


@pytest.mark.parametrize(
    "raw",
    [
        [],
        [{"left": 0, "top": 0, "width": 100, "height": 100}],
    ],
)
def test_monitors_from_mss_rejects_empty_lists(raw: list[dict[str, object]]) -> None:
    with pytest.raises(RegionConfigError):
        monitors_from_mss(raw)


@pytest.mark.parametrize("missing_key", ["left", "top", "width", "height"])
def test_monitors_from_mss_rejects_missing_fields(missing_key: str) -> None:
    monitor: dict[str, object] = {
        "left": 0,
        "top": 0,
        "width": 100,
        "height": 100,
    }
    del monitor[missing_key]
    with pytest.raises(RegionConfigError, match=missing_key):
        monitors_from_mss([{}, monitor])


@pytest.mark.parametrize("bad_value", ["0", 10.5, None, True])
def test_monitors_from_mss_rejects_non_integer_fields(bad_value: object) -> None:
    monitor: dict[str, object] = {
        "left": 0,
        "top": 0,
        "width": bad_value,
        "height": 100,
    }
    with pytest.raises(RegionConfigError, match="width"):
        monitors_from_mss([{}, monitor])


def test_monitors_from_mss_rejects_non_mapping_entry() -> None:
    with pytest.raises(RegionConfigError, match="mapping"):
        monitors_from_mss([{}, "not-a-monitor"])  # type: ignore[list-item]


def test_monitors_from_mss_handles_unknown_name() -> None:
    monitors = monitors_from_mss(
        [{}, {"left": 0, "top": 0, "width": 100, "height": 50, "name": None}]
    )
    assert monitors[0].name == ""
    assert monitors[0].is_primary is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"number": 0, "left": 0, "top": 0, "width": 10, "height": 10},
        {"number": True, "left": 0, "top": 0, "width": 10, "height": 10},
        {"number": 1, "left": 0, "top": 0, "width": 0, "height": 10},
        {"number": 1, "left": 0, "top": 0, "width": 10, "height": -1},
        {"number": 1, "left": 0, "top": 0, "width": False, "height": 10},
    ],
)
def test_monitor_info_rejects_invalid_dimensions(kwargs: dict[str, object]) -> None:
    with pytest.raises(RegionConfigError):
        MonitorInfo(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("width,height", [(0, 10), (10, 0), (-5, 10), (10, -5)])
def test_capture_area_rejects_invalid_size(width: int, height: int) -> None:
    with pytest.raises(RegionConfigError):
        CaptureArea(left=0, top=0, width=width, height=height)


def test_select_monitor_returns_requested_monitor() -> None:
    monitors = monitors_from_mss(_raw_monitors())

    assert select_monitor(monitors, 1).width == 1366
    assert select_monitor(monitors, 2).left == -1920


@pytest.mark.parametrize("number", [0, -1, 3, True, "1"])
def test_select_monitor_rejects_invalid_or_missing_number(number: object) -> None:
    monitors = monitors_from_mss(_raw_monitors())
    with pytest.raises(RegionConfigError):
        select_monitor(monitors, number)  # type: ignore[arg-type]


def test_select_monitor_rejects_empty_sequence() -> None:
    with pytest.raises(RegionConfigError, match="No monitors"):
        select_monitor([], 1)


def test_select_monitor_detects_out_of_order_numbers() -> None:
    monitors = [
        MonitorInfo(number=2, left=0, top=0, width=100, height=100),
        MonitorInfo(number=1, left=0, top=0, width=100, height=100),
    ]
    with pytest.raises(RegionConfigError, match="MSS order"):
        select_monitor(monitors, 1)


def test_resolve_capture_area_without_region_uses_whole_monitor() -> None:
    monitor = MonitorInfo(number=2, left=-1920, top=40, width=1920, height=1080)

    area = resolve_capture_area(monitor, None)

    assert area == CaptureArea(left=-1920, top=40, width=1920, height=1080)


def test_resolve_capture_area_offsets_region_into_virtual_screen() -> None:
    monitor = MonitorInfo(number=2, left=-1920, top=40, width=1920, height=1080)
    region = ScreenRegion(left=100, top=50, width=400, height=200)

    area = resolve_capture_area(monitor, region)

    assert area == CaptureArea(left=-1820, top=90, width=400, height=200)


def test_resolve_capture_area_allows_region_flush_with_monitor_edges() -> None:
    monitor = MonitorInfo(number=1, left=0, top=0, width=1366, height=768)
    region = ScreenRegion(left=1000, top=700, width=366, height=68)

    area = resolve_capture_area(monitor, region)

    assert area.right == 1366
    assert area.bottom == 768


@pytest.mark.parametrize(
    "region",
    [
        ScreenRegion(left=1000, top=0, width=367, height=10),
        ScreenRegion(left=0, top=700, width=10, height=69),
    ],
)
def test_resolve_capture_area_rejects_region_outside_monitor(
    region: ScreenRegion,
) -> None:
    monitor = MonitorInfo(number=1, left=0, top=0, width=1366, height=768)
    with pytest.raises(RegionConfigError, match="exceeds"):
        resolve_capture_area(monitor, region)


def test_resolve_capture_area_rejects_wrong_region_type() -> None:
    monitor = MonitorInfo(number=1, left=0, top=0, width=1366, height=768)
    with pytest.raises(TypeError, match="ScreenRegion"):
        resolve_capture_area(monitor, "bad")  # type: ignore[arg-type]
