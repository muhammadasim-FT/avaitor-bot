"""Find the Chrome window showing the game and capture a region inside it.

The region is stored relative to the window's client area, so moving the window
is harmless. Resizing it invalidates the region, and while the window is
minimised, covered or resized no pixels are read.
"""

from __future__ import annotations

import ctypes
import json
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from capture.region_config import MonitorInfo
from config import CaptureConfig, ScreenRegion

CHROME_WINDOW_CLASS = "Chrome_WidgetWin_1"
DEFAULT_TITLE = "aviator"
_GA_ROOT = 2


class WindowUnavailable(RuntimeError):
    """The game window cannot be read safely right now."""


@dataclass(frozen=True, slots=True)
class Window:
    """A window's client area in physical screen pixels."""

    handle: int
    title: str
    left: int
    top: int
    width: int
    height: int
    minimized: bool = False


@dataclass(frozen=True, slots=True)
class WindowRegion:
    """A crop inside the client area of a window of a known size."""

    left: int
    top: int
    width: int
    height: int
    window_width: int
    window_height: int
    title: str = DEFAULT_TITLE

    def __post_init__(self) -> None:
        if (
            self.left < 0
            or self.top < 0
            or self.width <= 0
            or self.height <= 0
            or self.left + self.width > self.window_width
            or self.top + self.height > self.window_height
        ):
            raise ValueError("Region must lie inside the window.")


class WindowProvider(Protocol):
    def find(self, title: str) -> Window | None: ...

    def is_visible_at(self, window: Window, x: int, y: int) -> bool: ...


class LockedWindow:
    """Stick to the first window found, so no other window is ever read.

    Switching to another tab changes that window's title, so it stops matching
    and nothing is read until the game tab is shown again.
    """

    def __init__(self, provider: WindowProvider) -> None:
        self.provider = provider
        self.handle: int | None = None

    def find(self, title: str) -> Window | None:
        window = self.provider.find(title)
        if window is None:
            return None
        if self.handle is None:
            self.handle = window.handle
        return window if window.handle == self.handle else None

    def is_visible_at(self, window: Window, x: int, y: int) -> bool:
        return self.provider.is_visible_at(window, x, y)


def save_region(path: Path, region: WindowRegion) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(region), indent=2), encoding="utf-8")


def load_region(path: Path) -> WindowRegion:
    try:
        return WindowRegion(**json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise WindowUnavailable(
            "No game region saved. Run: main.py --select-region"
        ) from None
    except (TypeError, ValueError) as exc:
        raise WindowUnavailable(f"Saved region {path} is invalid: {exc}") from exc


def capture_config_for(
    provider: WindowProvider,
    region: WindowRegion,
    monitors: tuple[MonitorInfo, ...],
) -> CaptureConfig:
    """Turn the window-relative region into a capture configuration.

    Raises:
        WindowUnavailable: If the window is missing, minimised, resized,
            covered at the region, or the region is not on one monitor.
    """
    window = provider.find(region.title)
    if window is None:
        raise WindowUnavailable(f"No Chrome window titled like {region.title!r}.")
    if window.minimized:
        raise WindowUnavailable("The game window is minimised.")
    if (window.width, window.height) != (region.window_width, region.window_height):
        raise WindowUnavailable(
            "The game window was resized; restore it or run --select-region again."
        )
    left = window.left + region.left
    top = window.top + region.top
    right, bottom = left + region.width - 1, top + region.height - 1
    for x, y in ((left, top), (right, bottom), ((left + right) // 2, (top + bottom) // 2)):
        if not provider.is_visible_at(window, x, y):
            raise WindowUnavailable("The game region is covered by another window.")
    for monitor in monitors:
        if (
            monitor.left <= left
            and monitor.top <= top
            and right < monitor.right
            and bottom < monitor.bottom
        ):
            return CaptureConfig(
                monitor=monitor.number,
                region=ScreenRegion(
                    left - monitor.left, top - monitor.top, region.width, region.height
                ),
            )
    raise WindowUnavailable("The game region is not fully on one monitor.")


def enable_dpi_awareness() -> None:
    """Make window coordinates physical pixels, matching screen capture."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass


class Win32Windows:
    """Window lookup through the Windows API."""

    def __init__(self, window_class: str | None = CHROME_WINDOW_CLASS) -> None:
        enable_dpi_awareness()
        self.window_class = window_class
        self._user32 = ctypes.WinDLL("user32")
        self._user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self._user32.WindowFromPoint.restype = wintypes.HWND
        self._user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self._user32.GetAncestor.restype = wintypes.HWND

    def find(self, title: str) -> Window | None:
        """Return the front-most window whose title contains ``title``.

        A window that is not minimised wins over a minimised one.
        """
        user32 = self._user32
        wanted = title.lower()
        found: list[Window] = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def visit(handle: int, _: int) -> bool:
            if not user32.IsWindowVisible(wintypes.HWND(handle)):
                return True
            buffer = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(wintypes.HWND(handle), buffer, 512)
            if wanted not in buffer.value.lower():
                return True
            if self.window_class is not None:
                name = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(wintypes.HWND(handle), name, 256)
                if name.value != self.window_class:
                    return True
            rect, origin = wintypes.RECT(), wintypes.POINT()
            user32.GetClientRect(wintypes.HWND(handle), ctypes.byref(rect))
            user32.ClientToScreen(wintypes.HWND(handle), ctypes.byref(origin))
            found.append(
                Window(
                    handle=handle,
                    title=buffer.value,
                    left=origin.x,
                    top=origin.y,
                    width=rect.right,
                    height=rect.bottom,
                    minimized=bool(user32.IsIconic(wintypes.HWND(handle))),
                )
            )
            return True

        user32.EnumWindows(callback_type(visit), 0)
        return next((w for w in found if not w.minimized), found[0] if found else None)

    def is_visible_at(self, window: Window, x: int, y: int) -> bool:
        hit = self._user32.WindowFromPoint(wintypes.POINT(x, y))
        return bool(hit) and self._user32.GetAncestor(hit, _GA_ROOT) == window.handle
