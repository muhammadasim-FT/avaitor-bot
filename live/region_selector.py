"""Drag a rectangle over a snapshot of the game window."""

from __future__ import annotations

import time
import tkinter as tk
from collections.abc import Callable

from PIL import Image, ImageTk

from capture.screen_reader import ScreenReader
from live.window import (
    WindowProvider,
    WindowRegion,
    WindowUnavailable,
    capture_config_for,
)


def select_region(
    provider: WindowProvider,
    title: str,
    *,
    delay: float = 4.0,
    output: Callable[[str], None] = print,
) -> WindowRegion | None:
    """Return the region the user drags, or ``None`` if they press Escape."""
    output(f"Bring the game window to the front. Capturing in {delay:.0f} seconds...")
    time.sleep(delay)
    window = provider.find(title)
    if window is None:
        raise WindowUnavailable(f"No Chrome window titled like {title!r}.")
    whole = WindowRegion(
        0, 0, window.width, window.height, window.width, window.height, title
    )
    with ScreenReader() as screen:
        config = capture_config_for(provider, whole, screen.list_monitors())
        image = screen.capture(config).image

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry(f"{window.width}x{window.height}+{window.left}+{window.top}")
    photo = ImageTk.PhotoImage(Image.fromarray(image[:, :, ::-1]), master=root)
    canvas = tk.Canvas(root, highlightthickness=0, cursor="crosshair")
    canvas.pack(fill="both", expand=True)
    canvas.create_image(0, 0, image=photo, anchor="nw")
    canvas.create_text(
        10, 10, anchor="nw", fill="red", font=("Segoe UI", 14, "bold"),
        text="Drag around the live multiplier only. Esc cancels.",
    )
    start: list[int] = []
    result: list[WindowRegion] = []
    box = canvas.create_rectangle(0, 0, 0, 0, outline="red", width=2)

    def clamp(x: int, y: int) -> tuple[int, int]:
        return min(max(x, 0), window.width), min(max(y, 0), window.height)

    def press(event: tk.Event) -> None:
        start[:] = clamp(event.x, event.y)

    def drag(event: tk.Event) -> None:
        if start:
            canvas.coords(box, *start, *clamp(event.x, event.y))

    def release(event: tk.Event) -> None:
        if not start:
            return
        x, y = clamp(event.x, event.y)
        left, top = min(start[0], x), min(start[1], y)
        width, height = abs(x - start[0]), abs(y - start[1])
        if width < 20 or height < 10:
            return
        result.append(
            WindowRegion(
                left, top, width, height, window.width, window.height, title
            )
        )
        root.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    root.bind("<Escape>", lambda _: root.destroy())
    root.focus_force()
    root.mainloop()
    return result[0] if result else None
