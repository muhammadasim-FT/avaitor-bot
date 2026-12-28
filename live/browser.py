"""Open the game in the user's own Google Chrome.

Chrome is only launched with the address. Nothing drives the page: signing in,
choosing demo mode and starting the game are left to the user.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit


class BrowserError(RuntimeError):
    """Chrome could not be started."""


def find_chrome() -> Path:
    on_path = shutil.which("chrome")
    if on_path:
        return Path(on_path)
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        root = os.environ.get(variable)
        if root:
            candidate = Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe"
            if candidate.is_file():
                return candidate
    raise BrowserError("Google Chrome was not found.")


def open_in_chrome(
    url: str, *, launch: Callable[[list[str]], object] = subprocess.Popen
) -> None:
    """Open ``url`` in a new Chrome window."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise BrowserError(f"Not a web address: {url!r}")
    try:
        launch([str(find_chrome()), "--new-window", url])
    except OSError as exc:
        raise BrowserError(f"Could not start Chrome: {exc}") from exc
