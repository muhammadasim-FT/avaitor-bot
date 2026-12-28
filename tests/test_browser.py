from __future__ import annotations

from pathlib import Path

import pytest

import live.browser
from live.browser import BrowserError, open_in_chrome


def test_opens_address_in_a_new_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live.browser, "find_chrome", lambda: Path("chrome.exe"))
    commands: list[list[str]] = []
    open_in_chrome("https://example.com/game", launch=commands.append)
    assert commands == [["chrome.exe", "--new-window", "https://example.com/game"]]


@pytest.mark.parametrize("url", ["--headless", "file:///C:/x", "https://", "game"])
def test_rejects_anything_but_web_addresses(url: str) -> None:
    with pytest.raises(BrowserError):
        open_in_chrome(url, launch=lambda _: pytest.fail("launched"))


def test_launch_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live.browser, "find_chrome", lambda: Path("chrome.exe"))

    def broken(_: list[str]) -> None:
        raise OSError("denied")

    with pytest.raises(BrowserError, match="denied"):
        open_in_chrome("https://example.com", launch=broken)
