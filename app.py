"""Desktop window for the bot: open the game, select the area, watch.

It runs on its own (double-click ``Aviator.bat``). It reads the screen and shows
statistics about past rounds. It places no bets.
"""

from __future__ import annotations

import json
import logging
import queue
import subprocess
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import scrolledtext
from typing import Any

from capture.ocr_reader import OCRReader
from config import BASE_DIR, AppConfig, load_config
from database.connection import Database
from engine.history import load_crash_history
from live.browser import open_in_chrome
from live.observation import run_observation
from live.window import Win32Windows, enable_dpi_awareness, load_region
from logging_config import setup_logging

GAME_URL = "https://pk.1xbet.com/en/slots/game/52358/aviator"


class Worker:
    """Run one observation session on a thread and post what happens."""

    def __init__(
        self,
        config: AppConfig,
        database: Database,
        messages: queue.Queue[tuple[str, Any]],
        *,
        run: Callable[..., Path] = run_observation,
    ) -> None:
        self.config = config
        self.database = database
        self.messages = messages
        self._run = run
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.simulate = True

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._work, name="observer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _work(self) -> None:
        try:
            region = load_region(self.config.database_path.parent / "region.json")
            ocr = OCRReader(self.config.ocr)
            ocr.check_ready()
            folder = self._run(
                self.config,
                self.database,
                Win32Windows(),
                region,
                ocr,
                output=lambda text: self.messages.put(("log", text)),
                on_sample=lambda sample: self.messages.put(("value", sample.value)),
                should_stop=self._stop.is_set,
                simulate=self.simulate,
            )
            self.messages.put(("log", f"Session saved to {folder}"))
        except Exception as exc:  # show any failure in the window
            logging.getLogger("aviator.app").error("observation_failed", exc_info=True)
            self.messages.put(("log", f"Stopped: {exc}"))
        self.messages.put(("stopped", None))


def estimate_lines(report: dict[str, Any]) -> list[str]:
    """Describe a saved report without presenting it as a forecast."""
    lines = [
        f"Research signal: {report.get('recommendation', 'none')}   "
        f"Data quality: {report.get('data_quality', 'unknown')}"
    ]
    for target in report.get("targets", []):
        p = target.get("estimated_probability")
        if p is None:
            continue
        low, high = target["confidence_interval"]
        lines.append(
            f"{target['target']:g}x reached in {p:.0%} of past rounds "
            f"({low:.0%}-{high:.0%}, {target['sample_size']} rounds)"
        )
    return lines


class App:
    def __init__(self, root: tk.Tk, config: AppConfig, database: Database) -> None:
        self.root = root
        self.config = config
        self.database = database
        self.messages: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker = Worker(config, database, self.messages)

        root.title("Round Observer")  # must not contain the game's title
        root.geometry("560x520")
        root.protocol("WM_DELETE_WINDOW", self.close)

        buttons = tk.Frame(root)
        buttons.pack(fill="x", padx=8, pady=8)
        for label, command in (
            ("1. Open game", self.open_game),
            ("2. Select area", self.select_area),
        ):
            tk.Button(buttons, text=label, command=command).pack(side="left", padx=4)
        self.start_button = tk.Button(buttons, text="3. Start", command=self.start)
        self.start_button.pack(side="left", padx=4)
        self.stop_button = tk.Button(
            buttons, text="Stop", command=self.worker.stop, state="disabled"
        )
        self.stop_button.pack(side="left", padx=4)

        self.simulate = tk.BooleanVar(root, value=True)
        tk.Checkbutton(
            root,
            text=f"Virtual betting (starting balance {config.strategy.virtual_balance:g})",
            variable=self.simulate,
        ).pack()
        self.value = tk.Label(root, text="--", font=("Consolas", 40, "bold"))
        self.value.pack()
        self.recent = tk.Label(root, wraplength=540)
        self.recent.pack(pady=4)
        self.estimates = tk.Label(root, justify="left", wraplength=540)
        self.estimates.pack(padx=8, pady=4)
        tk.Label(
            root,
            text="Past results do not predict the next round. No bets are placed.",
            fg="#a00000",
        ).pack()
        self.log = scrolledtext.ScrolledText(root, height=10, state="disabled")
        self.log.pack(fill="both", expand=True, padx=8, pady=8)
        self.refresh()
        self.poll()

    def write(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def open_game(self) -> None:
        try:
            open_in_chrome(GAME_URL)
            self.write("Opened Chrome. Sign in or choose demo mode yourself.")
        except Exception as exc:
            self.write(str(exc))

    def select_area(self) -> None:
        # A separate process: the selector needs its own window loop.
        self.write("Bring Chrome to the front. Drag around the multiplier only.")
        python = Path(sys.executable).with_name("python.exe")

        def run() -> None:
            done = subprocess.run(
                [str(python), str(BASE_DIR / "main.py"), "--select-region"],
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            lines = [
                line
                for line in (done.stdout + done.stderr).splitlines()
                if line and not line.startswith("{")
            ]
            self.messages.put(("log", lines[-1] if lines else "Selection finished."))

        threading.Thread(target=run, daemon=True).start()

    def start(self) -> None:
        self.worker.simulate = self.simulate.get()
        self.worker.start()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.write("Watching. Keep the game visible; keep this window off it.")

    def refresh(self) -> None:
        with self.database.connection() as conn:
            history = load_crash_history(conn)
        recent = "  ".join(f"{v:g}x" for v in history[-10:]) or "none yet"
        self.recent.configure(text=f"Rounds: {len(history)}   Latest: {recent}")
        try:
            report = json.loads(
                (self.config.database_path.parent / "report.json").read_text("utf-8")
            )
        except (OSError, ValueError):
            report = {}
        if report:
            self.estimates.configure(text="\n".join(estimate_lines(report)))
        self.root.after(2000, self.refresh)

    def poll(self) -> None:
        while not self.messages.empty():
            kind, payload = self.messages.get()
            if kind == "value":
                self.value.configure(text=f"{payload:.2f}x" if payload else "--")
            elif kind == "log":
                self.write(payload)
            else:
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
        self.root.after(100, self.poll)

    def close(self) -> None:
        self.worker.stop()
        self.worker.join(10)
        self.root.destroy()


def main() -> None:
    enable_dpi_awareness()
    config = load_config()
    setup_logging(config.log_level, config.log_file)
    database = Database(config.database_path)
    database.initialize()
    root = tk.Tk()
    App(root, config, database)
    root.mainloop()


if __name__ == "__main__":
    main()
