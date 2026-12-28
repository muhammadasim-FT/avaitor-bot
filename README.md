# Aviator Local Bot

A lightweight, local, **simulation-only** monitoring and decision-support project for the Aviator game. All seven planned phases are implemented.

> **Status:** the application reads a configured screen region, detects rounds, stores them in SQLite, estimates historical frequencies, and simulates bets and backtests. It never clicks, types, contacts a website, or places a real bet. It has **not** been verified against the real Aviator interface.

## Scope and honest limitations

- **Simulation only.** The code has a hard-coded `SIMULATION_ONLY = True` lock and no setting for live wagering. No real transactions, credentials, or website-security bypasses are implemented.
- **No prediction claims.** Aviator round results should be treated as independent random outcomes. Historical frequencies, rolling statistics, and backtests are descriptive statistical estimates, not evidence that the next crash multiplier can be predicted. Later phases must report uncertainty and calibration and compare against simple baselines. No machine-learning model is planned.
- **No profitability claim.** A high historical hit rate for a target does not guarantee future results or a profitable strategy after house edge, stake sizing, or variance.
- **OCR is an uncertain observation.** A reading is accepted only when it looks like a valid multiplier and clears the confidence threshold. A rejected reading must be treated as "unknown" in later phases, never as a crash or a result.
- **Local first.** Screen data, settings, and results stay on this machine. Dependencies are deliberately minimal.

## Development environment inspected

| Item | Result |
|---|---|
| Operating system | Windows 11 Pro, version 10.0.26300 |
| Project folder | `D:\other\bot-game\aviator-bot` |
| Python | 3.14.6 at `C:\Users\Asim\AppData\Local\Python\pythoncore-3.14-64\python.exe` (meets 3.12+) |
| Python launcher note | `py` works. The bare `python` command points to the Microsoft Store stub on this machine, so use `.venv\Scripts\python.exe` or `py` in PowerShell. |
| pip | 26.3.1 inside `.venv` (26.1.2 system) |
| Git | 2.52.0.windows.1 (repository initialised; no remote) |
| Chrome | `C:\Program Files\Google\Chrome\Application\chrome.exe` |
| Tesseract OCR | 5.5.6 (`5.5.6.20261219`) installed per-user at `C:\Users\Asim\AppData\Local\Programs\Tesseract-OCR\tesseract.exe`, with `eng` and `osd` language data. **Not on PATH**; the application finds this standard per-user location automatically. |
| Displays | Primary `1366x768` at `(0, 0)` with 96 DPI (100%); secondary `1920x1080` at `(1366, 0)` |
| Virtual environment | `D:\other\bot-game\aviator-bot\.venv` with all pinned dependencies installed |

## Quick start (PowerShell)

All commands assume the project root:

```powershell
Set-Location D:\other\bot-game\aviator-bot

# Already created in this workspace; recreate with this if needed:
py -m venv .venv

# Install pinned dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Optional: create local configuration (.env is gitignored)
Copy-Item .env.example .env

# Run the bootstrap and status banner (no capture yet)
.\.venv\Scripts\python.exe main.py

# Run one screenshot + OCR probe on the configured region
.\.venv\Scripts\python.exe main.py --ocr-probe

# Same, also saving the raw frame and the preprocessed image
.\.venv\Scripts\python.exe main.py --ocr-probe `
  --save-frame data\captures\frame.png `
  --save-processed data\captures\processed.png

# Run the test suite
.\.venv\Scripts\python.exe -m pytest -q
```

Without arguments, `main.py` loads configuration, initialises the database, prints a status banner and exits without capturing anything.

## Monitoring and history

Set `AVIATOR_REGION_*` tightly around the multiplier, check it with `--ocr-probe`, then:

```powershell
.\.venv\Scripts\python.exe main.py --monitor
```

```powershell
.\.venv\Scripts\python.exe main.py --stats
```

```powershell
.\.venv\Scripts\python.exe main.py --backtest
```

```powershell
.\.venv\Scripts\python.exe main.py --signals
```

`--signals` shows rolling median and mean, then tests patterns such as "3 rounds in a row below 2x": how often each target was reached when the pattern was present and when it was not. A pattern "holds up" only with at least 30 rounds on each side, a p-value corrected for the number of patterns tried, and the same direction in both halves of the data. Rounds separated by missed or unverified rounds are not treated as consecutive. If outcomes are independent, as expected, nothing should hold up.

```powershell
.\.venv\Scripts\python.exe main.py --import-history data\rounds.csv
```

```powershell
.\.venv\Scripts\python.exe main.py --export-history data\rounds.csv
```

`--monitor` runs until Ctrl+C; `--max-rounds N` and `--duration SECONDS` stop it earlier. CSV columns are `round_number` (may be blank), `start_time`, `end_time` (ISO-8601 with timezone) and `crash_multiplier`. An import is all-or-nothing.

### How a round is detected

- Only `ACCEPTED` readings count. An unreadable frame is "unknown", never a crash.
- A value that stops changing (3 identical readings over at least 1 s) is a crash candidate. It is confirmed when the display disappears or a lower value starts, and withdrawn if it resumes rising.
- A single surprising reading is ignored unless a second one agrees.
- A round whose end is never seen is stored as `incomplete` with no result, and any simulated bet on it is `VOID`.
- Rounds joined mid-flight are recorded but not bet on.

Incomplete rounds are left out of the statistics. If some crash sizes are missed more often than others, the estimates will be biased, so watch the incomplete count in `--stats`.

### Estimates and decisions

- `P(crash >= target)` is the historical frequency with a 95% Wilson interval, shown beside the baseline `(1 - house edge) / target`.
- With fewer than `AVIATOR_MIN_HISTORY_ROUNDS` verified rounds the decision is always `SKIP`.
- A target is eligible when its frequency reaches `AVIATOR_MIN_ESTIMATED_PROBABILITY`; the eligible target with the highest estimated value is chosen. This can recommend a bet whose interval includes a loss-making probability.
- Simulated betting stops at the consecutive-loss, session-loss or bet-count limit. A session is one `--monitor` run; a backtest is one session over the whole history.
- `--backtest` decides each round using earlier rounds only and compares against always betting each target.

### Phase 2 prerequisite and Tesseract setup

Tesseract 5.x must be installed to run the OCR probe. The application resolves `AVIATOR_TESSERACT_CMD` in this order:

1. If it contains a path separator or drive (a path), it is used as given, relative to the project root when not absolute. Missing explicit paths are an error.
2. Otherwise the bare name (default `tesseract`) is looked up on `PATH`.
3. If the bare name is `tesseract` / `tesseract.exe` and it was not found on `PATH`, the usual Windows install folders are checked:
   - `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe` (per-user install)
   - `%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe`
   - `%ProgramFiles%\Tesseract-OCR\tesseract.exe`
   - `%ProgramFiles(x86)%\Tesseract-OCR\tesseract.exe`

The probe then runs `check_ready()` to confirm Tesseract starts and has the configured language data (`eng` by default). A status banner without `--ocr-probe` only checks that the executable can be found.

## Phase 2: screen capture and OCR probe

`--ocr-probe` performs one self-contained pass:

1. Resolve and start-check Tesseract and its language data.
2. Resolve the configured monitor crop to absolute physical screen pixels and capture exactly one frame with MSS.
3. Preprocess the frame with OpenCV (grayscale, adaptive upscale, optional CLAHE, blur, Otsu threshold with auto-invert, white border).
4. Run Tesseract once with `--oem 3`, configured page segmentation mode (default 7 = single text line), language, and character whitelist.
5. Validate the OCR text as a multiplier and print a report.
6. Optionally save the raw and/or preprocessed image, then exit.

Example output against a temporary synthetic `2.45x` window (crop `left=200, top=200, 480x180` on monitor 1):

```text
OCR PROBE
Captured (UTC): 2026-12-28T09:02:16.610809+00:00
Monitor: 1 (primary) Generic PnP Monitor (1366x768 at 0,0)
Capture Area: left=200, top=200, width=480, height=180 (configured crop)
Raw OCR: '2.45x'
Normalized Text: '2.45x'
Confidence: 0.850 (minimum 0.650)
Multiplier: 2.45
Status: ACCEPTED
Timing: capture 0.073s, preprocess + OCR 0.208s
```

### Accepted-reading rules

- Raw OCR text is stripped of whitespace and an upper-case `X` suffix is normalised to `x`.
- The normalized text must strictly match ASCII digits with an optional decimal part and a required `x` suffix: `^[0-9]+(?:\.[0-9]+)?[xX]$`. Examples: `1x`, `1.0x`, `2.45x`, `10.50x`. Bare numbers, extra tokens, bad punctuation, and negative values are rejected.
- The numeric value must be finite and `>= 1.0`.
- Confidence is the mean **word** confidence reported by Tesseract, converted from Tesseract's 0–100 scale to `[0.0, 1.0]`. Non-word rows (confidence `-1`) and blank tokens are ignored.
- Acceptance requires a valid multiplier and `confidence >= AVIATOR_OCR_MIN_CONFIDENCE`, or the second-pass rule below.
- **Second pass:** Tesseract often reads a value correctly but reports very low confidence, especially with repeated zeros (`1.00x`, `2.00x`). A rejected frame is re-read from a tightly cropped, resized copy and accepted if both passes give the same valid text (or the first found no multiplier and the second is confident). On 168 synthetic images this raised correct acceptances from 92 to 163 with no wrong ones. An accepted reading can therefore have a confidence below the threshold.

| Status | Meaning |
|---|---|
| `ACCEPTED` | Valid multiplier format and confidence at or above the threshold |
| `LOW_CONFIDENCE` | Valid multiplier format, but confidence is below the threshold (the candidate multiplier is still shown for diagnostics) |
| `INVALID_FORMAT` | Tesseract returned text, but it is not a valid multiplier |
| `NO_TEXT` | Tesseract returned no words |

### Exit codes

| Exit code | When |
|---|---|
| `0` | Bootstrap/status completed, or `--ocr-probe` produced an `ACCEPTED` reading |
| `3` | `--ocr-probe` ran successfully but the reading was rejected (`NO_TEXT`, `INVALID_FORMAT`, or `LOW_CONFIDENCE`) |
| `2` | Invalid configuration/arguments, logging setup failure, or Tesseract executable/language data unavailable |
| `1` | Runtime failure: screen capture, OCR execution/timeout, preprocessing, database initialisation, or saving a probe image |

In PowerShell, check `$LASTEXITCODE` after running `main.py`.

### Live verification recorded in this phase

- A real `--ocr-probe` against the ordinary desktop (full 1366×768 monitor 1) captured a frame and completed OCR in ~0.45 s total (`capture 0.193s`, `preprocess + OCR 0.253s`). It returned `Raw OCR: '.'`, `Status: INVALID FORMAT`, exit code 3. That is an honest rejection of a scene with no multiplier, not a crash.
- A temporary borderless topmost window showing `2.45x` in Consolas Bold at a known region (`200,200`, `480x180`) was probed through the real CLI. Result: `Status: ACCEPTED`, `Multiplier: 2.45`, `Confidence: 0.850`, exit code 0, with the readings above. The window was closed afterwards.
- This verifies the capture → preprocess → OCR → validation path on this machine. It is **not** a benchmark of accuracy on the live Aviator interface.

### Known Phase 2 limitations

- **Not yet tested against the real Aviator UI.** Verification used synthetic Consolas Bold text. Different fonts, sizes, anti-aliasing, animated digits, gradients, and overlapping graphics may be misread; the strict format check and confidence threshold are intended to reject uncertain output rather than guess.
- **One OCR pipeline only.** Tesseract takes roughly 0.2–0.6 s per call on this machine, mostly startup cost. Phase 2 deliberately runs one preprocessing/OCR pass instead of trying several variants. Monitoring therefore samples only a few times per second.
- **Whole-monitor default.** Leaving the region blank captures the full monitor. That works for a probe, but configuring `AVIATOR_REGION_*` around the multiplier is strongly recommended for speed and accuracy. Region coordinates are relative to the selected monitor in physical pixels and must fit fully inside it; clipping is rejected.
- **Image saving is diagnostic only.** `--save-frame` and `--save-processed` accept `.png`, `.jpg`, `.jpeg`, and `.bmp`; the preprocessed image is binary so `.png` is recommended. They require `--ocr-probe`. `data/*` is gitignored, so `data\captures\...` is a convenient output location.
- **No accuracy or profitability claims.** One accepted synthetic probe says nothing about future game results.

## Project structure

```text
aviator-bot/
├── capture/
│   ├── __init__.py
│   ├── region_config.py        # Monitor enumeration, crop validation, absolute rectangles
│   ├── screen_reader.py        # Lazy MSS reader, BGR frames, UTC timestamps
│   ├── image_processor.py      # OpenCV preprocessing for single-line OCR
│   ├── ocr_reader.py           # Tesseract discovery, config, validation and statuses
│   └── probe.py                # One-frame capture→preprocess→OCR probe + image saving
├── engine/
│   ├── multiplier_detector.py  # Capture + OCR -> samples
│   ├── round_detector.py       # Round state machine
│   ├── history.py              # Recovery, CSV import/export, summary
│   ├── predictor.py            # Frequencies, intervals, calibration
│   ├── strategy.py             # BET/SKIP with risk limits
│   ├── signals.py              # Pattern tests and rolling statistics
│   └── backtester.py           # Chronological replay and baselines
├── automation/
│   ├── game_controller.py      # Monitoring loop; never controls the game
│   └── simulated_betting.py    # Settlement and session totals
├── database/
│   ├── __init__.py
│   ├── connection.py           # SQLite lifecycle, schema v1, transactions
│   └── models.py               # Typed records + repository helpers
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # Shared DB fixture and real-Tesseract fixture
│   ├── image_factory.py        # Synthetic multiplier images generated at test time
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_image_processor.py
│   ├── test_logging_config.py
│   ├── test_main.py
│   ├── test_ocr_reader.py
│   ├── test_probe.py
│   ├── test_region_config.py
│   ├── test_screen_reader.py
│   ├── test_round_detector.py
│   ├── test_strategy.py
│   ├── test_history_and_controller.py
│   └── replay.py               # Scripted samples
├── data/
│   └── .gitkeep                # Runtime DB/logs/captures are gitignored
├── .env.example
├── .gitignore
├── config.py                   # Validated, typed configuration
├── logging_config.py           # Structured JSON logging
├── main.py                     # Status banner, --ocr-probe entry point
├── requirements.txt
└── README.md
```

## Analysis and reports

```powershell
.\.venv\Scripts\python.exe main.py --report
```

```powershell
.\.venv\Scripts\python.exe main.py --analyze
```

`--report` prints the prediction report as JSON. `--analyze` prints distribution, rolling windows, anomaly and independence tests, and hypothetical strategy results. Model comparison is chronological (first 70% to train, last 30% to test) against historical frequency, needs 200 verified rounds, and uses a random forest only with 1,000 or more training rounds. Logistic regression is implemented with NumPy. The random forest needs scikit-learn; if it cannot load (Windows Application Control has blocked one of its files on this machine), the report lists it as skipped. A `BET` research signal needs good data, a positive expected value at the low end of the interval, and a model that beats the baseline.

## Desktop window

Double-click `Aviator.bat`. Use **Open game**, **Select area** (once, or after resizing Chrome), then **Start** and **Stop**. It shows the live multiplier, recent results and past reach rates. Keep the window off the game area. It places no bets.

## Virtual betting agent

Tick **Virtual betting** in the window (on by default), or add `--simulate` to `--observe`. The agent decides, enters and settles on its own with virtual money. A supervisor blocks entries when data quality is poor, the stake exceeds `AVIATOR_MAX_STAKE_FRACTION` of the balance, or estimates have drifted more than 20 points from results over 50 rounds. Loss, streak and entry limits also apply. **Stop** is the emergency stop. `session_report.json` is updated every 10 rounds and compares the results with always betting the lowest target. No Playwright or browser connection is used: the game is only read from the screen.

## LIVE_OBSERVATION mode

Open the game in Chrome, then drag around the live multiplier once:

```powershell
.\.venv\Scripts\python.exe main.py --select-region
```

```powershell
.\.venv\Scripts\python.exe main.py --observe
```

To have the app open the page and then track it, use one command instead. It launches your own Chrome, waits while you sign in or pick demo mode, asks for the region if needed, and starts observing. It does not click or type in the page.

```powershell
.\.venv\Scripts\python.exe main.py --observe --open "https://example.com/game"
```

Or simply run `run.bat`, which does the same for the game address written inside it. Tracking locks to one window: other windows are not read, and switching that window to another tab pauses it. Only the selected area is captured (region selection shows a one-off snapshot of the game window, which is not saved).

The window is found by title (`--window-title`, default `aviator`, saved with the region). Nothing is read while it is missing, minimised, resized or covered. No bets are placed or simulated. Each session writes `data/sessions/<time>/` with `rounds.jsonl`, `session_report.json` and one cropped image per verified round in `frames/`, to check OCR by eye. REPLAY and LIVE_SIMULATION modes are not built yet.

## Configuration

`config.py` reads environment variables, loading `.env` from the project root when no explicit mapping is supplied. Real process environment variables take precedence over `.env`. Invalid values raise `ConfigError` at startup. Paths may be absolute or relative to the project root.

| Variable | Default | Rule / purpose |
|---|---|---|
| `AVIATOR_DB_PATH` | `data/aviator.db` | SQLite file; must not be blank |
| `AVIATOR_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `AVIATOR_LOG_FILE` | `data/aviator.log` | Rotating JSON-lines file; blank disables file logging |
| `AVIATOR_CAPTURE_MONITOR` | `1` | MSS monitor number (`>= 1`, `1` is primary) |
| `AVIATOR_CAPTURE_INTERVAL_SECONDS` | `0.25` | Finite number `> 0`; pause target between monitoring samples |
| `AVIATOR_REGION_LEFT`, `_TOP`, `_WIDTH`, `_HEIGHT` | blank | Crop within the selected monitor in physical pixels; set all four or leave all four blank for the full monitor. `left/top >= 0`, `width/height > 0` |
| `AVIATOR_TESSERACT_CMD` | `tesseract` | Executable name or path; must not be blank. See resolution order above. |
| `AVIATOR_OCR_LANGUAGE` | `eng` | Tesseract language code(s); must not be blank; data must be installed |
| `AVIATOR_OCR_MIN_CONFIDENCE` | `0.65` | Normalised mean word confidence in `[0.0, 1.0]` |
| `AVIATOR_OCR_PSM` | `7` | Tesseract page segmentation mode `0-13` |
| `AVIATOR_OCR_CHAR_WHITELIST` | `0123456789.xX` | Non-empty character allow-list |
| `AVIATOR_SIMULATED_STAKE` | `10.0` | Finite, `> 0`, and `<= AVIATOR_MAX_SESSION_LOSS` |
| `AVIATOR_MIN_ESTIMATED_PROBABILITY` | `0.60` | In `(0.0, 1.0]` |
| `AVIATOR_CASHOUT_TARGETS` | `1.5,2.0,3.0` | Comma-separated unique finite numbers `> 1.0`; sorted ascending on load |
| `AVIATOR_MAX_CONSECUTIVE_LOSSES` | `3` | Integer `>= 1` |
| `AVIATOR_MAX_SESSION_LOSS` | `50.0` | Finite `> 0` |
| `AVIATOR_MAX_BETS_PER_SESSION` | `20` | Integer `>= 1` |
| `AVIATOR_MIN_HISTORY_ROUNDS` | `50` | Integer `>= 1`; minimum verified rounds before any `BET` |
| `AVIATOR_HOUSE_EDGE` | `0.03` | In `[0.0, 1.0)`; assumption used for the baseline only |
| `AVIATOR_PAYOUT_FEE` | `0.0` | In `[0.0, 1.0)`; fraction deducted from winnings in `--analyze` and `--report` |
| `AVIATOR_CRASH_STABLE_READINGS` | `3` | Integer `>= 2` |
| `AVIATOR_CRASH_STABLE_SECONDS` | `1.0` | `> 0` |
| `AVIATOR_ROUND_GAP_SECONDS` | `1.5` | `> 0` |
| `AVIATOR_ROUND_TIMEOUT_SECONDS` | `5.0` | `> 0` |
| `AVIATOR_MAX_JUMP_FACTOR` | `1.5` | `> 1` |

There is deliberately no environment variable for live mode. `SIMULATION_ONLY` is a Python constant, not configuration.

## Database (SQLite, schema v1)

- **Location:** `AVIATOR_DB_PATH`, default `data/aviator.db`. Parent directories are created automatically.
- **Connections:** one short-lived connection per unit of work, `PRAGMA foreign_keys = ON`, `busy_timeout = 5000 ms`, autocommit mode plus explicit `BEGIN IMMEDIATE` transactions for multi-statement writes.
- **Durability:** WAL journal mode for the database file.
- **Versioning:** `PRAGMA user_version = 1`. `Database.initialize()` is idempotent and refuses to open a database whose schema version is newer than the code supports.
- **Timestamps:** timezone-aware UTC text, ISO-8601 with microseconds (`YYYY-MM-DDTHH:MM:SS.ffffff+00:00`). Naive datetimes are rejected.

### Tables

| Table | Columns |
|---|---|
| `rounds` | `id`, `round_number`, `start_time`, `end_time`, `crash_multiplier`, `verification_status` |
| `observations` | `id`, `round_id`, `multiplier`, `captured_at`, `ocr_confidence` |
| `decisions` | `id`, `round_id`, `decision`, `estimated_probability`, `selected_target`, `simulated_stake`, `timestamp` |
| `simulation_results` | `id`, `decision_id`, `actual_outcome`, `simulated_profit_loss`, `result_timestamp` |

### Integrity rules enforced in SQLite

- `rounds.round_number` is unique when present and may be `NULL` while unknown.
- A `verified` round must have both `end_time` and `crash_multiplier` (`>= 1.0`). No other status may store a crash multiplier, and `pending` rounds may not have an end time. `end_time` cannot precede `start_time`.
- `observations` require an existing round, `multiplier >= 1.0`, and `ocr_confidence` in `[0.0, 1.0]`. Deleting a round cascades to its observations, decisions, and simulation results.
- `decisions` allow one decision per round (`UNIQUE(round_id)`). `BET` requires a probability in `[0, 1]`, a selected target `> 1.0`, and a positive stake. `SKIP` requires a `NULL` target and a zero stake; its estimated probability may be `NULL` when data was insufficient.
- `simulation_results` allow one result per decision, with outcomes `CASHED_OUT`, `LOST`, or `VOID`. `CASHED_OUT` requires positive profit/loss, `LOST` negative, and `VOID` exactly zero. The repository layer additionally refuses results for `SKIP` decisions.

### Repository helpers (`database/models.py`)

Typed dataclasses and functions are provided for the next phases: `create_round`, `verify_round` (idempotent for an identical result; rejects conflicting results), `get_round`, `get_round_by_number`, `list_rounds`, `record_observation`, `list_observations`, `record_decision`, `get_decision`, `get_decision_for_round`, `record_simulation_result`, and `get_simulation_result`.

## Testing

Current result:

```text
334 passed
```

The suite covers:

- **Configuration:** defaults, full overrides, `.env` loading, path resolution, and invalid-value cases.
- **Logging:** structured JSON formatting and rotating file output.
- **Entry point:** bootstrap with isolated database/log creation, Phase 2 status output, missing-Tesseract display, probe option validation, probe exit codes (0/1/2/3), image-save failures, and handler cleanup.
- **Database:** schema creation, column order, version handling, round lifecycle, timestamps, duplicate prevention, constraints, repository validation, cascades, and transaction rollback.
- **Region geometry:** MSS monitor parsing, monitor selection, relative-to-absolute region resolution, out-of-bounds rejection, and validation errors.
- **Screen capture:** BGRA→BGR conversion, monitor-relative crops, lazy MSS reuse, cleanup, and wrapped capture/monitor errors.
- **Preprocessing:** grayscale conversion, auto-scale bounds, dark-on-light and light-on-dark handling, option validation, and input immutability.
- **OCR parsing:** multiplier format rules, whitespace/`X` normalization, confidence averaging and threshold boundaries, Tesseract row filtering, status ordering, command resolution (explicit path, `PATH`, standard Windows folders), readiness checks, wrapped Tesseract errors, and timeout handling.
- **Probe orchestration:** readiness checked before capture, single capture/preprocess/OCR pass, owned-resource cleanup on failure, image saving (including Unicode paths), report formatting, and exit-code mapping.
- **Rounds, strategy and history:** state-machine edge cases, controller persistence and settlement, risk limits, no-lookahead backtest, CSV validation.
- **Real local Tesseract integration:** synthetic Consolas Bold multipliers (white-on-dark, dark-on-light, noisy JPEG, yellow-on-dark), already-preprocessed input, low-confidence rejection, blank-image rejection, missing language reporting, and a fake-MSS capture→preprocess→OCR pipeline. These tests use real Tesseract when installed and skip cleanly if Tesseract or a suitable font is unavailable.

Tests use pytest's `tmp_path` and never touch `data/aviator.db`. Synthetic test images are generated at test time; no binary fixtures are stored.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Project setup, dependencies, configuration, logging, SQLite | Complete |
| 2 | Screen capture and OCR proof of concept | Complete |
| 3 | Multiplier extraction and round-detection state machine | Complete |
| 4 | Historical data collection and validation | Complete |
| 5 | Statistical estimates, uncertainty, and decision strategy | Complete |
| 6 | Simulated betting and chronological backtesting | Complete |
| 7 | Integration, testing, and documentation | Complete |

Remaining work is verification against the real interface. Its fonts, colours and animations may need a different crop, preprocessing or detection thresholds, especially if the final (crashed) multiplier is drawn in a colour that OCR reads poorly.
