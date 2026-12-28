# Aviator Local Bot

A lightweight, local, **simulation-only** monitoring and decision-support project for the Aviator game. It is being built incrementally in seven phases; this repository currently contains **Phase 1: project foundation, configuration, logging, and SQLite persistence**.

> **Status:** Phase 1 is complete and tested. Phase 2 has not started and is waiting for approval. The application does not capture the screen, read multipliers, predict rounds, or place any kind of bet yet.

## Scope and honest limitations

- **Simulation only.** The code has a hard-coded `SIMULATION_ONLY = True` lock and no setting for live wagering. No real transactions, credentials, or website-security bypasses are implemented.
- **No prediction claims.** Aviator round results should be treated as independent random outcomes. Historical frequencies, rolling statistics, and backtests are descriptive statistical estimates, not evidence that the next crash multiplier can be predicted. Later phases must report uncertainty and calibration and compare against simple baselines. No machine-learning model is planned.
- **No profitability claim.** A high historical hit rate for a target does not guarantee future results or a profitable strategy after house edge, stake sizing, or variance.
- **Local first.** Screen data, settings, and results stay on this machine. Dependencies are deliberately minimal.

## Development environment inspected

| Item | Result |
|---|---|
| Operating system | Windows 11 Pro, version 10.0.26300 |
| Working folder | `D:\other\bot-game` (empty before this setup) |
| Project folder | `D:\other\bot-game\aviator-bot` |
| Python | 3.14.6 at `C:\Users\Asim\AppData\Local\Python\pythoncore-3.14-64\python.exe` (meets 3.12+) |
| Python launcher note | `py` works. The bare `python` command points to the Microsoft Store stub on this machine, so use `.venv\Scripts\python.exe` or `py` in PowerShell. |
| pip | 26.3.1 inside `.venv` (26.1.2 system) |
| Git | 2.52.0.windows.1 (no repository initialised) |
| Chrome | `C:\Program Files\Google\Chrome\Application\chrome.exe` |
| Tesseract OCR | **Not installed / not on PATH.** Required before Phase 2 OCR can run. |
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

# Run the Phase 1 bootstrap
.\.venv\Scripts\python.exe main.py

# Run the test suite
.\.venv\Scripts\python.exe -m pytest -q
```

`main.py` loads and validates configuration, configures JSON logging, initialises `data/aviator.db`, prints a status banner, and exits cleanly. Example:

```text
{"timestamp": "2026-12-28T08:11:56.563+00:00", "level": "INFO", "logger": "aviator.main", "message": "application_starting", "event": "application_starting", "version": "0.1.0", "phase": 1}
{"timestamp": "2026-12-28T08:11:56.663+00:00", "level": "INFO", "logger": "aviator.main", "message": "database_ready", "event": "database_ready", "database_path": "D:\\other\\bot-game\\aviator-bot\\data\\aviator.db", "schema_version": 1}
====================================
       AVIATOR LOCAL BOT
====================================

Phase: 1 - Foundation
Monitoring: NOT STARTED (Phase 2)
Execution Mode: SIMULATION ONLY
Database: READY
  Path: D:\other\bot-game\aviator-bot\data\aviator.db
  Schema Version: 1
Log Level: INFO
Log File: D:\other\bot-game\aviator-bot\data\aviator.log
Capture Region: full monitor 1

Aviator Local Bot v0.1.0
Foundation checks passed. Exiting cleanly; no capture is running yet.
====================================
```

### Phase 2 prerequisite

Install Tesseract 5.x for Windows (for example the UB Mannheim build) and make sure either `tesseract --version` works on PATH or set `AVIATOR_TESSERACT_CMD` in `.env` to the full executable path. Tesseract is **not** needed for the Phase 1 tests.

## Project structure

```text
aviator-bot/
├── capture/                    # Phase 2-3 modules (package placeholder now)
├── engine/                     # Phase 3-5 modules (package placeholder now)
├── automation/                 # Phase 6 modules (package placeholder now)
├── database/
│   ├── __init__.py
│   ├── connection.py           # SQLite lifecycle, schema v1, transactions
│   └── models.py               # Typed records + repository helpers
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_logging_config.py
│   └── test_main.py
├── data/
│   └── .gitkeep                # Runtime DB/logs are gitignored
├── .env.example
├── .gitignore
├── config.py                   # Validated, typed configuration
├── logging_config.py           # Structured JSON logging
├── main.py                     # Phase 1 bootstrap entry point
├── requirements.txt
└── README.md
```

Planned modules from the brief (`capture/screen_reader.py`, `capture/region_config.py`, `capture/image_processor.py`, `engine/multiplier_detector.py`, `engine/round_detector.py`, `engine/history.py`, `engine/predictor.py`, `engine/strategy.py`, `automation/game_controller.py`, `automation/simulated_betting.py`, and the OCR/round/predictor/strategy tests) will be added during their respective phases rather than created as empty stubs. `logging_config.py` and the three Phase 1 test files are small additions to the requested layout to keep structured logging and foundation checks testable.

## Configuration

`config.py` reads environment variables, loading `.env` from the project root when no explicit mapping is supplied. Real process environment variables take precedence over `.env`. Invalid values raise `ConfigError` at startup. Paths may be absolute or relative to the project root.

| Variable | Default | Rule / purpose |
|---|---|---|
| `AVIATOR_DB_PATH` | `data/aviator.db` | SQLite file; must not be blank |
| `AVIATOR_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `AVIATOR_LOG_FILE` | `data/aviator.log` | Rotating JSON-lines file; blank disables file logging |
| `AVIATOR_CAPTURE_MONITOR` | `1` | MSS monitor number (`>= 1`, `1` is primary) |
| `AVIATOR_CAPTURE_INTERVAL_SECONDS` | `0.25` | Finite number `> 0` |
| `AVIATOR_REGION_LEFT`, `_TOP`, `_WIDTH`, `_HEIGHT` | blank | Crop within the selected monitor in physical pixels; set all four or leave all four blank for the full monitor. `left/top >= 0`, `width/height > 0` |
| `AVIATOR_TESSERACT_CMD` | `tesseract` | Executable name or full path; must not be blank |
| `AVIATOR_OCR_LANGUAGE` | `eng` | Tesseract language; must not be blank |
| `AVIATOR_OCR_MIN_CONFIDENCE` | `0.65` | Normalised confidence in `[0.0, 1.0]` |
| `AVIATOR_OCR_PSM` | `7` | Tesseract page segmentation mode `0-13` |
| `AVIATOR_OCR_CHAR_WHITELIST` | `0123456789.xX` | Non-empty character allow-list |
| `AVIATOR_SIMULATED_STAKE` | `10.0` | Finite, `> 0`, and `<= AVIATOR_MAX_SESSION_LOSS` |
| `AVIATOR_MIN_ESTIMATED_PROBABILITY` | `0.60` | In `(0.0, 1.0]` |
| `AVIATOR_CASHOUT_TARGETS` | `1.5,2.0,3.0` | Comma-separated unique finite numbers `> 1.0`; sorted ascending on load |
| `AVIATOR_MAX_CONSECUTIVE_LOSSES` | `3` | Integer `>= 1` |
| `AVIATOR_MAX_SESSION_LOSS` | `50.0` | Finite `> 0` |
| `AVIATOR_MAX_BETS_PER_SESSION` | `20` | Integer `>= 1` |
| `AVIATOR_MIN_HISTORY_ROUNDS` | `50` | Integer `>= 1`; used by later phases for the "insufficient data" guard |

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
91 passed
```

The Phase 1 suite covers:

- Configuration defaults, full overrides, `.env` loading, path resolution, and 39 invalid-value cases.
- Structured JSON log formatting and rotating file output.
- `main.py` bootstrap: isolated database/log creation, status output, and exit code 2 on invalid configuration.
- Schema creation, column order, schema version, idempotent initialisation, and newer-schema rejection.
- Round lifecycle, timestamp normalisation, duplicate `round_number` prevention, and raw-SQL integrity constraints.
- Observation validation, ordering, foreign keys, and cascading deletes.
- Decision payload rules, one-decision-per-round prevention, and database-level checks.
- Simulation result outcome/sign rules, duplicate-result prevention, cascade behaviour, and transaction rollback.

Tests use pytest's `tmp_path` and never touch `data/aviator.db`.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Project setup, dependencies, configuration, logging, SQLite | **Complete; awaiting approval** |
| 2 | Screen capture and OCR proof of concept | Not started |
| 3 | Multiplier extraction and round-detection state machine | Not started |
| 4 | Historical data collection and validation | Not started |
| 5 | Statistical prediction, uncertainty, and decision strategy | Not started |
| 6 | Simulated betting, cash-out logic, and chronological backtesting | Not started |
| 7 | Integration, full testing, and final documentation | Not started |

Phase 3 must treat OCR failure as "unknown", never as a crash. Phase 5 must return probabilities with observation counts and uncertainty, and Phase 6 must evaluate decisions only on data available at that point in time. Those behaviours are design requirements for later phases, not implemented claims today.
