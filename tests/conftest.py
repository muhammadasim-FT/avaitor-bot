from __future__ import annotations

from pathlib import Path

import pytest

from database.connection import Database


@pytest.fixture
def database(tmp_path: Path) -> Database:
    """A freshly initialised, isolated SQLite database for each test."""
    db = Database(tmp_path / "aviator-test.db")
    db.initialize()
    return db
