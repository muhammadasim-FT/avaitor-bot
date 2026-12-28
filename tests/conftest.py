from __future__ import annotations

from pathlib import Path

import pytest

from capture.ocr_reader import OCRReader, OCRUnavailableError, resolve_tesseract_command
from config import OCRConfig
from database.connection import Database
from tests.image_factory import synthetic_font_path


@pytest.fixture
def database(tmp_path: Path) -> Database:
    """A freshly initialised, isolated SQLite database for each test."""
    db = Database(tmp_path / "aviator-test.db")
    db.initialize()
    return db


@pytest.fixture(scope="session")
def real_tesseract_command() -> Path:
    """Path to an installed Tesseract executable, or skip the real OCR test."""
    if synthetic_font_path() is None:
        pytest.skip(
            "A suitable TrueType font is not installed for synthetic OCR tests."
        )
    try:
        return resolve_tesseract_command("tesseract")
    except OCRUnavailableError as exc:
        pytest.skip(f"Tesseract is not installed for real OCR tests: {exc}")


@pytest.fixture
def real_reader(real_tesseract_command: Path) -> OCRReader:
    """A ready OCR reader using the real local Tesseract installation."""
    reader = OCRReader(OCRConfig(tesseract_cmd=str(real_tesseract_command)))
    try:
        reader.check_ready()
    except OCRUnavailableError as exc:
        pytest.skip(f"Tesseract language data is unavailable: {exc}")
    return reader
