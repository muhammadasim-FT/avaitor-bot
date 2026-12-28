"""Synthetic multiplier images for OCR tests.

The images are generated at test time, so no binary fixtures are stored in the
repository. Tests that need a real glyph font skip when none of the known
Windows fonts is available.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "consolab.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arialbd.ttf",
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
)


def synthetic_font_path() -> Path | None:
    """Return an installed bold sans/mono font, or ``None`` when unavailable."""
    for candidate in _FONT_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def render_multiplier_image(
    text: str = "2.45x",
    *,
    background: tuple[int, int, int] = (14, 22, 48),
    foreground: tuple[int, int, int] = (245, 245, 245),
    size: tuple[int, int] = (480, 180),
    font_size: int = 96,
    shadow: bool = False,
    noise_std: float = 0.0,
    jpeg_quality: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Render ``text`` in RGB colours and return a BGR ``uint8`` image.

    Raises:
        RuntimeError: If no suitable font file is installed.
    """
    font_path = synthetic_font_path()
    if font_path is None:
        raise RuntimeError("No suitable test font is installed.")

    width, height = size
    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), font_size)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (width - text_width) / 2 - bbox[0]
    y = (height - text_height) / 2 - bbox[1]
    if shadow:
        draw.text((x + 4, y + 4), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=foreground)

    rgb = np.asarray(image, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_std, bgr.shape)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if jpeg_quality is not None:
        ok, encoded = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
        )
        if not ok:
            raise RuntimeError("Could not encode synthetic JPEG test image.")
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(bgr)
