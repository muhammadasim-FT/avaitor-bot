"""OpenCV preprocessing that prepares a captured region for Tesseract OCR.

Aviator multiplier text can be light-on-dark (white over a dark canvas) or
dark-on-light (dark text over a pale panel). Tesseract works best with a
clean, dark-on-light, high-contrast image, so the pipeline:

1. converts the capture to grayscale,
2. upscales small crops with cubic interpolation, choosing an automatic
   factor that targets a consistent OCR line height (and never upscales more
   than 2x, because over-enlarging already large UI text hurts recognition),
3. applies light local contrast enhancement,
4. smooths sensor/compression noise,
5. binarises with Otsu's method and inverts when necessary so text is dark
   and the background is white,
6. adds a white quiet border around the glyphs.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

__all__ = [
    "DEFAULT_BORDER_PX",
    "DEFAULT_TARGET_HEIGHT_PX",
    "MAX_AUTO_SCALE",
    "MIN_AUTO_SCALE",
    "ImageProcessingError",
    "auto_scale_for_height",
    "convert_to_grayscale",
    "preprocess_for_ocr",
    "tighten_to_glyphs",
]


DEFAULT_TARGET_HEIGHT_PX = 180.0
MIN_AUTO_SCALE = 1.0
MAX_AUTO_SCALE = 2.0
DEFAULT_BORDER_PX = 20


class ImageProcessingError(ValueError):
    """Raised when an image cannot be preprocessed as requested."""


def _validate_image(image: object) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0:
        raise ImageProcessingError("image must not be empty.")
    if image.dtype != np.uint8:
        raise ImageProcessingError(f"image must have dtype uint8, got {image.dtype}.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return image
    raise ImageProcessingError(
        "image must be 2D grayscale or a 3/4-channel BGR/BGRA array, "
        f"got shape {image.shape}."
    )


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a single-channel ``uint8`` grayscale view/copy of ``image``.

    Accepts 2D grayscale, 3-channel BGR, or 4-channel BGRA arrays. The alpha
    channel is ignored.
    """
    validated = _validate_image(image)
    if validated.ndim == 2:
        return validated.copy()
    if validated.shape[2] == 4:
        return cv2.cvtColor(validated, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(validated, cv2.COLOR_BGR2GRAY)


def _require_positive_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ImageProcessingError(f"{name} must be a finite number > 0.")
    return float(value)


def auto_scale_for_height(height: int, target_height: float) -> float:
    """Choose an upscale factor that brings a crop's height near the target.

    The factor is clamped to ``[MIN_AUTO_SCALE, MAX_AUTO_SCALE]`` so tall
    images are not enlarged further and tiny crops are not stretched so far
    that interpolation artefacts dominate.
    """
    return min(MAX_AUTO_SCALE, max(MIN_AUTO_SCALE, target_height / height))


def preprocess_for_ocr(
    image: np.ndarray,
    *,
    scale: float | None = None,
    target_height: float = DEFAULT_TARGET_HEIGHT_PX,
    use_clahe: bool = True,
    border_px: int = DEFAULT_BORDER_PX,
) -> np.ndarray:
    """Prepare a captured image for single-line multiplier OCR.

    Args:
        image: ``uint8`` 2D grayscale, 3-channel BGR, or 4-channel BGRA image.
        scale: Optional explicit positive resize factor. When ``None`` (the
            default), the factor is derived from the image height so small
            crops are enlarged for Tesseract while large UI text is not
            enlarged past its native resolution.
        target_height: Desired post-resize image height in pixels when
            ``scale`` is ``None``.
        use_clahe: Apply contrast-limited adaptive histogram equalisation
            before thresholding to even out uneven backgrounds.
        border_px: Width of the white quiet border added around the result.

    Returns:
        A new ``uint8`` single-channel binary image (values 0 and 255) with
        dark glyphs on a white background, ready for Tesseract.
    """
    gray = convert_to_grayscale(image)
    target = _require_positive_finite(target_height, "target_height")
    if scale is None:
        resolved_scale = auto_scale_for_height(int(gray.shape[0]), target)
    else:
        resolved_scale = _require_positive_finite(scale, "scale")
    if isinstance(border_px, bool) or not isinstance(border_px, int) or border_px < 0:
        raise ImageProcessingError("border_px must be an integer >= 0.")

    gray = cv2.resize(
        gray,
        None,
        fx=resolved_scale,
        fy=resolved_scale,
        interpolation=cv2.INTER_CUBIC,
    )
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if float(binary.mean()) < 127.5:
        binary = cv2.bitwise_not(binary)
    if border_px:
        binary = cv2.copyMakeBorder(
            binary,
            border_px,
            border_px,
            border_px,
            border_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )
    return np.ascontiguousarray(binary)


def tighten_to_glyphs(image: np.ndarray, *, text_height: int = 40) -> np.ndarray | None:
    """Crop to the text and resize it to a fixed height, for a second OCR pass.

    Returns ``None`` when there is no text-sized dark shape to crop to.
    """
    binary = preprocess_for_ocr(image, scale=1.0, use_clahe=False, border_px=0)
    points = cv2.findNonZero(255 - binary)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    if height < 8:
        return None
    factor = text_height / height
    glyphs = cv2.resize(
        binary[y : y + height, x : x + width],
        None,
        fx=factor,
        fy=factor,
        interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC,
    )
    border = DEFAULT_BORDER_PX
    return cv2.copyMakeBorder(
        glyphs, border, border, border, border, cv2.BORDER_CONSTANT, value=255
    )
