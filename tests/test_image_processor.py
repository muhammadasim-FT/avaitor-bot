from __future__ import annotations

import cv2
import numpy as np
import pytest

from capture.image_processor import (
    DEFAULT_BORDER_PX,
    DEFAULT_TARGET_HEIGHT_PX,
    MAX_AUTO_SCALE,
    MIN_AUTO_SCALE,
    ImageProcessingError,
    auto_scale_for_height,
    convert_to_grayscale,
    preprocess_for_ocr,
)


def _text_image(
    background: tuple[int, int, int], foreground: tuple[int, int, int]
) -> np.ndarray:
    image = np.full((120, 360, 3), background, dtype=np.uint8)
    cv2.putText(
        image,
        "2.45x",
        (40, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        foreground,
        4,
        cv2.LINE_AA,
    )
    return image


def test_convert_to_grayscale_handles_bgr_bgra_and_gray() -> None:
    bgr = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    gray = convert_to_grayscale(bgr)
    assert gray.shape == (1, 3)
    assert gray.dtype == np.uint8
    assert gray[0, 0] == pytest.approx(29, abs=1)
    assert gray[0, 1] == pytest.approx(150, abs=1)
    assert gray[0, 2] == pytest.approx(77, abs=1)

    bgra = np.dstack([bgr, np.full((*bgr.shape[:2], 1), 128, dtype=np.uint8)])
    assert np.array_equal(convert_to_grayscale(bgra), gray)

    source_gray = np.array([[0, 100], [200, 255]], dtype=np.uint8)
    converted = convert_to_grayscale(source_gray)
    assert np.array_equal(converted, source_gray)
    converted[0, 0] = 77
    assert source_gray[0, 0] == 0


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10, 10), dtype=np.int32),
    ],
)
def test_convert_to_grayscale_rejects_non_uint8(image: np.ndarray) -> None:
    with pytest.raises(ImageProcessingError, match="dtype uint8"):
        convert_to_grayscale(image)


@pytest.mark.parametrize(
    "image",
    [
        np.array([], dtype=np.uint8),
        np.zeros((4,), dtype=np.uint8),
        np.zeros((1, 4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4, 2), dtype=np.uint8),
        np.zeros((4, 4, 5), dtype=np.uint8),
    ],
)
def test_convert_to_grayscale_rejects_unsupported_shapes(image: np.ndarray) -> None:
    with pytest.raises(ImageProcessingError):
        convert_to_grayscale(image)


@pytest.mark.parametrize("image", [None, "image", [[1, 2], [3, 4]]])
def test_convert_to_grayscale_requires_numpy_array(image: object) -> None:
    with pytest.raises(TypeError, match="numpy.ndarray"):
        convert_to_grayscale(image)  # type: ignore[arg-type]


def test_preprocess_inverts_light_text_on_dark_background() -> None:
    image = _text_image((20, 20, 20), (240, 240, 240))

    processed = preprocess_for_ocr(image)

    assert processed.dtype == np.uint8
    assert processed.ndim == 2
    assert processed.flags.c_contiguous
    # 120 px tall -> auto scale 1.5 (target 180 px) -> 540x180, plus 20 px border.
    assert processed.shape == (180 + 2 * DEFAULT_BORDER_PX, 540 + 2 * DEFAULT_BORDER_PX)
    assert set(np.unique(processed)) <= {0, 255}
    # Dark text on a white background: border is white, some glyph pixels are black.
    assert processed[0, 0] == 255
    assert processed.mean() > 127.5
    assert np.count_nonzero(processed == 0) > 100
    assert np.count_nonzero(processed == 0) < processed.size / 2


def test_preprocess_keeps_dark_text_on_light_background_dark_on_white() -> None:
    image = _text_image((235, 235, 235), (20, 20, 20))

    processed = preprocess_for_ocr(image)

    assert set(np.unique(processed)) <= {0, 255}
    assert processed[0, 0] == 255
    assert processed.mean() > 127.5
    assert np.count_nonzero(processed == 0) > 100


def test_preprocess_accepts_grayscale_and_bgra() -> None:
    bgr = _text_image((15, 25, 40), (250, 250, 250))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])

    from_gray = preprocess_for_ocr(gray, scale=1.0, use_clahe=False)
    from_bgr = preprocess_for_ocr(bgr, scale=1.0, use_clahe=False)
    from_bgra = preprocess_for_ocr(bgra, scale=1.0, use_clahe=False)

    assert from_gray.shape == (120 + 2 * DEFAULT_BORDER_PX, 360 + 2 * DEFAULT_BORDER_PX)
    assert np.array_equal(from_gray, from_bgr)
    assert np.array_equal(from_bgr, from_bgra)


def test_preprocess_respects_scale_and_border_options() -> None:
    image = _text_image((20, 20, 20), (240, 240, 240))

    processed = preprocess_for_ocr(image, scale=1.5, use_clahe=False, border_px=0)

    assert processed.shape == (180, 540)
    assert DEFAULT_TARGET_HEIGHT_PX == 180.0
    assert MIN_AUTO_SCALE == 1.0
    assert MAX_AUTO_SCALE == 2.0
    assert DEFAULT_BORDER_PX == 20


@pytest.mark.parametrize(
    ("height", "expected"),
    [
        (10, 2.0),
        (60, 2.0),
        (90, 2.0),
        (120, 1.5),
        (180, 1.0),
        (360, 1.0),
    ],
)
def test_auto_scale_for_height_clamps_to_safe_range(
    height: int, expected: float
) -> None:
    assert auto_scale_for_height(height, 180.0) == pytest.approx(expected)


def test_preprocess_auto_scales_small_and_tall_images() -> None:
    small = np.zeros((60, 200, 3), dtype=np.uint8)
    small[:, :100] = 255
    tall = np.zeros((360, 800, 3), dtype=np.uint8)
    tall[:, :400] = 255

    small_processed = preprocess_for_ocr(small, border_px=0)
    tall_processed = preprocess_for_ocr(tall, border_px=0)

    assert small_processed.shape == (120, 400)
    assert tall_processed.shape == (360, 800)


def test_preprocess_rejects_invalid_scale_border_and_target() -> None:
    image = _text_image((20, 20, 20), (240, 240, 240))
    for scale in (0, -1, float("nan"), float("inf"), True, "2"):
        with pytest.raises(ImageProcessingError, match="scale"):
            preprocess_for_ocr(image, scale=scale)  # type: ignore[arg-type]
    for border in (-1, 1.5, True, "20"):
        with pytest.raises(ImageProcessingError, match="border_px"):
            preprocess_for_ocr(image, border_px=border)  # type: ignore[arg-type]
    for target in (0, -10, float("nan"), float("inf"), True, "180"):
        with pytest.raises(ImageProcessingError, match="target_height"):
            preprocess_for_ocr(image, target_height=target)  # type: ignore[arg-type]


def test_preprocess_does_not_modify_input() -> None:
    image = _text_image((20, 20, 20), (240, 240, 240))
    original = image.copy()

    preprocess_for_ocr(image)

    assert np.array_equal(image, original)
