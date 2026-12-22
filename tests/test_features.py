"""Do the features move in the expected direction?"""
import cv2
import numpy as np
import pytest

from blurcheck.features import FEATURES, extract, to_gray


@pytest.fixture(scope="module")
def sharp():
    """A crisp drawing with lines in every direction and some text."""
    rng = np.random.default_rng(1)
    image = np.full((768, 1024, 3), 90, np.uint8)
    for _ in range(260):
        a, b = rng.integers(0, [1024, 768], (2, 2))
        cv2.line(image, a.tolist(), b.tolist(), rng.integers(0, 255, 3).tolist(), int(rng.integers(1, 5)))
    for i in range(12):
        cv2.putText(image, f"Gate {i} B12", (40 + 60 * i, 60 * i + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return image


def shake(image, length, angle):
    n = length | 1
    kernel = np.zeros((n, n), np.float32)
    dx, dy = np.cos(np.deg2rad(angle)) * n / 2, np.sin(np.deg2rad(angle)) * n / 2
    c = n // 2
    cv2.line(kernel, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0)
    return cv2.filter2D(image, -1, kernel / kernel.sum())


def test_blur_lowers_sharpness(sharp):
    a, b = extract(sharp), extract(cv2.GaussianBlur(sharp, (0, 0), 5))
    assert b["sharpest_region"] < a["sharpest_region"]
    assert b["fine_detail"] < a["fine_detail"]
    assert b["reblur"] > a["reblur"]


@pytest.mark.parametrize("angle", [0, 30, 90, 135])
def test_finds_the_shake_direction(sharp, angle):
    defocused, shaken = extract(cv2.GaussianBlur(sharp, (0, 0), 5)), extract(shake(sharp, 25, angle))
    assert shaken["direction_agreement"] > 0.8 > defocused["direction_agreement"]
    difference = abs(shaken["shake_angle"] - angle) % 180
    assert min(difference, 180 - difference) <= 15


def test_small_photos_are_not_enlarged():
    assert to_gray(np.zeros((200, 300, 3), np.uint8)).shape == (200, 300)
    assert to_gray(np.zeros((3024, 4032, 3), np.uint8)).shape == (378, 504)


@pytest.mark.parametrize("size", [(400, 400), (50, 700), (30, 30)])
def test_flat_and_odd_shapes(size):
    measured = extract(np.full((*size, 3), 128, np.uint8))
    assert all(np.isfinite(measured[f]) for f in FEATURES)
