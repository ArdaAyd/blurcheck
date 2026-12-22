"""Turns a photo into 4 numbers that describe how, and how badly, it is blurred.

sharpest_region       How crisp are the crispest areas? High for sharp photos.
fine_detail           How much very fine detail is there, relative to slightly coarser detail?
reblur                How little does the photo change when it is blurred again? High if already blurry.
direction_agreement   Is detail missing in the same direction everywhere? High for camera shake.

Training and the web app both use this module. The live preview runs the same computation in
the browser, see app/static/blur.js.
"""
import cv2
import numpy as np

MAX_SIDE = 512                                     # photos are reduced to at most this size, never enlarged
BLOCK = 64                                         # side of the squares that are looked at one by one
ANGLES = np.deg2rad(np.arange(0, 180, 15))         # 12 directions
EPS = 1e-6

FEATURES = ["sharpest_region", "fine_detail", "reblur", "direction_agreement"]


def to_gray(image, max_side=MAX_SIDE):
    """Grayscale copy, shrunk by a whole factor so that its long side is at most max_side.

    Whole factors (2, 3, 4...) make shrinking much faster. Small photos are not enlarged,
    because enlarging softens them and the model would mistake that for blur.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    factor = int(np.ceil(max(h, w) / max_side))
    if factor > 1:
        gray = cv2.resize(gray[:h // factor * factor, :w // factor * factor], (w // factor, h // factor),
                          interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32)


def block_means(values):
    """Mean of every 64x64 square."""
    h, w = values.shape
    rows, cols = max(1, h // BLOCK), max(1, w // BLOCK)
    cropped = values[:rows * min(BLOCK, h), :cols * min(BLOCK, w)]
    return cv2.resize(cropped, (cols, rows), interpolation=cv2.INTER_AREA).ravel()


def sharpest_region(gray):
    """Variance of the Laplacian measures edge sharpness. Take the 90th percentile over the squares."""
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    variance = block_means(laplacian * laplacian) - block_means(laplacian) ** 2
    return float(np.percentile(variance, 90))


def mean_square_difference(a, b):
    return cv2.norm(a, b, cv2.NORM_L2SQR) / a.size


def reblur(gray):
    """Crete-Roffet et al. (2007): blurring an already blurry photo hardly changes it."""
    results = []
    for g in (gray, gray.T.copy()):                                   # horizontally and vertically
        before = np.abs(np.diff(g, axis=1))
        after = np.abs(np.diff(cv2.blur(g, (9, 1)), axis=1))
        lost = np.maximum(0, before - after).sum()
        results.append(1 - lost / (before.sum() + EPS))
    return float(max(results))


def directional_energy(gray):
    """Mean squared brightness change along each of the 12 directions, per square (direction x square)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    xx, xy, yy = block_means(gx * gx), block_means(gx * gy), block_means(gy * gy)
    cos, sin = np.cos(ANGLES)[:, None], np.sin(ANGLES)[:, None]
    return xx * cos**2 + 2 * xy * cos * sin + yy * sin**2, xx + yy


def direction_agreement(fine, coarse):
    """Camera shake wipes out detail along the direction of motion, and that direction is the same everywhere.

    Finds the direction in which each square lost the most fine detail, then measures how much the
    squares agree: 0 means scattered, 1 means all the same. Also returns the shared direction in degrees.
    """
    e_fine, _ = directional_energy(fine)
    e_coarse, strength = directional_energy(coarse)
    kept = e_fine / (e_coarse + 0.05)
    lost_direction = ANGLES[kept.argmin(axis=0)]
    weight = (1 - kept.min(axis=0) / (kept.max(axis=0) + EPS)) * np.sqrt(strength)
    total = (weight * np.exp(2j * lost_direction)).sum()              # 0 and 180 degrees are the same direction
    return float(abs(total) / (weight.sum() + EPS)), float(np.rad2deg(np.angle(total)) / 2 % 180)


def extract(image, max_side=MAX_SIDE):
    """The 4 numbers the model uses, plus the shake angle and the contrast, which are only shown or checked."""
    gray = to_gray(image, max_side)
    s1, s2, s4 = (cv2.GaussianBlur(gray, (0, 0), s) for s in (1, 2, 4))
    agreement, angle = direction_agreement(s1, s4)
    return {
        "sharpest_region": float(np.log(sharpest_region(gray) + 1e-2)),
        "fine_detail": float(np.log(mean_square_difference(gray, s1) / (mean_square_difference(s1, s2) + EPS) + 1e-2)),
        "reblur": reblur(gray),
        "direction_agreement": agreement,
        "shake_angle": angle,
        "contrast": float(gray.std()),
    }


def laplacian_variance(image, max_side=MAX_SIDE):
    """The classic single-number sharpness score, used as the baseline."""
    return float(cv2.Laplacian(to_gray(image, max_side), cv2.CV_32F).var())
