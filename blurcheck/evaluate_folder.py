"""Tries the model on photos outside the dataset.

1) Your own photos, sorted into the subfolders sharp/, defocus/ and motion/:
       python -m blurcheck.evaluate_folder my_photos
2) A plain folder of sharp photos. Out-of-focus and shaken copies are made from each of them,
   and the results are listed by blur size:
       python -m blurcheck.evaluate_folder sharp_photos
"""
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

from blurcheck.predict import BlurChecker
from blurcheck.train import LABELS

EXTENSIONS = (".jpg", ".jpeg", ".png")


def defocus(image, radius):
    """A disc-shaped kernel imitates what a lens does to things that are out of focus."""
    n = int(np.ceil(radius)) * 2 + 3
    y, x = np.mgrid[:n, :n] - n // 2
    kernel = np.clip(radius + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)


def shake(image, length, angle):
    """Averaging along a straight line imitates a hand that moves while the photo is taken."""
    n = (int(np.ceil(length)) | 1) + 2
    kernel, c = np.zeros((n, n), np.float32), n // 2
    for t in np.linspace(-0.5, 0.5, 8 * n):
        x, y = c + np.cos(angle) * length * t, c + np.sin(angle) * length * t
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for i, j, w in ((y0, x0, (1 - fx) * (1 - fy)), (y0, x0 + 1, fx * (1 - fy)),
                        (y0 + 1, x0, (1 - fx) * fy), (y0 + 1, x0 + 1, fx * fy)):
            if 0 <= i < n and 0 <= j < n:
                kernel[i, j] += w
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)


def synthetic_copies(image, seed):
    """Sharp, defocused and shaken versions of a photo whose long side is 1024 pixels."""
    rng = np.random.default_rng(100 + seed)
    ratio = 1024 / max(image.shape[:2])
    if ratio < 1:
        image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    versions = [("sharp", 0, image)] + [("defocus", r, defocus(image, r)) for r in (1.5, 2, 3, 5)]
    versions += [("motion", n, shake(image, n, rng.uniform(0, np.pi))) for n in (6, 9, 12, 22)]
    for label, size, x in versions:                     # add camera noise and JPEG artefacts
        x = np.clip(x.astype(np.float32) + rng.normal(0, 2, x.shape), 0, 255).astype(np.uint8)
        yield label, size, cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], 1)


def main(folder):
    checker, rows = BlurChecker(), []
    real = all(os.path.isdir(os.path.join(folder, label)) for label in LABELS)
    if real:
        files = [(label, f) for label in LABELS for f in sorted(glob.glob(os.path.join(folder, label, "*")))]
    else:
        files = [("sharp", f) for f in sorted(glob.glob(os.path.join(folder, "*")))]
    for i, (label, path) in enumerate((c, f) for c, f in files if f.lower().endswith(EXTENSIONS)):
        image = cv2.imread(path)
        if image is None:
            print("could not open:", path)
            continue
        for actual, size, x in ([(label, 0, image)] if real else synthetic_copies(image, i)):
            rows.append({"file": os.path.basename(path), "actual": actual, "size": size,
                         "predicted": checker.check(x).get("closest", "unsure")})
    d = pd.DataFrame(rows)
    if d.empty:
        sys.exit("No photos found in that folder.")
    print("real photos" if real else "synthetic blur", "|", d.file.nunique(), "files")
    print(pd.crosstab(d.actual if real else [d.actual, d["size"]], d.predicted).to_string())
    print(f"accuracy {(d.actual == d.predicted).mean():.3f}")
    b = d[(d.actual != "sharp") & (d.predicted != "sharp")]
    print(f"right about the kind of blur, when it noticed blur: {(b.actual == b.predicted).mean():.3f} ({len(b)} photos)")
    if real:
        wrong = d[d.actual != d.predicted]
        print("no mistakes" if wrong.empty else wrong.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
