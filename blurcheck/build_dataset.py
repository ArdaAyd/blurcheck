"""Extracts the features of every photo in the Kaggle "Blur dataset" into one table.

Usage:  python -m blurcheck.build_dataset data/blur-dataset data/features.csv
File names look like <scene>_<device>_<type>.<ext>, where type is S (sharp), F (defocused) or M (motion).
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2

from blurcheck.features import FEATURES, extract, laplacian_variance

LABELS = {"S": "sharp", "F": "defocus", "M": "motion"}
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    scene, _, rest = stem.partition("_")
    device, _, kind = rest.rpartition("_")
    if not scene.isdigit() or kind.upper() not in LABELS:
        return None
    return {"file": path, "scene": int(scene), "device": device.strip().lower(), "label": LABELS[kind.upper()]}


def process(info):
    cv2.setNumThreads(1)
    image = cv2.imread(info["file"], cv2.IMREAD_COLOR)        # applies the EXIF rotation
    if image is None:
        return {**info, "error": "unreadable"}
    h, w = image.shape[:2]
    return {**info, "width": w, "height": h, **extract(image), "laplacian_variance": laplacian_variance(image), "error": ""}


def main(folder, output):
    paths = sorted(os.path.join(root, f) for root, _, files in os.walk(folder) for f in files
                   if f.lower().endswith(EXTENSIONS) and not f.startswith("._"))
    infos = [i for i in map(parse_name, paths) if i]
    print(f"{len(paths)} images, {len(infos)} with a valid name")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(process, infos, chunksize=8))
    for r in rows:
        r["file"] = os.path.relpath(r["file"], folder)
    columns = ["file", "scene", "device", "label", "width", "height", *FEATURES, "shake_angle", "contrast",
               "laplacian_variance", "error"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("unreadable:", sum(bool(r["error"]) for r in rows), "| written:", output)


if __name__ == "__main__":
    main(*sys.argv[1:3])
