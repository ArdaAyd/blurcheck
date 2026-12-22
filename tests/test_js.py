"""Does the browser version give the same numbers as Python?"""
import json
import os
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from blurcheck.predict import ROOT, BlurChecker

EXAMPLES = os.path.join(ROOT, "app", "static", "examples")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_matches_python(tmp_path):
    checker, expected = BlurChecker(), []
    images = {n: cv2.imread(os.path.join(EXAMPLES, n + ".jpg")) for n in ("sharp", "defocus", "motion")}
    images["small_portrait"] = images["sharp"][:500, 100:400]                   # not shrunk
    images["odd_size"] = cv2.resize(images["motion"], (1537, 1153))             # does not divide evenly
    images["noise"] = np.random.default_rng(0).integers(0, 255, (400, 640, 3), dtype=np.uint8)
    for name, image in images.items():
        cv2.cvtColor(image, cv2.COLOR_BGR2RGBA).tofile(tmp_path / f"{name}.rgba")
        r = checker.check(image)
        expected.append({"name": name, "w": image.shape[1], "h": image.shape[0], "features": r["features"], "probabilities": r["probabilities"]})
    (tmp_path / "expected.json").write_text(json.dumps(expected))
    output = subprocess.run(["node", os.path.join(ROOT, "tests", "run_browser_version.mjs"), str(tmp_path)],
                            capture_output=True, text=True, check=True).stdout
    for python, browser in zip(expected, json.loads(output)):
        for f, v in python["features"].items():
            assert browser["features"][f] == pytest.approx(v, abs=2e-3), (python["name"], f)
        for label, v in python["probabilities"].items():
            assert browser["probabilities"][label] == pytest.approx(v, abs=2e-3), (python["name"], label)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_movement_between_frames(tmp_path):
    """The live camera has to notice a moving picture, but not noise or a change of brightness."""
    photo = cv2.resize(cv2.imread(os.path.join(EXAMPLES, "sharp.jpg")), (1400, 840))
    noise = np.random.default_rng(1).normal(0, 12, (2, 720, 1280, 3))

    def frame(right=0, down=0, brighter=0, n=0):
        part = photo[60 + down:780 + down, 60 + right:1340 + right].astype(np.float32)
        return np.clip(part + brighter + noise[n], 0, 255).astype(np.uint8)

    frames = {"start": frame(), "same": frame(n=1), "brighter": frame(brighter=8, n=1),
              "right_10": frame(right=10, n=1), "down_10": frame(down=10, n=1), "right_40": frame(right=40, n=1)}
    for name, image in frames.items():
        cv2.cvtColor(image, cv2.COLOR_BGR2RGBA).tofile(tmp_path / f"{name}.rgba")
    output = subprocess.run(["node", os.path.join(ROOT, "tests", "run_movement.mjs"), str(tmp_path), "1280", "720", *frames],
                            capture_output=True, text=True, check=True).stdout
    moved = json.loads(output)                                                  # in pixels of the 1280 pixel wide frame
    assert moved["same"] < 1.5 and moved["brighter"] < 3
    assert moved["right_10"] == pytest.approx(10, rel=0.35)
    assert moved["down_10"] == pytest.approx(10, rel=0.35)
    assert moved["right_40"] > 15
