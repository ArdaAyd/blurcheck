"""Loads the trained model and turns a photo into a verdict with reasons. Used by the web app."""
import os
import time

import joblib
import numpy as np
import pandas as pd

from blurcheck.features import extract

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_CONFIDENCE = 0.60      # below this the answer is "unsure"
MIN_SIDE = 160             # photos with a shorter side than this are not judged
MIN_CONTRAST = 4.0         # neither are almost flat ones (covered lens, blank wall)

REASONS = {                # (feature, is it above average?) -> sentence shown to the user
    ("sharpest_region", True): "Its sharpest areas have crisp edges.",
    ("sharpest_region", False): "Even its sharpest area has soft edges.",
    ("fine_detail", True): "Most of the fine detail is still there.",
    ("fine_detail", False): "The fine detail is gone.",
    ("reblur", True): "Blurring it again barely changes it, so it is already blurry.",
    ("reblur", False): "Blurring it again changes it a lot, so there was plenty of detail to lose.",
    ("direction_agreement", True): "Detail is smeared in the same direction all over the photo.",
    ("direction_agreement", False): "Detail is not smeared in any one direction.",
}


class BlurChecker:
    def __init__(self, path=os.path.join(ROOT, "model", "blurcheck.joblib")):
        saved = joblib.load(path)
        self.model, self.features = saved["model"], saved["features"]

    def check(self, image, still=False):
        """Verdict for one photo, given as an OpenCV BGR array.

        still: the live camera compared two frames and saw no movement, which rules out camera shake.
        """
        start = time.perf_counter()
        if min(image.shape[:2]) < MIN_SIDE:
            return {"label": "unsure", "reasons": [f"This photo is too small. Its short side should be at least {MIN_SIDE} pixels."]}
        measured = extract(image)
        if measured["contrast"] < MIN_CONTRAST:
            return {"label": "unsure", "reasons": ["This photo is almost one flat colour, so there is no detail to look at."]}

        x = pd.DataFrame([measured])[self.features]
        probabilities = dict(zip(self.model.classes_, self.model.predict_proba(x)[0].tolist()))
        best = max(probabilities, key=probabilities.get)
        looked_like_shake = still and best == "motion"
        if still:
            probabilities["motion"] = 0.0
            rest = sum(probabilities.values()) or 1.0
            probabilities = {label: p / rest for label, p in probabilities.items()}
            best = max(probabilities, key=probabilities.get)
        reasons = self.explain(best, self.model["scale"].transform(x)[0])
        if looked_like_shake:
            reasons.append("The camera was not moving, so it is not shake.")
        return {
            "label": best if probabilities[best] >= MIN_CONFIDENCE else "unsure",
            "closest": best,
            "probabilities": probabilities,
            "features": {f: measured[f] for f in self.features},
            "shake_angle": measured["shake_angle"],
            "reasons": reasons,
            "elapsed_ms": (time.perf_counter() - start) * 1000,
        }

    def explain(self, label, z, count=2):
        """The features that speak most for this label compared with the other two, as sentences."""
        weights = self.model["model"].coef_
        k = list(self.model.classes_).index(label)
        support = (weights[k] - np.delete(weights, k, axis=0).mean(axis=0)) * z
        order = [i for i in np.argsort(-support) if support[i] > 0][:count]
        return [REASONS[(self.features[i], bool(z[i] > 0))] for i in order]
