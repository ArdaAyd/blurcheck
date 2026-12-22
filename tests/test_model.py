"""Does the split leak, and are the saved numbers the ones the model really gives?"""
import json
import os

import joblib

from blurcheck.features import FEATURES
from blurcheck.predict import ROOT
from blurcheck.train import LABELS, folds, load, split


def test_no_scene_on_both_sides():
    train, test = split(load())
    assert not set(train.scene) & set(test.scene)
    for part in (train, test):
        assert (part.groupby("scene").label.nunique() == 3).all()
        assert part.label.value_counts().nunique() == 1
    for a, b in folds(train):
        assert not set(train.scene[a]) & set(train.scene[b])


def test_saved_results_are_real():
    _, test = split(load())
    model = joblib.load(os.path.join(ROOT, "model", "blurcheck.joblib"))["model"]
    with open(os.path.join(ROOT, "model", "results.json"), encoding="utf-8") as f:
        results = json.load(f)
    p = model.predict(test[FEATURES])
    assert abs((p == test.label).mean() - results["models"][results["chosen"]]["test"]) < 1e-9
    for i, a in enumerate(LABELS):
        for j, b in enumerate(LABELS):
            assert ((test.label == a) & (p == b)).sum() == results["confusion"][i][j]
