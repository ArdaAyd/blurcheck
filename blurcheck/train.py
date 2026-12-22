"""Tunes and trains the models, evaluates them, and saves the chosen one.

Usage:   python -m blurcheck.train
Reads:   data/features.csv
Writes:  model/blurcheck.joblib       the model the web app loads
         model/results.json           every number used in the report and the README
         app/static/model.json        the same model as plain numbers, for the live preview in the browser
"""
import json
import os
import pickle
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from blurcheck.features import BLOCK, FEATURES, MAX_SIDE
from blurcheck.predict import MIN_CONFIDENCE, ROOT

LABELS = ["sharp", "defocus", "motion"]
SEED = 42
TEST_SCENES = 70
BASELINE = "Single threshold"


def load():
    d = pd.read_csv(os.path.join(ROOT, "data", "features.csv"))
    return d[d.error.isna()].reset_index(drop=True)


def split(d):
    """Holds out 70 scenes for testing. The three photos of a scene always stay on the same side."""
    scenes = np.sort(d.scene.unique())
    test = np.random.default_rng(SEED).choice(scenes, TEST_SCENES, replace=False)
    held_out = d.scene.isin(test)
    return d[~held_out].reset_index(drop=True), d[held_out].reset_index(drop=True)


def folds(d):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d, d.label, d.scene))


def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def candidates():
    """Every algorithm with the settings to try, ordered from simple to complex."""
    return {
        "Logistic regression": (scaled(LogisticRegression(max_iter=5000)),
                                {"model__alpha": [100, 10, 1, 0.1, 0.01, 0.001, 0.0001]}),
        "KNN": (scaled(KNeighborsClassifier()),
                {"model__n_neighbors": [3, 5, 9, 15, 25, 35], "model__weights": ["uniform", "distance"],
                 "model__p": [1, 2]}),
        "Decision tree": (scaled(DecisionTreeClassifier(random_state=SEED)),
                          {"model__criterion": ["gini", "entropy"], "model__max_depth": [2, 3, 4, 5, 7, None],
                           "model__min_samples_leaf": [1, 5, 10, 20]}),
        "Random forest": (scaled(RandomForestClassifier(200, random_state=SEED)),
                          {"model__max_depth": [4, 7, None], "model__min_samples_leaf": [1, 3, 10],
                           "model__max_features": [1, 2]}),
        "SVM (RBF)": (scaled(SVC(random_state=SEED)),
                      {"model__C": [0.3, 1, 3, 10, 30], "model__gamma": [0.03, 0.1, 0.25, 0.5, 1]}),
    }


def clean(params):
    return {k.replace("model__", ""): v for k, v in params.items()}


def single_threshold():
    """Baseline: two cut-offs on the variance of the Laplacian."""
    return DecisionTreeClassifier(max_depth=2, max_leaf_nodes=3, random_state=SEED)


def prediction_time(model, x):
    x, times = x.iloc[[0]], []
    for _ in range(200):
        start = time.perf_counter()
        model.predict(x)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def scores(y, p):
    return {"test": float((p == y).mean()), "test_f1": float(f1_score(y, p, average="macro")),
            "test_sharp_or_not": float(((p == "sharp") == (y == "sharp")).mean())}


def main():
    d = load()
    train, test = split(d)
    cv = folds(train)
    X, y, Xt, yt = train[FEATURES], train.label, test[FEATURES], test.label
    print(f"train {train.scene.nunique()} scenes / {len(train)} photos, test {test.scene.nunique()} scenes / {len(test)} photos")

    L = ["laplacian_variance"]
    p = cross_val_predict(single_threshold(), train[L], y, cv=cv)
    baseline = single_threshold().fit(train[L], y)
    results = {BASELINE: {
        "cv": float((p == y).mean()), "cv_std": float(np.std([(p[te] == y[te]).mean() for _, te in cv])),
        "train": float(baseline.score(train[L], y)), **scores(yt, baseline.predict(test[L])), "params": {}, "tried": 0}}

    models = {}
    for name, (model, grid) in candidates().items():
        start = time.time()
        search = GridSearchCV(model, grid, cv=cv, scoring="accuracy", n_jobs=-1, return_train_score=True).fit(X, y)
        i, best = search.best_index_, search.best_estimator_
        models[name] = best
        results[name] = {
            "cv": float(search.best_score_), "cv_std": float(search.cv_results_["std_test_score"][i]),
            "train": float(search.cv_results_["mean_train_score"][i]), **scores(yt, best.predict(Xt)),
            "params": clean(search.best_params_), "tried": len(search.cv_results_["params"]),
            "size_kb": len(pickle.dumps(best)) / 1024, "predict_ms": prediction_time(best, Xt)}
        print(f"{name:20s} CV {results[name]['cv']:.3f} ± {results[name]['cv_std']:.3f}  {clean(search.best_params_)}  ({time.time() - start:.0f} s)")

    # Selection rule: the simplest model within one standard error of the best one
    top = max(models, key=lambda n: results[n]["cv"])
    limit = results[top]["cv"] - results[top]["cv_std"] / np.sqrt(len(cv))
    chosen = next(n for n in models if results[n]["cv"] >= limit)
    model = models[chosen]
    print(f"best CV: {top}, limit {limit:.3f}, chosen: {chosen}")

    pt, confidence = model.predict(Xt), model.predict_proba(Xt).max(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(yt, pt, labels=LABELS, average=None)
    by_device = cross_val_predict(model, X, y, cv=list(GroupKFold(10).split(X, y, train.device)))
    summary = {
        "chosen": chosen, "best_cv": top, "selection_limit": float(limit),
        "train_scenes": int(train.scene.nunique()), "train_photos": len(train),
        "test_scenes": int(test.scene.nunique()), "test_photos": len(test), "devices": int(d.device.nunique()),
        "models": results,
        "confusion": confusion_matrix(yt, pt, labels=LABELS).tolist(),
        "confusion_baseline": confusion_matrix(yt, baseline.predict(test[L]), labels=LABELS).tolist(),
        "per_class": {c: {"precision": float(a), "recall": float(b), "f1": float(f)} for c, a, b, f in zip(LABELS, precision, recall, f1)},
        "unseen_devices": float((by_device == y).mean()),
        "unsure": [{"threshold": t, "answered": float((confidence >= t).mean()),
                    "accuracy": float((pt == yt)[confidence >= t].mean())} for t in (0, 0.5, 0.6, 0.7, 0.8, 0.9)],
    }
    with open(os.path.join(ROOT, "model", "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    joblib.dump({"model": model, "features": FEATURES}, os.path.join(ROOT, "model", "blurcheck.joblib"))
    if chosen == "Logistic regression":
        scale, lr = model["scale"], model["model"]
        with open(os.path.join(ROOT, "app", "static", "model.json"), "w", encoding="utf-8") as f:
            json.dump({"labels": list(lr.classes_), "features": FEATURES, "max_side": MAX_SIDE, "block": BLOCK,
                       "min_confidence": MIN_CONFIDENCE, "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
                       "weights": lr.coef_.tolist(), "bias": lr.intercept_.tolist()}, f, indent=1)
    print("on unseen devices", round(summary["unseen_devices"], 3))


if __name__ == "__main__":
    main()
