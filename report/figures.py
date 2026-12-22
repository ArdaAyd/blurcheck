"""Draws the figures and writes the tables of the report (Turkish), and draws the chart in the README (English).

Usage: python report/figures.py
"""
import json
import os
import sys

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from blurcheck import plots  # noqa: E402
from blurcheck.features import FEATURES  # noqa: E402
from blurcheck.train import BASELINE, LABELS, SEED, candidates, clean, folds, load, scaled, split  # noqa: E402

FIGURES = os.path.join(ROOT, "report", "figures")
MODELS = {BASELINE: "Tek eşik", "Logistic regression": "Lojistik regresyon", "Decision tree": "Karar ağacı"}
HOW = {                    # how each algorithm decides, in one sentence
    "Logistic regression": "Her sınıf için ölçülerin ağırlıklı toplamını alıp olasılığa çeviriyor.",
    "KNN": "Fotoğrafa en çok benzeyen $k$ eğitim fotoğrafını bulup oylama yapıyor.",
    "Decision tree": "Arka arkaya evet/hayır soruları soruyor, her adımda sınıfları en iyi ayıran soruyu seçiyor.",
    "Random forest": "Fotoğrafların ve ölçülerin rastgele parçalarıyla 200 ağaç kurup oylarını birleştiriyor.",
    "SVM (RBF)": "Sınıflar arasında en geniş boşluğu bırakan sınırı arıyor. RBF kernel ile sınır eğri olabiliyor.",
}
SETTINGS = {               # setting -> (short name, long name, names of its values)
    "alpha": ("alpha", "alpha (düzenlileştirme)", {}),
    "n_neighbors": ("k", "k (komşu sayısı)", {}),
    "weights": ("oylar", "oylar", {"uniform": "eşit", "distance": "yakınlığa göre"}),
    "p": ("uzaklık", "uzaklık", {1: "Manhattan", 2: "Öklid"}),
    "criterion": ("ölçüt", "ölçüt", {"gini": "Gini", "entropy": "entropi"}),
    "max_depth": ("derinlik", "derinlik", {None: "sınırsız"}),
    "min_samples_leaf": ("yaprak", "yaprakta en az fotoğraf", {}),
    "max_features": ("bakılan ölçü", "bölünmede bakılan ölçü", {}),
    "C": ("C", "C (hata cezası)", {}),
    "gamma": ("gamma", "gamma", {}),
}


def value(setting, v):
    return SETTINGS[setting][2].get(v, f"{v}".replace(".", ","))


def curves(train, names=("KNN", "Decision tree"), xlabels=("Number of neighbours (k)", "Depth")):
    """Training and validation accuracy as k and the depth of the tree change."""
    X, y, cv = train[FEATURES], train.label, folds(train)
    k, depth = [1, 3, 5, 9, 15, 25, 35, 50, 75, 100], list(range(1, 13))
    a1, b1 = validation_curve(scaled(KNeighborsClassifier()), X, y, param_name="model__n_neighbors", param_range=k, cv=cv, n_jobs=-1)
    a2, b2 = validation_curve(DecisionTreeClassifier(random_state=SEED), X, y, param_name="max_depth", param_range=depth, cv=cv, n_jobs=-1)
    return {names[0]: (xlabels[0], k, a1.mean(1), b1.mean(1)), names[1]: (xlabels[1], depth, a2.mean(1), b2.mean(1))}


def mistakes(scenes, lang, photos=os.path.join(ROOT, "data", "blur-dataset")):
    """Test photos the model got wrong. Skipped if the dataset has not been downloaded."""
    if not os.path.isdir(photos):
        return None
    _, test = split(load())
    test["predicted"] = joblib.load(os.path.join(ROOT, "model", "blurcheck.joblib"))["model"].predict(test[FEATURES])
    examples = []
    for scene, label in scenes:
        r = test[(test.scene == scene) & (test.label == label)].iloc[0]
        assert r.predicted != r.label
        image = cv2.cvtColor(cv2.imread(os.path.join(photos, r.file)), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        k = min(h, w * 3 // 4)                                     # 4:3 crop from the middle
        image = image[(h - k) // 2:(h + k) // 2, (w - k * 4 // 3) // 2:(w + k * 4 // 3) // 2]
        examples.append((cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA), r.label, r.predicted))
    return plots.mistakes(examples, lang)


def write_table(name, rows):
    with open(os.path.join(ROOT, "report", name), "w", encoding="utf-8") as f:
        f.write(" \\\\\n".join(rows) + " \\\\\n")


def algorithm_table():
    """How each algorithm works and every value that was tried, straight from the grids in blurcheck/train.py."""
    rows = []
    for name, (_, grid) in candidates().items():
        grid = clean(grid)
        tried = [f"{SETTINGS[k][1]}: " + " · ".join(value(k, v) for v in (sorted(vs, key=lambda v: (v is None, v)) if k == "alpha" else vs))
                 for k, vs in grid.items()]
        rows.append(f"{MODELS.get(name, name)} & {HOW[name]} & {' \\newline '.join(tried)} & {np.prod([len(v) for v in grid.values()])}")
    write_table("algorithm_table.tex", rows)


def model_table(results):
    """Rows of the model table, straight from results.json so that no number is typed by hand."""
    def n(x):
        return plots.number(100 * x, 1, "tr")
    rows = []
    for name, m in results["models"].items():
        best = ", ".join(f"{SETTINGS[k][0]} {value(k, v)}" for k, v in m["params"].items()) or "iki eşik"
        row = [MODELS.get(name, name), best, n(m["train"]), f"{n(m['cv'])} $\\pm$ {n(m['cv_std'])}", n(m["test"]), plots.number(m["test_f1"], 3, "tr")]
        if name == BASELINE:
            rows.append("\\rowcolor{taban} " + " & ".join(f"\\textit{{{c}}}" for c in row))
        elif name == results["chosen"]:
            rows.append(" & ".join(f"\\textbf{{{c}}}" for c in row))
        else:
            rows.append(" & ".join(row))
    write_table("model_table.tex", rows)


def class_table(results):
    """Precision, recall and F1 of the chosen model for every class."""
    names = plots.TEXT["tr"]["labels"]
    write_table("class_table.tex", [" & ".join([names[c]] + [plots.number(results["per_class"][c][k], 3, "tr") for k in ("precision", "recall", "f1")])
                                    for c in LABELS])


def main():
    with open(os.path.join(ROOT, "model", "results.json"), encoding="utf-8") as f:
        results = json.load(f)
    algorithm_table()
    model_table(results)
    class_table(results)
    train, _ = split(load())
    scale = StandardScaler().fit(train[FEATURES])
    km = KMeans(3, n_init=20, random_state=SEED).fit(scale.transform(train[FEATURES]))
    centres = pd.DataFrame(scale.inverse_transform(km.cluster_centers_), columns=FEATURES)
    wrong = [(185, "motion"), (53, "defocus"), (125, "motion"), (279, "defocus"), (64, "sharp"), (256, "defocus")]
    charts = {
        "distributions.pdf": plots.distributions(train, "tr"), "two_features.pdf": plots.two_features(train, centres, "tr"),
        "confusion.pdf": plots.confusion({"Tek eşik": results["confusion_baseline"],
                                          MODELS[results["chosen"]]: results["confusion"]}, "tr"),
        "tuning.pdf": plots.tuning_curves(curves(train, ("KNN", "Karar ağacı"), ("Komşu sayısı (k)", "Derinlik")), "tr"),
        "mistakes_tr.png": mistakes(wrong, "tr"), "features.png": plots.distributions(train),
    }
    for name, figure in charts.items():
        if figure is not None:
            figure.savefig(os.path.join(FIGURES, name), dpi=160)
    photos = [cv2.imread(os.path.join(ROOT, "app", "static", "examples", f"{c}.jpg")) for c in ("sharp", "defocus", "motion")]
    gap = np.full((photos[0].shape[0], 24, 3), 255, np.uint8)
    cv2.imwrite(os.path.join(FIGURES, "three_photos.jpg"), np.hstack([photos[0], gap, photos[1], gap, photos[2]]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
