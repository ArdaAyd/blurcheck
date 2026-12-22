"""Charts for the report (Turkish) and the README (English)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

COLORS = {"sharp": "#00b894", "defocus": "#257de0", "motion": "#f47230"}
TEXT = {
    "en": {
        "labels": {"sharp": "Sharp", "defocus": "Out of focus", "motion": "Camera shake"},
        "features": {"sharpest_region": "Sharpest region (log)", "fine_detail": "Fine detail (log)", "reblur": "Reblur",
                     "direction_agreement": "Direction agreement"},
        "centre": "K-means centre", "answer": "Predicted", "truth": "Actual", "train": "Training", "cv": "Cross-validation",
        "accuracy": "Accuracy (%)", "percent": "{}%", "actual": "Actual: {}\nModel: {}",
    },
    "tr": {
        "labels": {"sharp": "Net", "defocus": "Odak kaçmış", "motion": "El titremiş"},
        "features": {"sharpest_region": "En net bölge (log)", "fine_detail": "İnce ayrıntı (log)",
                     "reblur": "Yeniden bulanıklaştırma", "direction_agreement": "Yön tutarlılığı"},
        "centre": "K-means merkezi", "answer": "Modelin cevabı", "truth": "Gerçek", "train": "Eğitim", "cv": "Çapraz doğrulama",
        "accuracy": "Doğruluk (%)", "percent": "%{}", "actual": "Gerçek: {}\nModel: {}",
    },
}
INK, MUTED, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"])

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "text.hinting": "no_hinting", "text.hinting_factor": 1,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "pdf.fonttype": 42, "figure.dpi": 130,
})


def number(x, digits=1, lang="en"):
    text = f"{x:.{digits}f}"
    return text.replace(".", ",") if lang == "tr" else text


def _ticks(lang, *axes):
    if lang == "tr":
        for a in axes:
            a.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def distributions(d, lang="en"):
    """How the four features are spread within each class."""
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.2), constrained_layout=True)
    for ax, (f, name) in zip(axes, t["features"].items()):
        grid = np.linspace(*np.percentile(d[f], [0.5, 99.5]), 60)
        for c in COLORS:
            v = d[f][d.label == c].to_numpy()
            width = 1.06 * v.std() * len(v) ** -0.2
            y = np.exp(-0.5 * ((grid[:, None] - v) / width) ** 2).mean(axis=1)
            ax.fill_between(grid, y, color=COLORS[c], alpha=0.12, lw=0)
            ax.plot(grid, y, color=COLORS[c], label=t["labels"][c])
        ax.set(title=name, yticks=[], ylim=(0, None))
        ax.spines["left"].set_visible(False)
        _ticks(lang, ax.xaxis)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return fig


def two_features(d, centres=None, lang="en"):
    """Three groups with only two features, optionally with the centres K-means found."""
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(4.7, 3.5), constrained_layout=True)
    for c in COLORS:
        k = d[d.label == c]
        ax.scatter(k.direction_agreement, k.reblur, s=20, color=COLORS[c], alpha=0.75, lw=0.6, ec="white", label=t["labels"][c])
    if centres is not None:
        ax.scatter(centres.direction_agreement, centres.reblur, marker="X", s=150, color=INK, ec="white", lw=1.6,
                   label=t["centre"], zorder=5)
    ax.set(xlabel=t["features"]["direction_agreement"], ylabel=t["features"]["reblur"])
    _ticks(lang, ax.xaxis, ax.yaxis)
    ax.grid(True)
    fig.legend(loc="outside upper center", ncols=4, handletextpad=0.2, columnspacing=1.1)
    return fig


def confusion(matrices, lang="en"):
    """Confusion matrices side by side. Rows are the actual class, columns the prediction."""
    t = TEXT[lang]
    fig, axes = plt.subplots(1, len(matrices), figsize=(3.3 * len(matrices), 3.0), constrained_layout=True)
    names = [n.replace(" ", "\n", 1) for n in t["labels"].values()]
    for i, (ax, (name, m)) in enumerate(zip(np.atleast_1d(axes), matrices.items())):
        m = np.asarray(m)
        ax.imshow(m, cmap=BLUES, vmin=0, vmax=m.sum(axis=1).max())
        for (r, c), v in np.ndenumerate(m):
            ax.text(c, r, v, ha="center", va="center", fontsize=13, color="white" if v > 40 else INK)
        ax.set(title=f"{name}: {t['percent'].format(number(100 * np.trace(m) / m.sum(), 1, lang))}",
               xticks=range(3), yticks=range(3), xlabel=t["answer"])
        ax.set_xticklabels(names)
        ax.set_yticklabels(names if i == 0 else [])
        if i == 0:
            ax.set_ylabel(t["truth"])
        for k in (0.5, 1.5):
            ax.axhline(k, color="white", lw=2)
            ax.axvline(k, color="white", lw=2)
        for s in ax.spines.values():
            s.set_visible(False)
    return fig


def tuning_curves(curves, lang="en"):
    """curves: {title: (x label, x, training, validation)}. The wider the gap, the more the model memorises."""
    t = TEXT[lang]
    fig, axes = plt.subplots(1, len(curves), figsize=(3.7 * len(curves), 2.5), constrained_layout=True, sharey=True)
    for ax, (name, (xlabel, x, training, validation)) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(x, 100 * np.asarray(training), color=MUTED, label=t["train"])
        ax.plot(x, 100 * np.asarray(validation), color=BLUE, label=t["cv"])
        i = int(np.argmax(validation))
        ax.scatter(x[i], 100 * validation[i], s=48, color=BLUE, ec="white", lw=2, zorder=5)
        ax.annotate(t["percent"].format(number(100 * validation[i], 1, lang)), (x[i], 100 * validation[i]), (0, -15),
                    textcoords="offset points", ha="center")
        ax.set(title=name, xlabel=xlabel)
        ax.grid(axis="y")
    np.atleast_1d(axes)[0].set_ylabel(t["accuracy"])
    np.atleast_1d(axes)[0].legend(loc="lower right")
    return fig


def mistakes(examples, lang="en"):
    """examples: [(RGB image, actual class, predicted class)]"""
    t = TEXT[lang]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), constrained_layout=True)
    for ax, (image, actual, predicted) in zip(axes.flat, examples):
        ax.imshow(image)
        ax.set_title(t["actual"].format(t["labels"][actual], t["labels"][predicted]), fontsize=8.5, fontweight="normal")
        ax.axis("off")
    return fig
