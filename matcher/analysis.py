"""Paired test statistics and export of publication-ready tables and plots."""

import csv
import numpy as np
from sklearn.metrics import confusion_matrix
from .base import metrics, jaccard, gold, save, rows


def compare(data, pred, reverse, low, high):
    y = gold(data)
    a, b = np.asarray(pred), np.asarray(reverse)
    overlap = np.array([jaccard(r["a"], r["b"]) for r in data])
    hard_neg = (y == 0) & (overlap >= high)
    hard_pos = (y == 1) & (overlap <= low)
    tn, fp, fn, tp = confusion_matrix(y, a, labels=[0, 1]).ravel()

    def group(mask):
        n = int(mask.sum())
        err = int(((a != y) & mask).sum())
        return dict(count=n, errors=err, error_rate=err / n if n else None)

    return dict(
        **metrics(y, a),
        reverse=metrics(y, b),
        n=len(data),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        flip_rate=float(np.mean(a != b)),
        flip_count=int((a != b).sum()),
        correct_to_wrong=int(((a == y) & (b != y)).sum()),
        wrong_to_correct=int(((a != y) & (b == y)).sum()),
        both_correct=float(np.mean((a == y) & (b == y))),
        high_overlap_negatives=group(hard_neg),
        low_overlap_positives=group(hard_pos),
        training_overlap_quartiles=[float(low), float(high)],
    )


def cutoffs(quick):
    train = rows("train", quick)
    return np.quantile([jaccard(r["a"], r["b"]) for r in train], [0.25, 0.75])


def charts(dest, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 1.8 + len(names) * 0.7), layout="constrained")
    for ax, key, label, color in zip(
        axes, ["f1", "flip_rate"], ["Positive-class F1", "Swap flip rate"], ["#176F72", "#C16833"]
    ):
        v = [results[n][key] for n in names]
        bars = ax.barh(names, v, color=color, height=0.57)
        ax.set_title(label, loc="left", pad=14, fontweight="bold")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.set_xlim(0, 1.18 if key == "f1" else max(0.1, max(v) * 1.35))
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{x:.1%}" for x in v], padding=4)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
    fig.savefig(dest / "comparison.png", dpi=180, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    fig, axs = plt.subplots(
        1, len(names), figsize=(3.2 * len(names), 3.3), squeeze=False, layout="constrained"
    )
    for title, ax in zip(names, axs[0]):
        r = results[title]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=r["n"] * 0.75)
        for (i, j), val in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > r["n"] * 0.4 else "black",
            )
        ax.set(xticks=[0, 1], yticks=[0, 1], title=title, xlabel="Predicted", ylabel="True")
    fig.savefig(dest / "confusion.png", dpi=180, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


def export(dest, results):
    save(dest / "results.json", results)
    fields = [
        "model",
        "split",
        "n",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "flip_rate",
        "both_correct",
        "correct_to_wrong",
        "wrong_to_correct",
        "tn",
        "fp",
        "fn",
        "tp",
        "threshold",
        "device",
        "batch_size",
        "median_single_ms",
        "train_seconds",
        "eval_peak_mib",
        "coverage",
    ]
    with (dest / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        out.writeheader()
        for name, r in results.items():
            out.writerow(dict(model=name, **r))
    charts(dest, results)
