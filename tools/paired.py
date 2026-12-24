"""Reproduce the report's paired bootstrap and overlap strata without model inference."""
import csv
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1] / "runs/full"
out = root / "balanced42"
ref = root / "autodl42/evaluation/test_2000_svm-bilstm-bert-bert_swap-qwen/bert.jsonl"
rows = list(csv.DictReader((out / "test_selected.csv").read_text().splitlines()))
base = [json.loads(line) for line in ref.read_text(encoding="utf-8").splitlines()]
assert len(rows) == len(base) == 2000
assert all((r["id"], int(r["y"])) == (b["id"], b["y"]) for r, b in zip(rows, base))
cut = json.loads((root / "fast_bert/bert_swap/info.json").read_text())["threshold"]
y = np.array([b["y"] for b in base])
pred = np.array([int(r["pred"]) for r in rows])
ix = np.random.default_rng(42).integers(0, len(rows), (5000, len(rows)), dtype=np.int32)


def values(p):
    acc = (p == y)[ix].mean(axis=1)
    f1 = 2 * (p*y)[ix].sum(axis=1) / (p+y)[ix].sum(axis=1)
    return np.array([acc, f1])


report = {"seed": 42, "iterations": 5000, "comparisons": {}, "overlap": []}
current = values(pred)
for name, alt in [
    ("bert", np.array([b["pred"] for b in base])),
    ("fast_bert", np.array([int(float(r["bert"]) >= cut) for r in rows])),
]:
    ci = np.percentile((current-values(alt))*100, [2.5, 97.5], axis=1)
    report["comparisons"][name] = dict(
        fixed=int(((pred == y) & (alt != y)).sum()),
        lost=int(((pred != y) & (alt == y)).sum()),
        acc_ci_pp=ci[:, 0].tolist(), f1_ci_pp=ci[:, 1].tolist(),
    )
j = np.array([b["jaccard"] for b in base])
for left in [0, .25, .5, .75]:
    group = (j >= left) & ((j < left+.25) | (left == .75))
    report["overlap"].append(dict(
        lower=left, n=int(group.sum()), positive=int(y[group].sum()),
        fp=int((pred[group] > y[group]).sum()), fn=int((pred[group] < y[group]).sum())
    ))
(out / "paired.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
