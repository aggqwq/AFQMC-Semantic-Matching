"""Build the private per-pair CSVs required by Gradio, from frozen evaluations."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs/full"
OUT = ROOT / "balanced42"
RULE = "two_fast_mean_sym"


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def pairs(run, split, n):
    path = ROOT / run / "evaluation" / f"{split}_{n}_bert_swap/bert_swap.jsonl"
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def export(plan, split, n):
    report = read_json(OUT / f"{split}.json")
    cut = plan["rules"][RULE]["threshold"]
    metrics = report["calibrated"][RULE]
    if report["selected"] != plan["selected"] or metrics["threshold"] != cut:
        raise ValueError("Selection mismatch")
    target = OUT / f"{split}_selected.csv"
    temp = target.with_suffix(".csv.tmp")
    tp = fp = fn = count = 0
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow("id y bert bert_rev macbert macbert_rev mean threshold pred".split())
        for b, m in zip(pairs("fast_bert", split, n), pairs("fast_macbert", split, n), strict=True):
            if any(b[k] != m[k] for k in ("id", "y", "a", "b")):
                raise ValueError("Input pair mismatch")
            scores = [r[k] for r in (b, m) for k in ("score", "reverse_score")]
            score = sum(scores) / 4
            if not all(0 <= x <= 1 for x in scores):
                raise ValueError("Invalid score")
            y = b["y"]
            pred = int(score >= cut)
            tp += pred == y == 1
            fp += pred > y
            fn += pred < y
            count += 1
            writer.writerow([b["id"], y, *scores, score, cut, pred])
    if count != n or fp != metrics["fp"] or fn != metrics["fn"] or not math.isclose(
        2 * tp / max(1, 2 * tp + fp + fn), metrics["f1"]
    ):
        raise ValueError(f"Aggregate mismatch: {split}")
    temp.replace(target)
    print(split, n, "TP", tp, "FP", fp, "FN", fn)


if __name__ == "__main__":
    plan = read_json(OUT / "selection.json")
    for split, n in [("val", 4316), ("test", 2000)]:
        export(plan, split, n)
