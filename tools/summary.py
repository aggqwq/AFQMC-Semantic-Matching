"""Export aggregate metrics only, excluding per-pair predictions."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ("svm", "bilstm", "bert", "bert_swap", "qwen")
FAST = ("fast_bert", "fast_macbert")
KEY = "two_fast_mean_sym"
COLUMNS = ("split model n threshold accuracy precision recall f1 flip_rate "
           "both_correct tn fp fn tp median_single_ms train_seconds eval_peak_mib").split()


def read(name):
    return json.loads(name.read_text(encoding="utf-8-sig"))


def collect(root):
    for split, n in [("val", 4316), ("test", 2000)]:
        directory = root / "balanced42"
        report = read(directory / (split + ".json"))
        support = sum(int(row["y"]) for row in csv.DictReader(
            (directory / (split + "_selected.csv")).read_text(encoding="utf-8-sig").splitlines()
        ))
        for name in BASE + FAST + (KEY,):
            if name == KEY:
                m = report["calibrated"][KEY].copy()
                m.update(tn=n-support-m["fp"], tp=support-m["fn"])
            else:
                run = name if name in FAST else "autodl42"
                tag = "bert_swap" if name in FAST else "-".join(BASE)
                model = "bert_swap" if name in FAST else name
                folder = root / run / "evaluation" / f"{split}_{n}_{tag}"
                with (folder / "summary.csv").open(encoding="utf-8-sig") as f:
                    m = next(row for row in csv.DictReader(f) if row["model"] == model)
                assert int(m["n"]) == n and float(m["coverage"]) == 1
            m.update(split=split, model=name, n=n)
            yield {k: m.get(k, "") for k in COLUMNS}


if __name__ == "__main__":
    root = ROOT / "runs/full"
    path = root / "balanced42/summary.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(collect(root))
    print(path)
