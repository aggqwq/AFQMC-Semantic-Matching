"""Verify the bundled reference tables. No dependencies or network required."""
import csv
import json
import math
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "results"
RULE = "two_fast_mean_sym"
MODELS = {"svm", "bilstm", "bert", "bert_swap", "qwen", "fast_bert", "fast_macbert", RULE}


def read(name):
    return json.loads((D / (name + ".json")).read_text(encoding="utf-8"))


def main():
    if not __debug__:
        raise RuntimeError("Do not disable validation with -O")
    plan = read("selection")
    assert plan["selected"] == max(plan["rules"], key=lambda k: plan["rules"][k]["mean"]) == RULE
    stats = read("splits")["splits"]
    rows = list(csv.DictReader((D / "summary.csv").read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 16
    for split in ("val", "test"):
        report = read(split)
        assert report["selected"] == RULE
        group = [r for r in rows if r["split"] == split]
        assert {r["model"] for r in group} == MODELS
        for row in group:
            key = row["model"]
            n, tp, fp, tn, fn = (int(row[k]) for k in ("n", "tp", "fp", "tn", "fn"))
            assert n == tp+fp+tn+fn == stats[split]["size"] == report["n"]
            assert tp+fn == stats[split]["positive"]
            measured = dict(accuracy=(tp+tn)/n, precision=tp/max(1,tp+fp),
                            recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))
            saved = report["calibrated"][key] if key == RULE else report["original"][key]
            for k, v in measured.items():
                assert math.isclose(float(row[k]), v, abs_tol=1e-10), (key, k)
                if k in saved:
                    assert math.isclose(saved[k], v, abs_tol=1e-10)
            assert float(row["threshold"]) == saved["threshold"]
            if key == RULE:
                assert saved["threshold"] == plan["rules"][key]["threshold"]
                assert float(row["flip_rate"]) == 0
                print(split, n, "Accuracy %.2f%% F1 %.2f%%" % (100*measured["accuracy"],100*measured["f1"]))
    print("OK: 8 models x 2 splits")


if __name__ == "__main__":
    main()
