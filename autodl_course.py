"""Run from the AFQMC project root. Validation and final evaluation are separate."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ["svm", "bilstm", "bert", "bert_swap", "qwen"]
RUN = "autodl42"
FULL = ROOT / "runs" / "full" / RUN
LOCK = FULL / "validation_manifest.json"
OPTIONS = ["--run", RUN, "--seed", "42", "--device", "cuda"]


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def call(*args):
    print(">>>", sys.executable, *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def folder(split):
    n = {"val": 4316, "test": 2000}[split]
    return FULL / "evaluation" / (f"{split}_{n}_" + "-".join(MODELS))


def manifest():
    files = [
        ROOT / x
        for x in (
            "config.json",
            "weights.lock.json",
            "prompts/qwen.txt",
            "requirements.txt",
            "data/processed/stats.json",
        )
    ]
    files.extend(ROOT.glob("*.py"))
    files.extend((ROOT / "matcher").glob("*.py"))
    for model in MODELS[:-1]:
        files.extend(f for f in (FULL / model).iterdir() if f.is_file())
    result = {}
    for f in sorted(files):
        h = hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(4194304), b""):
                h.update(block)
        result[f.relative_to(ROOT).as_posix()] = h.hexdigest()
    return result


def verify(split):
    dest = folder(split)
    stats = load(ROOT / "data/processed/stats.json")["splits"]
    src = ROOT / f"data/processed/{split}.jsonl"
    check(
        hashlib.sha256(src.read_bytes()).hexdigest() == stats[split]["sha256"],
        "数据校验失败",
    )
    data = lines(src)
    count = len(data)
    check(
        count == (4316 if split == "val" else 2000) == len({r["id"] for r in data}),
        "样本数或 ID 异常",
    )
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    results = load(dest / "results.json")
    with (dest / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    check(list(results) == [r["model"] for r in table] == MODELS, "模型列表不一致")
    rows = {}
    for item in table:
        name = item["model"]
        m = results[name]
        info = m["config_snapshot"]
        check(
            m["split"] == item["split"] == split
            and m["n"] == int(item["n"]) == count
            and m["coverage"] == float(item["coverage"]) == 1
            and m["dataset_digest"] == digest,
            name + " 样本不一致",
        )
        check(
            info["model"] == name
            and info["splits"] == stats
            and not info["quick"]
            and info["seed"] == 42
            and info["threshold"] == m["threshold"] == float(item["threshold"]),
            name + " 配置异常",
        )
        if name != "qwen":
            check(info == load(FULL / name / "info.json"), name + " 模型记录已改变")
        if split == "test":
            val = load(folder("val") / "results.json")[name]
            for k in (
                "threshold",
                "config",
                "pretrained",
                "prompt",
                "system_message",
                "dtype",
                "label_ids",
                "examples",
                "decoding",
            ):
                check(
                    val["config_snapshot"].get(k) == info.get(k),
                    name + " 与验证配置不同 " + k,
                )
        preds = rows[name] = lines(dest / (name + ".jsonl"))
        check(len(preds) == count, name + " 缺少预测")
        tn = fp = fn = tp = flips = both = 0
        for x, p in zip(data, preds):
            check(
                all(p[k] == x[k] for k in ("id", "a", "b", "y")),
                name + " 行错位 " + x["id"],
            )
            for prefix in ("", "reverse_"):
                s = p[prefix + "score"]
                check(
                    math.isfinite(s) and int(s >= m["threshold"]) == p[prefix + "pred"],
                    name + " 阈值判定不一致",
                )
            y, a, b = x["y"], p["pred"], p["reverse_pred"]
            tn += int(y == a == 0)
            fp += int(y == 0 and a == 1)
            fn += int(y == 1 and a == 0)
            tp += int(y == a == 1)
            flips += int(a != b)
            both += int(a == b == y)
        for key, value in dict(
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            accuracy=(tp + tn) / count,
            precision=tp / max(tp + fp, 1),
            recall=tp / max(tp + fn, 1),
            f1=2 * tp / max(2 * tp + fp + fn, 1),
            flip_rate=flips / count,
            both_correct=both / count,
        ).items():
            check(
                all(
                    math.isclose(value, float(v), abs_tol=1e-10)
                    for v in (m[key], item[key])
                ),
                name + " 复算不符 " + key,
            )
        print(
            f"{name:10}  Acc {m['accuracy']:.2%}  F1 {m['f1']:.2%}  翻转 {flips / count:.2%}  预测为正 {(tp + fp) / count:.2%}"
        )
    # IDs only. Retrieve the text from the corresponding model JSONL when writing the report.
    with (dest / "case_index.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["id", "gold", "overlap_group", "bert_to_swap"]
            + [k + s for k in MODELS for s in ("", "_reverse")]
        )
        low, high = results["svm"]["training_overlap_quartiles"]
        for i, x in enumerate(data):
            r = [rows[k][i] for k in MODELS]
            j, y = r[0]["jaccard"], x["y"]
            group = (
                "high_neg"
                if not y and j >= high
                else "low_pos"
                if y and j <= low
                else ""
            )
            change = (
                "fixed"
                if r[2]["pred"] != y == r[3]["pred"]
                else "lost"
                if r[2]["pred"] == y != r[3]["pred"]
                else ""
            )
            out.writerow(
                [x["id"], y, group, change]
                + [p[k] for p in r for k in ("pred", "reverse_pred")]
            )
    print("核对通过", dest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "quick", "val", "test", "audit", "demo"])
    step = p.parse_args().step
    if step == "prepare":
        call("-m", "pip", "check")
        call("check_env.py")
        call("-m", "unittest", "discover", "-s", "tests", "-v")
        call("download_models.py")
        return
    if step == "audit":
        verify("test")
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    call(
        "-c",
        "import torch,sys; sys.exit('未检测到 CUDA，请用 GPU 模式开机并核对 PyTorch') if not torch.cuda.is_available() else print(torch.__version__, torch.cuda.get_device_name(0))",
    )
    if step == "quick":
        call("run_all.py", *OPTIONS, "--quick", "--with-swap")
    elif step == "val":
        check(not folder("test").exists(), "已有测试目录，请保留当前实验。")
        FULL.mkdir(parents=True, exist_ok=True)
        with (FULL / "packages.txt").open("w", encoding="utf-8") as f:
            subprocess.run(
                [sys.executable, "-m", "pip", "list", "--format=freeze"],
                stdout=f,
                check=True,
            )
        call("run_all.py", *OPTIONS, "--with-swap", "--reuse", "--split", "val")
        verify("val")
        LOCK.write_text(json.dumps(manifest(), indent=2), encoding="utf-8")
        print("验证结束，请检查验证表现、阈值、提示与训练记录后再决定是否运行 test。")
    elif step == "test":
        check(
            LOCK.exists() and load(LOCK) == manifest(),
            "请先完成验证，或还原验证时的代码、配置和检查点。",
        )
        verify("val")
        if not (folder("test") / "results.json").exists():
            call("evaluate.py", *OPTIONS, "--models", *MODELS, "--split", "test")
        verify("test")
    elif step == "demo":
        os.environ["GRADIO_SERVER_PORT"] = "7860"
        call("app.py", *OPTIONS)


if __name__ == "__main__":
    main()
