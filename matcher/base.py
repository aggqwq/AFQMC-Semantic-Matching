"""Shared run conventions. Test rows are loaded only by the evaluation command."""

import argparse
import json
import os
import platform
import random
import re
import time
from importlib import metadata
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, accuracy_score
from prepare_data import OUT, digest, prepare, stratified

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("svm", "bilstm", "bert", "bert_swap", "qwen")
DEFAULT = ("svm", "bilstm", "bert", "qwen")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return value


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--run", default="main", help="实验目录名，默认 main")
    p.add_argument("--quick", action="store_true", help="使用独立的训练与验证小样本，不读取测试集")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--seed", type=int, default=42, help="控制训练随机性，不改变数据划分")
    p.add_argument("--batch-size", type=positive, help="覆盖配置中的批量大小")
    return p


def location(args):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,55}", args.run):
        raise ValueError("--run 请使用英文字母、数字、下划线或短横线")
    return ROOT / "runs" / ("quick" if args.quick else "full") / args.run


def config(name, args):
    cfg = read(ROOT / "config.json")["bert" if name == "bert_swap" else name]
    if args.batch_size and "batch_size" in cfg:
        cfg["batch_size"] = args.batch_size
    if args.quick and "epochs" in cfg:
        cfg["epochs"] = 1
    return cfg


def stats():
    if not (OUT / "stats.json").exists():
        prepare()
    return read(OUT / "stats.json")


def rows(split, quick=False):
    if quick and split == "test":
        raise ValueError("小样本模式只能评估验证集")
    expected = stats()["splits"][split]["sha256"]
    data = (OUT / (split + ".jsonl")).read_bytes()
    if digest(data) != expected:
        raise ValueError(f"{split} 校验失败，请执行 python prepare_data.py 后重新训练。")
    out = [json.loads(line) for line in data.splitlines()]
    if quick:
        return stratified(out, 512 if split == "train" else 32)
    return out


def pairs(data):
    return [(r["a"], r["b"]) for r in data]


def gold(data):
    return np.array([r["y"] for r in data], dtype=int)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def metrics(y, p):
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(
        accuracy=float(accuracy_score(y, p)), precision=float(prec), recall=float(rec), f1=float(f1)
    )


def select_threshold(y, scores):
    """Evaluate all *distinct* decision boundaries on validation data. Higher wins ties."""
    p, r, t = precision_recall_curve(y, scores)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    index = len(t) - 1 - int(np.argmax(f[::-1]))
    return float(t[index])


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(min(int(os.getenv("AFQMC_THREADS", "4")), os.cpu_count() or 1))


def device(which):
    import torch

    if which == "auto":
        which = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if which == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无可用 CUDA。请安装适配驱动的版本，或使用 --device cpu。")
    if which == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("当前无 MPS 设备。请使用 --device cpu。")
    return which


def versions():
    deps = {}
    for package in (
        "torch",
        "scikit-learn",
        "transformers",
        "numpy",
        "gradio",
        "tokenizers",
        "scipy",
        "joblib",
        "huggingface-hub",
    ):
        try:
            deps[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return dict(python=platform.python_version(), platform=platform.platform(), packages=deps)


def model_info(args, name, cfg):
    return dict(
        model=name,
        quick=args.quick,
        seed=args.seed,
        config=cfg,
        splits=stats()["splits"],
        environment=versions(),
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def check_info(info, args, name):
    if info["splits"] != stats()["splits"] or info["quick"] != args.quick or info["model"] != name:
        raise ValueError(f"{name} 使用的数据或运行模式不一致，请重新训练。")
