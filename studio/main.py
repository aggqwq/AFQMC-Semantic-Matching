"""AFQMC three-page Gradio app, independent of the frozen training entry point."""

import os

os.environ.update(
    GRADIO_ANALYTICS_ENABLED="False", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)
import argparse, csv, json, re, threading, time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import gradio as gr
import numpy as np
import torch
from app import EXAMPLES
from matcher.base import ROOT, read, rows
from matcher.predict import Predictor

RUN = ROOT / "runs/full"
PLAN = read(RUN / "balanced42/selection.json")
# The UI always displays this named method even when a rerun selects another rule.
WIN = "two_fast_mean_sym"
assert WIN in PLAN["rules"]
CUT = PLAN["rules"][WIN]["threshold"]
NAMES = dict(
    svm="SVM",
    bilstm="BiLSTM",
    bert="BERT",
    bert_swap="BERT · 换序",
    qwen="Qwen2.5 1.5B",
    fast_bert="BERT · 优化",
    fast_macbert="MacBERT · 优化",
    fusion="双模型集成",
)
FAST = ("fast_bert", "fast_macbert")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_TAG = (
    torch.cuda.get_device_name().replace("NVIDIA GeForce ", "")
    if DEVICE == "cuda"
    else "CPU"
)
LOCK = threading.Lock()


@lru_cache(maxsize=7)
def load_model(key):
    run, name = (key, "bert_swap") if key in FAST else ("autodl42", key)
    opt = SimpleNamespace(device=DEVICE, run=run, quick=False, seed=42, batch_size=None)
    p = Predictor(name, opt)
    p.score([("查询账单", "查看账单")])
    return p


def infer(a, b, keys):
    a, b = a.strip(), b.strip()
    if not a or not b or max(len(a), len(b)) > 120:
        raise ValueError("请填写两条问句，每句限 120 字。")
    if not keys or any(k not in NAMES for k in keys):
        raise ValueError("请至少选择一个模型。")
    pairs = [(a, b), (b, a)]
    results = {}
    with LOCK:
        for key in dict.fromkeys([*keys, *(FAST if "fusion" in keys else ())]):
            if key == "fusion":
                continue
            p = load_model(key)
            scores, ms = p.timed(pairs)
            x, y = map(float, scores)
            results[key] = dict(x=x, y=y, t=p.threshold, ms=ms)
        if "fusion" in keys:
            u, v = (results[k] for k in FAST)
            s = (u["x"] + u["y"] + v["x"] + v["y"]) / 4
            results["fusion"] = dict(
                x=s, y=s, t=CUT, ms=u["ms"] + v["ms"], parts=[u, v]
            )
    return {k: results[k] for k in keys}


def figures(data, pred, rev):
    gold = np.array([x["y"] for x in data])
    pred, rev = np.array(pred), np.array(rev)
    assert len(gold) == len(pred) == len(rev)
    assert set(pred) <= set([0, 1]) and set(rev) <= set([0, 1])
    tp, tn, fp, fn = [
        int(((gold == i) & (pred == j)).sum())
        for i, j in ((1, 1), (0, 0), (0, 1), (1, 0))
    ]
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accuracy=(tp + tn) / len(data),
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        flip_rate=float(np.mean(pred != rev)),
        both_correct=float(np.mean((pred == gold) & (rev == gold))),
    )


def report(split):
    data = rows(split)
    n = len(data)
    saved = read(RUN / f"balanced42/{split}.json")
    assert n == saved["n"] and PLAN["selected"] == saved["selected"]
    out = {}
    for key in NAMES:
        if key == "fusion":
            with (RUN / f"balanced42/{split}_selected.csv").open(
                encoding="utf-8-sig", newline=""
            ) as f:
                items = list(csv.DictReader(f))
            t = CUT
            assert all(
                float(r["threshold"]) == CUT
                and int(float(r["mean"]) >= CUT) == int(r["pred"])
                for r in items
            )
            scores = [float(r["mean"]) for r in items]
            rev = pred = [int(r["pred"]) for r in items]
            summary = saved["calibrated"][WIN]
        else:
            run, tag = (
                (key, "bert_swap")
                if key in FAST
                else ("autodl42", "svm-bilstm-bert-bert_swap-qwen")
            )
            d = RUN / run / "evaluation" / f"{split}_{n}_{tag}"
            m = "bert_swap" if key in FAST else key
            items = [
                json.loads(l) for l in (d / f"{m}.jsonl").read_bytes().splitlines()
            ]
            summary = read(d / f"{m}_metrics.json")
            t = summary["threshold"]
            assert (
                summary["coverage"] == 1
                and summary["dataset_digest"] == saved["dataset_digest"]
            )
            scores = [r["score"] for r in items]
            pred = [int(r["score"] >= t) for r in items]
            rev = [int(r["reverse_score"] >= t) for r in items]
        assert len(items) == n and all(
            (a["id"], a["y"]) == (b["id"], int(b["y"])) for a, b in zip(data, items)
        )
        f = figures(data, pred, rev)
        assert all(
            abs(f[k] - summary[k]) < 1e-8
            for k in ("precision", "accuracy", "recall", "f1", "flip_rate")
        )
        cases = {c: [] for c in ("fp", "fn", "flip", "tp", "tn")}
        for x, p, q, s in zip(data, pred, rev, scores):
            a, b = x["a"], x["b"]
            if max(len(a), len(b)) > 36 or re.search(
                r"\d{5,}|@|https?://|身份证号|手机号是", a + b
            ):
                continue
            cls = ("tp" if p else "fn") if x["y"] else ("fp" if p else "tn")
            for group in [cls, "flip"] if p != q else [cls]:
                if len(cases[group]) < 12:
                    cases[group].append([x["id"], a, b, x["y"], p, q, s])
        out[key] = dict(**f, threshold=t, cases=cases)
    return dict(n=n, models=out)


def ask(raw):
    try:
        o = json.loads(raw)
        if not isinstance(o, dict) or not all(k in o for k in ("a", "b", "keys")):
            raise ValueError("请求缺少问句或模型")
        a, b = o["a"], o["b"]
        keys = o["keys"]
        if (
            not isinstance(a, str)
            or not isinstance(b, str)
            or not isinstance(keys, list)
            or len(keys) > 8
        ):
            raise ValueError("输入格式无效")
        return {"results": infer(a, b, keys)}
    except ValueError as e:
        return {"error": str(e)}
    except Exception:
        import traceback

        traceback.print_exc()
        return {"error": "推理失败，请查看服务器日志，或减少勾选的模型。"}


def build():
    initial = infer(*EXAMPLES[0], ["fusion"])
    payload = dict(
        names=NAMES,
        device=DEVICE_TAG,
        examples=EXAMPLES,
        initial=initial,
        reports={k: report(k) for k in ("val", "test")},
    )
    print("DATA_VERIFIED", initial, flush=True)
    theme = gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    shell = (ROOT / "studio" / "studio.html").read_text()
    js = (
        (ROOT / "studio" / "studio.js")
        .read_text()
        .replace(
            "__PAYLOAD__",
            json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"),
        )
    )
    with gr.Blocks(
        theme=theme,
        title="问句实验室 · AFQMC",
        css=(ROOT / "studio" / "studio.css").read_text(),
        js=js,
        analytics_enabled=False,
    ) as ui:
        gr.HTML(shell, elem_id="studio", container=False)
        with gr.Column(visible=False):
            inp = gr.Textbox()
            out = gr.JSON()
            go = gr.Button("运行")
        go.click(
            ask, inp, out, api_name="match", concurrency_limit=1, show_progress="hidden"
        )
    return ui


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build().queue(max_size=20).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=False,
        show_api=False,
        enable_monitoring=False,
        ssr_mode=False,
    )
