"""Evaluate the same ordered and swapped questions for all requested models."""

import gc
import json
import numpy as np
from tqdm import tqdm
from matcher.base import (
    NAMES,
    DEFAULT,
    parser,
    location,
    positive,
    rows,
    save,
    read,
    digest,
    pairs,
    jaccard,
    versions,
)
from matcher.predict import Predictor
from matcher.analysis import compare, cutoffs, export
from prepare_data import stratified


def score_batch(predictor, texts):
    for attempt in range(2):
        try:
            return predictor.timed(texts)
        except RuntimeError as exc:
            if attempt or predictor.name != "qwen":
                raise
            print("Qwen 本批推理失败，尝试一次重试。", type(exc).__name__)
            if predictor.dev == "cuda":
                import torch

                torch.cuda.empty_cache()


def evaluate_one(name, args, data, dest, bounds, split):
    p = Predictor(name, args)
    dest.mkdir(exist_ok=True, parents=True)
    if p.dev == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    # 测量单条端到端延时，排除加载时间；批量耗时另存。
    texts = pairs(data)
    p.score(texts[:1])
    times = [p.timed([x])[1] for x in texts[: min(7, len(texts))]]
    output = dest / (name + ".jsonl")
    partial = dest / (name + ".partial")
    signature = dest / (name + ".pending.json")
    request = dict(
        ids=digest(json.dumps(data, sort_keys=True).encode()),
        model=name,
        batch_size=p.bs,
        device=p.dev,
        config=p.info["config"],
        threshold=p.threshold,
        checkpoint=p.info.get("time") if name != "qwen" else None,
        prompt=p.info.get("prompt"),
        pretrained=p.info.get("pretrained"),
        dtype=p.info.get("dtype"),
    )
    # 只为耗时较长且权重固定的零样本推理断点续跑。崩溃时不完整行会被清除。
    records = []
    if name == "qwen" and signature.exists() and partial.exists() and read(signature) == request:
        for line in partial.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                break
            if len(records) >= len(data) or r["id"] != data[len(records)]["id"]:
                break
            records.append(r)
        print("恢复已保存的问句对", len(records))
    partial.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    save(signature, request)
    with partial.open("a", encoding="utf-8") as file:
        for i in tqdm(range(len(records), len(data), p.bs), desc=name, mininterval=1):
            batch = texts[i : i + p.bs]
            a, ms_a = score_batch(p, batch)
            b, ms_b = score_batch(p, [(v, u) for u, v in batch])
            for j, (s, t) in enumerate(zip(a, b)):
                row = data[i + j]
                r = dict(
                    **row,
                    score=float(s),
                    reverse_score=float(t),
                    pred=int(float(s) >= p.threshold),
                    reverse_pred=int(float(t) >= p.threshold),
                    jaccard=jaccard(row["a"], row["b"]),
                    batch_mean_ms=ms_a / len(batch),
                    reverse_batch_mean_ms=ms_b / len(batch),
                )
                file.write(json.dumps(r, ensure_ascii=False) + "\n")
                records.append(r)
            file.flush()
    if len(records) != len(data):
        raise RuntimeError("有样本缺失，停止汇总")
    partial.replace(output)
    signature.unlink(missing_ok=True)
    with (dest / (name + "_cases.jsonl")).open("w", encoding="utf-8") as f:
        for r in records:
            if r["pred"] != r["y"] or r["pred"] != r["reverse_pred"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = compare(
        data, [r["pred"] for r in records], [r["reverse_pred"] for r in records], *bounds
    )
    result.update(
        split=split,
        threshold=p.threshold,
        device=p.dev,
        batch_size=p.bs,
        median_single_ms=float(np.median(times)),
        train_seconds=p.info.get("train_seconds"),
        eval_peak_mib=torch.cuda.max_memory_allocated() / 2**20 if p.dev == "cuda" else None,
        coverage=len(records) / len(data),
        config_snapshot=p.info,
        dataset_digest=request["ids"],
        evaluation_environment=versions(),
    )
    if p.dev == "cuda":
        result["gpu"] = torch.cuda.get_device_name()
    save(dest / (name + "_metrics.json"), result)
    print(
        f"{name}: F1={result['f1']:.4f} | 翻转率={result['flip_rate']:.2%} | 双向正确率={result['both_correct']:.2%}"
    )
    return result


def main(fixed=None):
    cli = parser("同一批问句的正序与逆序评测")
    if not fixed:
        cli.add_argument("--models", nargs="+", choices=NAMES, default=list(DEFAULT))
    cli.add_argument("--split", choices=["val", "test"], default="val")
    cli.add_argument("--limit", type=positive, help="固定分层子集大小；勿根据测试表现反复调整")
    args = cli.parse_args()
    names = fixed or list(dict.fromkeys(args.models))
    data = rows(args.split, args.quick)
    if args.limit:
        data = stratified(data, args.limit)
    if len(data) < 2:
        cli.error("至少需要两对样本")
    tag = args.split + "_" + str(len(data)) + "_" + "-".join(names)
    dest = location(args) / "evaluation" / tag
    bounds = cutoffs(args.quick)
    results = {}
    for name in names:
        results[name] = evaluate_one(name, args, data, dest, bounds, args.split)
        gc.collect()
        if name != "svm":
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    export(dest, results)
    print("完整结果目录", dest)


if __name__ == "__main__":
    main()
