"""Train and calibrate the CPU baseline."""

import time
from matcher.linear import SVM
from matcher.base import (
    parser,
    rows,
    pairs,
    gold,
    save,
    config,
    location,
    metrics,
    select_threshold,
    model_info,
)


def main():
    args = parser("训练 TF-IDF + Jaccard + SVM").parse_args()
    cfg = config("svm", args)
    path = location(args) / "svm"
    path.mkdir(parents=True, exist_ok=True)
    tr, va = rows("train", args.quick), rows("val", args.quick)
    model = SVM(cfg, args.seed)
    start = time.perf_counter()
    model.fit(pairs(tr), gold(tr))
    elapsed = time.perf_counter() - start
    scores = model.score(pairs(va))
    threshold = select_threshold(gold(va), scores)
    result = metrics(gold(va), scores >= threshold)
    info = model_info(args, "svm", cfg)
    info.update(
        threshold=threshold,
        val=result,
        train_seconds=elapsed,
        train_n=len(tr),
        val_n=len(va),
        device="cpu",
    )
    model.save(path)
    save(path / "info.json", info)
    print(f"SVM 验证集 F1={result['f1']:.4f}，阈值={threshold:.6f}，保存到 {path}")


if __name__ == "__main__":
    main()
