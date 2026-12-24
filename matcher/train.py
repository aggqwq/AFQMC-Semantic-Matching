"""One training loop shared by BiLSTM, regular BERT, and order-augmented BERT."""

import random
import time

import numpy as np
import torch
from tqdm import tqdm
from .base import (
    parser,
    positive,
    model_info,
    location,
    config,
    rows,
    pairs,
    gold,
    metrics,
    select_threshold,
    device,
    seed_all,
    save,
)
from .neural import SiameseBiLSTM, BertPair


@torch.inference_mode()
def score(model, texts, bs):
    model.eval()
    return torch.cat(
        [model(texts[i : i + bs]).float().softmax(-1)[:, 1].cpu() for i in range(0, len(texts), bs)]
    ).numpy()


def train(family):
    p = parser("训练 " + family)
    p.add_argument("--epochs", type=positive, help="训练轮数")
    if family == "bert":
        p.add_argument("--swap", action="store_true", help="训练期间随机交换问句顺序")
    args = p.parse_args()
    swap = getattr(args, "swap", False)
    name = "bert_swap" if swap else family
    cfg = config(name, args)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if family == "bert" and not swap:
        cfg["swap_probability"] = 0.0
    seed_all(args.seed)
    dev = device(args.device)
    tr, va = rows("train", args.quick), rows("val", args.quick)
    x, y, v, vy = pairs(tr), gold(tr), pairs(va), gold(va)
    path = location(args) / name
    path.mkdir(parents=True, exist_ok=True)
    info = model_info(args, name, cfg)
    if family == "bilstm":
        model = SiameseBiLSTM.create(cfg, x)
    else:
        model, info["pretrained"] = BertPair.create(cfg)
    model.to(dev)
    print(f"{name} | {dev} | 训练 {len(x)} | 验证 {len(v)}")
    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0)
    )
    criterion = torch.nn.CrossEntropyLoss()
    # 独立随机数发生器使普通 BERT 与换序 BERT 逐轮使用同一组样本顺序。
    order = np.random.default_rng(args.seed)
    aug = random.Random(args.seed + 1)
    bs = cfg["batch_size"]
    history = []
    best = -1
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    (path / "info.json").unlink(missing_ok=True)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        idx = order.permutation(len(x))
        loss_sum = 0.0
        num_swaps = 0
        for i in tqdm(range(0, len(x), bs), desc=f"{name} {epoch}/{cfg['epochs']}", mininterval=2):
            batch = idx[i : i + bs]
            texts = []
            for j in batch:
                a, b = x[j]
                if swap and aug.random() < cfg["swap_probability"]:
                    a, b = b, a
                    num_swaps += 1
                texts.append((a, b))
            target = torch.as_tensor(y[batch], dtype=torch.long, device=dev)
            optim.zero_grad(set_to_none=True)
            loss = criterion(model(texts), target)
            if not torch.isfinite(loss):
                raise ArithmeticError("loss 非有限值，请检查学习率")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            loss_sum += loss.item() * len(batch)
        probs = score(model, v, bs)
        threshold = select_threshold(vy, probs)
        val = metrics(vy, probs >= threshold)
        history.append(
            dict(
                epoch=epoch,
                train_loss=loss_sum / len(x),
                swapped=num_swaps,
                threshold=threshold,
                **val,
            )
        )
        print(
            f"epoch={epoch} loss={loss_sum / len(x):.4f} val_F1={val['f1']:.4f} threshold={threshold:.5f}"
        )
        save(path / "history.json", history)
        if val["f1"] > best:
            best = val["f1"]
            model.save(path)
            info.update(best_epoch=epoch, val=val, threshold=threshold)
    info.update(
        train_n=len(tr),
        val_n=len(va),
        device=dev,
        train_seconds=time.perf_counter() - start,
        train_peak_mib=torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None,
    )
    save(path / "info.json", info)
    print("最佳轮次", info["best_epoch"], "已保存至", path)
