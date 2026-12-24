"""One command for model preparation, training and a paired evaluation."""

import subprocess
import sys
from matcher.base import ROOT, NAMES, DEFAULT, parser, location, config, read, check_info, positive


def call(script, *values):
    cmd = [sys.executable, "-u", str(ROOT / script), *values]
    print("\n>>>", script, *values, flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    p = parser("AFQMC 中文问句匹配实验")
    p.add_argument("--models", nargs="+", choices=NAMES, default=list(DEFAULT))
    p.add_argument("--with-swap", action="store_true", help="加入 BERT 交换增强对照组")
    p.add_argument("--reuse", action="store_true", help="复用同名、配置相同的完整训练结果")
    p.add_argument("--limit", type=positive, help="共同评测的样本数，默认全部")
    p.add_argument("--split", choices=["val", "test"], default=None)
    args = p.parse_args()
    names = list(dict.fromkeys(args.models))
    if args.with_swap and "bert_swap" not in names:
        names.insert(names.index("bert") + 1 if "bert" in names else len(names), "bert_swap")
    split = args.split or "val"
    if args.quick and split == "test":
        p.error("--quick 只用于验证集")
    options = ["--device", args.device, "--seed", str(args.seed), "--run", args.run]
    if args.quick:
        options += ["--quick"]
    if args.batch_size:
        options += ["--batch-size", str(args.batch_size)]
    print("模式", "小样本试跑" if args.quick else "正式", "评估", split, "目录", location(args))
    for name in names:
        if name == "qwen":
            continue
        infofile = location(args) / name / "info.json"
        if args.reuse and infofile.exists():
            saved = read(infofile)
            check_info(saved, args, name)
            cfg = config(name, args)
            if name == "bert":
                cfg["swap_probability"] = 0.0
            if saved["config"] != cfg or saved["seed"] != args.seed:
                p.error(f"{name} 已保存配置或随机种子不同。请换 --run 名或移除 --reuse 重新训练。")
            print("复用已有模型", name)
            continue
        if name == "bert_swap":
            call("train_bert.py", "--swap", *options)
        else:
            call("train_" + name + ".py", *options)
    if args.limit:
        options += ["--limit", str(args.limit)]
    call("evaluate.py", "--models", *names, "--split", split, *options)


if __name__ == "__main__":
    main()
