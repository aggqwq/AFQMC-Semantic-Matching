"""Optional pre-download for computers that will run offline afterwards."""

import argparse
from matcher.weights import weights

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="提前下载并校验预训练模型")
    p.add_argument("--models", nargs="+", choices=["bert", "qwen"], default=["bert", "qwen"])
    for name in p.parse_args().models:
        print("已就绪", weights(name)[0])
