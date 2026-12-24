"""Health check without downloading pretrained models or training."""

from matcher.base import ROOT, versions, device, rows, stats
import json
import shutil
import sys


def main():
    import torch
    import gradio  # noqa: F401
    import sklearn  # noqa: F401
    import matplotlib  # noqa: F401
    from transformers import BertForSequenceClassification, Qwen2ForCausalLM  # noqa: F401

    print("Python", sys.executable)
    print(json.dumps(versions(), ensure_ascii=False, indent=2))
    print("设备", device("auto"))
    if torch.cuda.is_available():
        print("GPU", torch.cuda.get_device_name(0))
    print("可用磁盘 %.1f GiB" % (shutil.disk_usage(ROOT).free / 2**30))
    for split in ["train", "val", "test"]:
        data = rows(split)
        assert len(data) == stats()["splits"][split]["size"]
        print(split, len(data), "对，校验通过")
    print("基础环境及数据就绪。预训练模型会在首次使用时另行下载。")


if __name__ == "__main__":
    main()
