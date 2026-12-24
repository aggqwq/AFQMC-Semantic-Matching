"""Model inference. One score per pair. No labels are passed into the models."""

from time import perf_counter
import os
import numpy as np
from .base import ROOT, check_info, config, device, location, model_info, read, seed_all


class Predictor:
    def __init__(self, name, args):
        self.name = name
        self.dev = "cpu" if name == "svm" else device(args.device)
        path = location(args) / name
        if name != "qwen":
            if not (path / "info.json").is_file():
                raise FileNotFoundError(f"缺少 {path}/info.json，请先完成该模型的训练。")
            self.info = read(path / "info.json")
            check_info(self.info, args, name)
            cfg = self.info["config"]
        else:
            cfg = config("qwen", args)
            self.info = model_info(args, "qwen", cfg)
        if name == "svm":
            from .linear import SVM

            self.net = SVM.load(path)
        else:
            seed_all(args.seed)
            if name == "qwen":
                self.load_qwen(cfg)
            else:
                from .neural import SiameseBiLSTM, BertPair

                cls = SiameseBiLSTM if name == "bilstm" else BertPair
                self.net = cls.load(path, cfg).to(self.dev).eval()
        self.threshold = self.info["threshold"]
        self.bs = args.batch_size or cfg.get("batch_size", 256)

    def load_qwen(self, cfg):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from .weights import weights

        src, spec = weights("qwen")
        self.tok = AutoTokenizer.from_pretrained(src, padding_side="left", local_files_only=True)
        self.template = (ROOT / "prompts" / "qwen.txt").read_text(encoding="utf-8").strip()
        self.label_ids = []
        for symbol in ("0", "1"):
            ids = self.tok.encode(symbol, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError("当前分词器不能将标签表示为单个 token")
            self.label_ids.append(ids[0])
        if self.dev == "cpu":
            dtype = torch.bfloat16 if os.getenv("AFQMC_BF16") == "1" else torch.float32
        elif self.dev == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                src, torch_dtype=dtype, local_files_only=True, use_safetensors=True
            )
            .to(self.dev)
            .eval()
        )
        self.info.update(
            threshold=0.5,
            pretrained=spec,
            device=self.dev,
            dtype=str(dtype),
            prompt=self.template,
            system_message="You are a helpful assistant.",
            examples=0,
            decoding="greedy constrained to tokens 0 and 1",
            label_ids=self.label_ids,
        )

    def qwen(self, texts):
        import torch

        prompts = []
        for a, b in texts:
            msg = [
                {"role": "system", "content": self.info["system_message"]},
                {"role": "user", "content": self.template.format(a=a, b=b)},
            ]
            prompts.append(
                self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            )
        batch = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        if batch["input_ids"].shape[1] > self.info["config"]["max_length"]:
            raise ValueError("问句超过提示长度预算，请缩短输入。")
        batch = batch.to(self.dev)
        # 左填充，保留每个样本的最后一个位置。只比较 0/1 两个 token，等价于约束贪心解码一步。
        positions = (batch.attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.net(
                **batch, position_ids=positions, use_cache=False, logits_to_keep=1
            ).logits
            return logits[:, -1, self.label_ids].float().softmax(-1)[:, 1].cpu().numpy()

    def score(self, texts):
        if self.name == "svm":
            s = self.net.score(texts)
        elif self.name == "qwen":
            s = self.qwen(texts)
        else:
            from .train import score

            s = score(self.net, texts, self.bs)
        if not np.isfinite(s).all():
            raise ArithmeticError(f"{self.name} 出现非法分数，请检查精度与设备。")
        return s

    def timed(self, texts):
        t = perf_counter()
        values = self.score(texts)
        return values, (perf_counter() - t) * 1000
