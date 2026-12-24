"""Symmetric Siamese BiLSTM and order-sensitive BERT cross-encoder."""

from collections import Counter
from itertools import chain
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from .base import read, save
from .weights import weights


class SiameseBiLSTM(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.cfg, self.vocab = cfg, vocab
        self.embedding = nn.Embedding(len(vocab) + 2, cfg["embedding"], padding_idx=0)
        self.rnn = nn.LSTM(cfg["embedding"], cfg["hidden"], batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(4 * cfg["hidden"], cfg["hidden"]),
            nn.ReLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(cfg["hidden"], 2),
        )

    @classmethod
    def create(cls, cfg, texts):
        counts = Counter(ch for s in chain.from_iterable(texts) for ch in s)
        return cls(cfg, {ch: i + 2 for i, ch in enumerate(sorted(counts))})

    def encode(self, seqs):
        ids = [
            torch.tensor([self.vocab.get(c, 1) for c in s[: self.cfg["max_chars"]]] or [1])
            for s in seqs
        ]
        padded = pad_sequence(ids, batch_first=True).to(self.embedding.weight.device)
        # 把真实长度交给 LSTM，避免把批内填充当成字。
        packed = pack_padded_sequence(
            self.embedding(padded), [len(i) for i in ids], batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.rnn(packed)
        return torch.cat((h[0], h[1]), dim=1)

    def forward(self, texts):
        a, b = zip(*texts)
        u, v = self.encode(a + b).chunk(2, dim=0)
        # 两个操作都与顺序无关，作为交换实验的对照组。
        return self.classifier(torch.cat(((u - v).abs(), u * v), dim=1))

    def save(self, path):
        save(path / "vocab.json", self.vocab)
        torch.save(self.state_dict(), path / "model.pt")

    @classmethod
    def load(cls, path, cfg):
        model = cls(cfg, read(path / "vocab.json"))
        model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        return model


class BertPair(nn.Module):
    def __init__(self, cfg, source):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.net = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=2, local_files_only=True, use_safetensors=True
        )

    @classmethod
    def create(cls, cfg):
        folder, spec = weights("bert")
        return cls(cfg, folder), spec

    def forward(self, texts):
        # 每句固定同一个上限，交换问句时不改变截断内容。
        tok = self.tokenizer
        cap = (self.cfg["max_length"] - 3) // 2
        if cap < 1:
            raise ValueError("BERT max_length 应至少为 5")
        a, b = zip(*texts)
        ids = tok(list(a + b), add_special_tokens=False, truncation=True, max_length=cap)[
            "input_ids"
        ]
        sequences = []
        for left, right in zip(ids[: len(a)], ids[len(a) :]):
            sequence = [tok.cls_token_id] + left + [tok.sep_token_id] + right + [tok.sep_token_id]
            types = [0] * (len(left) + 2) + [1] * (len(right) + 1)
            sequences.append(
                {
                    "input_ids": sequence,
                    "token_type_ids": types,
                    "attention_mask": [1] * len(sequence),
                }
            )
        batch = tok.pad(sequences, return_tensors="pt", verbose=False).to(self.net.device)
        return self.net(**batch).logits

    def save(self, path):
        self.net.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path, cfg):
        return cls(cfg, path)
