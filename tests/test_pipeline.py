"""Run with python -m unittest discover -s tests -v. No pretrained weights or network."""

import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch
from prepare_data import clean, stratified
from matcher.base import rows, pairs, gold, metrics, select_threshold, seed_all, read, ROOT
from matcher.analysis import compare
from matcher.linear import SVM
from matcher.neural import SiameseBiLSTM


class Contracts(unittest.TestCase):
    def test_reverse_and_conflicts(self):
        row = lambda a, b, y: dict(sentence1=a, sentence2=b, label=str(y))
        data, counts = clean(
            [
                row("b", "a", 1),
                row("a", "b ", 1),
                row("a", "c", 1),
                row("c", "a", 0),
                row("  ", "d", 1),
            ],
            "x",
        )
        self.assertEqual(len(data), 1)
        self.assertEqual(next(iter(data.values()))["a"], "b")
        self.assertEqual((counts["conflicts"], counts["duplicates"], counts["empty"]), (2, 1, 1))

    def test_data_is_disjoint(self):
        seen = set()
        for name, n in [("train", 32332), ("val", 4316), ("test", 2000)]:
            data = rows(name)
            self.assertEqual(len(data), n)
            keys = {tuple(sorted(pair)) for pair in pairs(data)}
            self.assertEqual(len(keys), n)
            self.assertFalse(keys & seen)
            self.assertEqual(set(gold(data)), {0, 1})
            seen.update(keys)
        self.assertRaises(ValueError, rows, "test", True)

    def test_subsample(self):
        data = rows("train", True)
        a, b = stratified(data, 40), stratified(data[::-1], 40)
        self.assertEqual(a, b)
        self.assertLessEqual(abs(gold(a).mean() - gold(data).mean()), 1 / 40)

    def test_validation_threshold(self):
        y = np.array([0, 0, 1, 1, 1])
        scores = np.array([0.2, 0.5, 0.5, 0.8, 0.9])
        t = select_threshold(y, scores)
        self.assertAlmostEqual(
            metrics(y, scores >= t)["f1"], max(metrics(y, scores >= v)["f1"] for v in scores)
        )

    def test_swap_errors(self):
        d = [dict(a="甲乙", b="甲", y=y) for y in [1, 0, 0, 1]]
        m = compare(d, [1, 0, 1, 0], [0, 0, 0, 0], 0.2, 0.8)
        self.assertEqual(m["flip_rate"], 0.5)
        self.assertEqual(m["both_correct"], 0.25)
        self.assertEqual(m["correct_to_wrong"], 1)
        self.assertEqual(m["wrong_to_correct"], 1)
        self.assertIsNone(m["high_overlap_negatives"]["error_rate"])

    def test_svm_roundtrip(self):
        data = rows("train", True)
        net = SVM(read(ROOT / "config.json")["svm"], 42)
        x = pairs(data)
        net.fit(x, gold(data))
        with tempfile.TemporaryDirectory() as tmp:
            net.save(Path(tmp))
            new = SVM.load(Path(tmp))
            np.testing.assert_allclose(net.score(x), new.score([(b, a) for a, b in x]), atol=1e-10)

    def test_bilstm_roundtrip(self):
        seed_all(42)
        cfg = read(ROOT / "config.json")["bilstm"]
        x = [("怎么开通", "如何开通"), ("删除银行卡", "注销")]
        net = SiameseBiLSTM.create(cfg, x).eval()
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            net.save(Path(tmp))
            new = SiameseBiLSTM.load(Path(tmp), cfg).eval()
            torch.testing.assert_close(net(x), new([(b, a) for a, b in x]), atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
