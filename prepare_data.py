"""Rebuild the course split from the unmodified CLUE release. No packages required."""

import hashlib
import json
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "raw" / "afqmc_public.zip"
OUT = DATA / "processed"
SHA = "5a4cb1556b833010c329fa2ad2207d9e98fc94071b7e474015e9dd7c385db4dc"
URLS = [
    "https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip",
    "https://bj.bcebos.com/paddlenlp/datasets/afqmc_public.zip",
]
SEED = 42
NTEST = 2000


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fetch():
    if RAW.exists():
        if digest(RAW.read_bytes()) != SHA:
            raise ValueError(f"原始压缩包校验失败，请核对或移走 {RAW} 后重试。")
        return
    RAW.parent.mkdir(exist_ok=True, parents=True)
    for url in URLS:
        try:
            with urllib.request.urlopen(url, timeout=45) as stream:
                data = stream.read()
            if digest(data) != SHA:
                raise ValueError("下载文件校验失败")
            RAW.write_bytes(data)
            return
        except (OSError, ValueError) as exc:
            print(url, exc)
    raise RuntimeError(f"请按 data/README.md 手动获取 {RAW}")


def clean(rows, source):
    groups = defaultdict(list)
    stats = Counter(raw=len(rows), empty=0, conflicts=0, duplicates=0)
    for idx, row in enumerate(rows):
        a, b = (re.sub(r"\s+", " ", row[k]).strip() for k in ("sentence1", "sentence2"))
        if not a or not b:
            stats["empty"] += 1
            continue
        y = int(row["label"])
        if y not in (0, 1):
            raise ValueError("缺少有效的 0/1 标签")
        # 仅查重使用无序键。模型输入保留原始语序。
        groups[tuple(sorted((a, b)))].append(dict(id=f"{source}-{idx:05}", a=a, b=b, y=y))
    output = {}
    for key, items in groups.items():
        if len({r["y"] for r in items}) != 1:
            stats["conflicts"] += len(items)
        else:
            stats["duplicates"] += len(items) - 1
            output[key] = items[0]
    return output, dict(stats)


def stratified(rows, n):
    # 用稳定散列排序，无须依赖不同 Python/NumPy 版本的随机实现。
    if n >= len(rows):
        return rows[:]
    rank = lambda r: digest(f"{SEED}|{r['id']}".encode())
    n_pos = round(n * sum(r["y"] for r in rows) / len(rows))
    result = []
    for label, count in [(0, n - n_pos), (1, n_pos)]:
        result.extend(sorted((r for r in rows if r["y"] == label), key=rank)[:count])
    return sorted(result, key=rank)


def prepare():
    fetch()
    with zipfile.ZipFile(RAW) as archive:

        def read(name):
            return [json.loads(line) for line in archive.open(name + ".json") if line.strip()]

        val, vs = clean(read("dev"), "dev")
        pool, ts = clean(read("train"), "train")
        official = read("test")
        assert len(official) == 3861 and not any("label" in row for row in official)
    ts["overlap_with_dev"] = len(val.keys() & pool.keys())
    train = [r for k, r in pool.items() if k not in val]
    test = stratified(train, NTEST)
    ids = {r["id"] for r in test}
    splits = {
        "train": [r for r in train if r["id"] not in ids],
        "val": list(val.values()),
        "test": test,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    stats = dict(
        raw_sha256=SHA,
        url=URLS[0],
        seed=SEED,
        official_unlabeled=len(official),
        cleaning={"train": ts, "dev": vs},
        splits={},
    )
    for name, rows in splits.items():
        payload = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
        ).encode()
        (OUT / (name + ".jsonl")).write_bytes(payload)
        pos = sum(r["y"] for r in rows)
        stats["splits"][name] = dict(
            size=len(rows), positive=pos, negative=len(rows) - pos, sha256=digest(payload)
        )
        print(f"{name:>6}  {len(rows):5} 对   正 {pos}   负 {len(rows) - pos}")
    (OUT / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    prepare()
