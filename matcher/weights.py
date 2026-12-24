"""Fetch only the four Hugging Face assets used by each model. Local folders take priority."""

import hashlib
import json
import os
from pathlib import Path
import time

from .base import ROOT


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(target, url, sha):
    import requests
    from tqdm import tqdm

    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as r:
                if r.status_code == 416:
                    partial.unlink(missing_ok=True)
                r.raise_for_status()
                if r.status_code != 206:
                    offset = 0
                elif not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("文件续传起点不匹配")
                size = int(r.headers.get("Content-Length", 0))
                with (
                    partial.open("ab" if offset else "wb") as f,
                    tqdm(
                        total=offset + size if size else None,
                        initial=offset,
                        unit="B",
                        unit_scale=True,
                        desc=target.name,
                    ) as bar,
                ):
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))
            if checksum(partial) != sha:
                partial.unlink(missing_ok=True)
                raise ValueError("下载内容校验不通过")
            partial.replace(target)
            return
        except (requests.RequestException, ValueError) as e:
            print(f"第 {attempt + 1} 次下载失败 [{type(e).__name__}]，文件 {target.name}")
            time.sleep(1 + attempt)
    raise RuntimeError(f"无法获取 {target}。请检查网络或按 README 放置本地权重。")


def weights(name):
    spec = json.loads((ROOT / "weights.lock.json").read_text(encoding="utf-8"))[name]
    folder = Path(os.environ.get("AFQMC_WEIGHTS", ROOT / "weights")).expanduser() / name
    folder.mkdir(parents=True, exist_ok=True)
    server = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for file, sha in spec["sha256"].items():
        path = folder / file
        if not path.exists():
            if os.getenv("HF_HUB_OFFLINE") == "1":
                raise FileNotFoundError(f"离线模式缺少 {path}")
            url = server + "/" + spec["repo"] + "/resolve/" + spec["revision"] + "/" + file
            download(path, url, sha)
        elif checksum(path) != sha:
            raise RuntimeError(f"文件校验失败，移走异常文件后再运行：{path}")
    return folder, spec
