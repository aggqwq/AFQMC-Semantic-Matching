"""Fetch exactly the archived revision. Existing files must match the lock."""
import json
import os
from pathlib import Path

from matcher.base import ROOT
from matcher.weights import checksum, download


def main():
    spec = json.loads((ROOT / "locks/macbert.json").read_text(encoding="utf-8"))
    folder = ROOT / "weights/macbert"
    folder.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for name, sha in spec["sha256"].items():
        path = folder / name
        if not path.exists():
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise FileNotFoundError(path)
            url = f"{endpoint}/{spec['repo']}/resolve/{spec['revision']}/{name}"
            download(path, url, sha)
        elif checksum(path) != sha:
            raise ValueError(f"Incorrect checksum: {path}")
        print("Verified", name)
    meta = folder / "source.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != spec:
        raise ValueError("Different MacBERT metadata found. Use an empty weights directory.")
    if not meta.exists():
        meta.write_text(json.dumps(spec, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
