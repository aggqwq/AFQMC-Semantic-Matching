"""Integration check. Start studio_start.sh before running."""

import json
import requests

URL = "http://127.0.0.1:7860/gradio_api/call/match"


def call(a, b, keys):
    data = json.dumps(dict(a=a, b=b, keys=keys))
    r = requests.post(URL, json=dict(data=[data]), timeout=30)
    r.raise_for_status()
    response = requests.get(URL + "/" + r.json()["event_id"], timeout=180)
    response.raise_for_status()
    for part in response.text.split("\n\n"):
        if "event: complete" in part:
            return json.loads(part.split("data: ", 1)[1])[0]
    raise RuntimeError("Gradio did not return any data")


keys = [
    "svm",
    "bilstm",
    "bert",
    "bert_swap",
    "qwen",
    "fast_bert",
    "fast_macbert",
    "fusion",
]
a, b = "如何开通自动还款", "如何关闭自动还款"
out = call(a, b, keys)["results"]
assert set(out) == set(keys)
r = out["fusion"]
assert abs(sum(out[k][s] for k in keys[-3:-1] for s in ("x", "y")) / 4 - r["x"]) < 1e-8
assert r["x"] == r["y"] < r["t"]
z = call(b, a, ["fusion"])["results"]["fusion"]
assert abs(z["x"] - r["x"]) < 1e-5
assert "error" in call("", b, keys)
assert "error" in call(a, b, [])
assert "error" in call(a, b, ["unknown"])
assert "error" in call(a, "长" * 121, keys)
same = call(a, "怎么启用自动还款", ["fusion"])["results"]["fusion"]
assert same["x"] >= same["t"] == r["t"]
print(
    "OK", len(out), "models; equal / opposite", same["x"], r["x"], "threshold", r["t"]
)
