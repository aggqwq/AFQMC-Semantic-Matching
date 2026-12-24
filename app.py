"""Local, offline-capable Gradio demo. Models are loaded only when selected."""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
for key in ("no_proxy", "NO_PROXY"):
    os.environ[key] = ",".join(
        filter(None, [os.environ.get(key), "127.0.0.1", "localhost"])
    )
import gradio as gr
from matcher.base import NAMES, DEFAULT, location, parser
from matcher.predict import Predictor

EXAMPLES = [
    ["如何开通自动还款", "怎么启用自动还款"],
    ["如何开通自动还款", "如何关闭自动还款"],
    ["怎么修改登录密码", "怎么修改支付密码"],
    ["怎么查看银行卡余额", "银行卡里还剩多少钱"],
]
LABELS = ["意图不同", "意图相近"]


def build(args):
    defaults = [
        name
        for name in DEFAULT
        if name != "qwen" and (location(args) / name / "info.json").exists()
    ]
    cache = {}

    def compare(a, b, models):
        a, b = a.strip(), b.strip()
        if not (a and b and models):
            raise gr.Error("请输入两条问句并勾选至少一种方法。")
        if max(len(a), len(b)) > 120:
            raise gr.Error("演示输入每句最多 120 个字符。")
        output = []
        for name in models:
            if name not in cache:
                try:
                    cache[name] = Predictor(name, args)
                    cache[name].score([(a, b)])
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    cache.pop(name, None)
                    raise gr.Error(str(exc)) from exc
            p = cache[name]
            f, t = p.timed([(a, b)])
            r, u = p.timed([(b, a)])
            y, z = int(float(f[0]) >= p.threshold), int(float(r[0]) >= p.threshold)
            output.append(
                [
                    name,
                    LABELS[y],
                    LABELS[z],
                    "一致" if y == z else "翻转",
                    f"{f[0]:.4f}",
                    f"{r[0]:.4f}",
                    f"{p.threshold:.4f}",
                    f"{(t + u) / 2:.1f}",
                ]
            )
        return output

    with gr.Blocks(title="中文问句语义匹配", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 中文问句语义匹配\n比较两种输入顺序下的判断。当前使用 **"
            + ("试跑模型，仅供排查流程" if args.quick else "正式模型")
            + "**。"
        )
        with gr.Row():
            first = gr.Textbox(label="问句 A", value=EXAMPLES[0][0], lines=2)
            second = gr.Textbox(label="问句 B", value=EXAMPLES[0][1], lines=2)
        selected = gr.CheckboxGroup(
            choices=list(NAMES),
            value=defaults or ["svm"],
            label="选择已训练的模型，Qwen 为零样本推理",
        )
        with gr.Row():
            submit = gr.Button("比较两个方向", variant="primary")
            swap = gr.Button("交换并重新判断")
        table = gr.Dataframe(
            headers=[
                "方法",
                "A → B",
                "B → A",
                "一致性",
                "正序分数",
                "逆序分数",
                "阈值",
                "平均毫秒",
            ],
            datatype=["str"] * 8,
            interactive=False,
            label="模型输出",
        )
        gr.Markdown(
            "SVM 给出决策分数，神经网络给出正类分数，Qwen 比较 0 和 1 两个候选。不同模型的分数不宜横向比较。耗时排除首次加载。"
        )
        submit.click(compare, [first, second, selected], table)
        swap.click(lambda a, b: (b, a), [first, second], [first, second]).then(
            compare, [first, second, selected], table
        )
        gr.Examples(EXAMPLES, inputs=[first, second])
    return demo, compare


if __name__ == "__main__":
    args = parser("本地交互界面").parse_args()
    demo, _ = build(args)
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", share=False, inbrowser=True
    )
