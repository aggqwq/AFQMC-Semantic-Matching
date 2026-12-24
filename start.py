"""Windows double-click entry and cross-platform interactive launcher (standard library)."""

from pathlib import Path
import os
import subprocess
import sys
import venv

BASE = Path(__file__).resolve().parent
ENV = BASE / ".venv"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


def execute(*command):
    return subprocess.run([str(item) for item in command], cwd=BASE).returncode


def install():
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        print("请使用 64 位 Python 3.10 至 3.12，推荐 3.11。")
        return False
    print("安装环境只写入本项目的 .venv 文件夹。")
    choice = input(
        "选择 PyTorch 版本 [1] CPU / Mac  [2] NVIDIA CUDA 12.6  [其他] 返回："
    ).strip()
    if choice not in ("1", "2"):
        return False
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    if os.name == "nt" or sys.platform.startswith("linux"):
        package = "torch==2.7.1+" + ("cu126" if choice == "2" else "cpu")
        index = "https://download.pytorch.org/whl/" + (
            "cu126" if choice == "2" else "cpu"
        )
        if execute(
            PY,
            "-m",
            "pip",
            "install",
            "--timeout",
            "120",
            package,
            "--index-url",
            index,
            "--extra-index-url",
            "https://pypi.org/simple",
        ):
            print("PyTorch 安装失败，检查网络或按 README 手工安装。")
            return False
    if execute(
        PY, "-m", "pip", "install", "--timeout", "120", "-r", "requirements.txt"
    ):
        print("依赖未安装完整，修复网络后再选 1。")
        return False
    return execute(PY, "check_env.py") == 0


def main():
    actions = {
        "2": ["app.py", "--run", "demo"],
        "3": ["run_all.py", "--quick", "--models", "svm", "bilstm"],
        "4": ["run_all.py", "--quick", "--with-swap", "--reuse"],
        "5": [
            "run_all.py",
            "--with-swap",
            "--reuse",
            "--split",
            "val",
            "--limit",
            "256",
        ],
        "6": [
            "evaluate.py",
            "--split",
            "test",
            "--models",
            "svm",
            "bilstm",
            "bert",
            "bert_swap",
            "qwen",
        ],
        "7": ["app.py"],
        "8": ["check_env.py"],
        "9": ["download_models.py"],
    }
    while True:
        print("""
 AFQMC  |  中文问句语义匹配
 1   首次安装或修复环境
 2   直接体验随包模型（SVM + 孪生 BiLSTM）
 3   快速试跑（两种模型，无需下载预训练权重）
 4   小样本试跑全部方法（首次约下载 3.5 GB）
 5   正式训练 + 256 对验证样本对比（含换序增强，复用已完成模型）
 6   最终测试（确认不再调参后使用）
 7   演示自己训练的模型
 8   检查运行环境及数据
 9   提前下载 BERT、Qwen 预训练权重
 0   退出
""")
        choice = input("请选择序号：").strip()
        if choice == "0":
            break
        if choice == "1":
            if install():
                print("安装成功，可选 2 或 3。")
            continue
        if choice not in actions:
            continue
        if not PY.exists():
            print("请先选择 1 安装环境。")
            continue
        if choice in ("2", "7"):
            print("界面仅在本机打开。关闭服务并返回菜单请按 Ctrl+C。")
        try:
            if execute(PY, *actions[choice]):
                print("运行中止。请查看上面的错误和 README 中的处理办法。")
        except KeyboardInterrupt:
            print("已返回菜单。")


if __name__ == "__main__":
    main()
