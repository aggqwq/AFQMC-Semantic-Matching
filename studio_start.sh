#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if tmux has-session -t '=afqmc-studio' 2>/dev/null; then
    echo "问句实验室已启动。日志在 runs/studio/server.log"
    exit 0
fi
mkdir -p runs/studio
test -x .venv/bin/python
.venv/bin/python -m py_compile studio/main.py
tmux new-session -d -s afqmc-studio 'export XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/hf" PYTHONNOUSERSITE=1; exec .venv/bin/python -u -m studio.main --port 7860 >runs/studio/server.log 2>&1'
echo "正在启动，首次加载模型需要一些时间。日志在 runs/studio/server.log。"
