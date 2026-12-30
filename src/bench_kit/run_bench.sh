#!/usr/bin/env bash
# 一键测速（Linux / macOS）。用法：bash run_bench.sh [bench.py 的参数，例如 --limit 20]
set -e
cd "$(dirname "$0")"
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
if [ ! -x "$UV" ]; then
  echo "没找到 uv，正在自动安装……"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi
"$UV" sync --frozen
"$UV" run --frozen python src/bench.py "$@"
"$UV" run --frozen python src/bench_steps.py
echo "全部测完。把 results 文件夹里新生成的 bench_ 和 steps_ 开头的文件都发回来。"
