#!/usr/bin/env bash
# 一键测速（Linux / macOS）。用法：bash run_bench.sh [bench.py 的参数，例如 --limit 20]
set -e
cd "$(dirname "$0")"
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
if [ ! -x "$UV" ]; then
  echo "没找到 uv。先运行：curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
"$UV" sync --frozen
"$UV" run --frozen python src/bench.py "$@"
