#!/usr/bin/env bash
# 课程接口：对 images/ 里的图片识别，每张输出一个 VOC xml 到 output/<方案>/。用法：bash run_predict.sh [final|final_int8|ensemble|ensemble_int8]
set -e
cd "$(dirname "$0")"
MODEL=${1:-final}
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
"$UV" sync --frozen
"$UV" run --frozen python src/predict.py -dir images -model "models/$MODEL" -out "output/$MODEL" -device cpu
