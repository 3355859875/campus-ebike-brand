#!/usr/bin/env bash
# 课程接口：对 images/ 里的图片识别，每张输出一个 VOC xml 到 output/<方案>/。用法：bash run_predict.sh [whole_int8|whole|final_int8|final]
set -e
cd "$(dirname "$0")"
MODEL=${1:-whole_int8}
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
"$UV" sync --frozen
"$UV" run --frozen python src/predict.py -dir images -model "models/$MODEL" -out "output/$MODEL" -device cpu
