"""把模型目录里的 PyTorch 模型（detect*.pt、brand*.pt）导出成 OpenVINO。

  ~/.local/bin/uv run python src/export_openvino.py weights/final weights/ensemble
  ~/.local/bin/uv run --with "nncf>=2.14" python src/export_openvino.py weights/final weights/ensemble --int8

FP32（默认）：导出到同一个目录，<名字>_openvino_model/ 和 .pt 放在一起，流水线会优先用它。
INT8（--int8）：用 NNCF 训练后量化，导出到 <目录>_int8/（例如 weights/final_int8/），里面只有 OpenVINO 模型。
  校准图片用训练集（模型 A 用 data/data.yaml 的 train，模型 B 用 data_brand/yolo/data.yaml 的 train），不碰 val。
输入固定 640×640、batch 1（Ultralytics 会把多张图逐张送进去）。
"""

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import openvino
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CALIB = {"detect": ROOT / "data" / "data.yaml", "brand": ROOT / "data_brand" / "yolo" / "data.yaml"}


def export_dir(d: Path, int8: bool, force: bool) -> list[dict]:
    pts = sorted(p for p in d.glob("*.pt") if p.stem.split("-")[0] in ("detect", "brand"))
    if not pts:
        sys.exit(f"{d} 里没有 detect*.pt / brand*.pt")
    out = d.parent / f"{d.name}_int8" if int8 else d
    out.mkdir(exist_ok=True)
    log = []
    for pt in pts:
        dst = out / f"{pt.stem}_openvino_model"
        if dst.exists():
            if not force:
                print(f"跳过（已存在）：{dst.relative_to(ROOT)}")
                continue
            shutil.rmtree(dst)
        t0 = time.time()
        kind = pt.stem.split("-")[0]
        kw = dict(format="openvino", imgsz=640, batch=1, dynamic=False, verbose=False)
        if int8:
            kw.update(quantize=8, data=str(CALIB[kind]), split="train")
        res = Path(YOLO(str(pt)).export(**kw))
        if res.resolve() != dst.resolve():
            shutil.move(str(res), dst)
        log.append({"来源": pt.name, "输出": str(dst.relative_to(ROOT)), "精度": "INT8" if int8 else "FP32",
                    "校准数据": f"{CALIB[kind].relative_to(ROOT)}（train）" if int8 else None,
                    "大小_MB": round(sum(f.stat().st_size for f in dst.rglob('*') if f.is_file()) / 1e6, 1),
                    "用时_s": round(time.time() - t0, 1)})
        print(f"{pt.name} → {dst.relative_to(ROOT)}（{log[-1]['大小_MB']} MB，{log[-1]['用时_s']} s）")
    if log:
        (out / "openvino_导出记录.json").write_text(json.dumps({
            "时间": datetime.now().isoformat(timespec="seconds"), "机器": f"{platform.machine()} {platform.platform()}",
            "openvino": openvino.__version__, "ultralytics": ultralytics.__version__, "输入": "640×640，batch 1，静态形状",
            "模型": log}, ensure_ascii=False, indent=1))
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="模型目录，例如 weights/final weights/ensemble")
    ap.add_argument("--int8", action="store_true", help="INT8 量化（需要 nncf），输出到 <目录>_int8/")
    ap.add_argument("--force", action="store_true", help="已有的导出结果也重新导出")
    a = ap.parse_args()
    for d in a.dirs:
        export_dir(ROOT / d, a.int8, a.force)


if __name__ == "__main__":
    main()
