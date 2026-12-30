"""训练单类电瓶车检测模型（Ultralytics YOLO），单卡。

默认训模型 A：数据 data/own/data.yaml，增强参数 src/augment.yaml。
训模型 B（品牌特征）：--data data/own_brand/yolo/data.yaml --cfg src/augment_brand.yaml。
输出到 runs/<名字>/，旧目录不覆盖：
  环境.json        机器配置和软件版本（CPU、内存、GPU、驱动、CUDA、PyTorch、Ultralytics……）
  args.yaml        Ultralytics 实际用的全部训练参数
  results.csv      每个 epoch 的训练 / 验证损失、P、R、mAP50、mAP50-95、学习率、累计耗时
  weights/         best.pt（val 上 mAP50-95 最高的那轮）、last.pt
  *.png / *.jpg    Ultralytics 自带的图：PR 曲线、混淆矩阵、训练批次和验证集预测样例
  val_best/        best.pt 在 val 上重新评估一遍的结果和图
  summary.json     最终指标、最佳 epoch、训练用时

没有单独的 test 集（20261208 定）：val 既用来选 best.pt，也用来报指标。

用法（在作业根目录）：
  CUDA_VISIBLE_DEVICES=1 python src/train.py --name yolo26n_e150
"""

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def parse_value(v: str):
    """--set 的值：训练环境里不一定装了 pyyaml，自己转。"""
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def machine_info() -> dict:
    """记下这次训练用的机器，报告里要写。"""
    mem_kb = sh("awk '/MemTotal/ {print $2}' /proc/meminfo")
    os_name = sh(". /etc/os-release 2>/dev/null && echo $PRETTY_NAME") or platform.platform()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"name": p.name, "显存_GB": round(p.total_memory / 1024**3, 1)})
    return {
        "主机名": socket.gethostname(),
        "操作系统": os_name,
        "内核": platform.release(),
        "架构": platform.machine(),
        "CPU": sh("lscpu | sed -n 's/^Model name: *//p' | head -1") or platform.processor(),
        "CPU_逻辑核数": os.cpu_count(),
        "内存_GB": round(int(mem_kb) / 1024**2, 1) if mem_kb.isdigit() else None,
        "可见GPU(CUDA_VISIBLE_DEVICES)": visible,
        "训练用GPU": gpus,
        "NVIDIA驱动": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
        "CUDA(PyTorch编译)": torch.version.cuda,
        "cuDNN": torch.backends.cudnn.version(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "Ultralytics": ultralytics.__version__,
        "记录时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="这次训练的名字，输出到 runs/<名字>/，已存在就报错")
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo26n.pt"), help="预训练权重")
    ap.add_argument("--data", default="data/own/data.yaml", help="数据集 yaml，相对作业根目录")
    ap.add_argument("--cfg", default="src/augment.yaml", help="增强参数 yaml，相对作业根目录")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=50, help="val mAP50-95 连续这么多轮不涨就提前停")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="0", help="单卡；用 CUDA_VISIBLE_DEVICES 选物理卡")
    ap.add_argument("--set", nargs="*", default=[], metavar="键=值",
                    help="临时覆盖 --cfg 里的某个参数，例如 --set fliplr=0（数字、true/false 自动转换，其余当字符串）")
    args = ap.parse_args()

    out = ROOT / "runs" / args.name
    if out.exists():
        raise SystemExit(f"{out} 已存在，换个 --name（旧结果不覆盖）")

    env = machine_info()
    print(json.dumps(env, ensure_ascii=False, indent=1), flush=True)

    model = YOLO(args.model)
    # Ultralytics 建好输出目录后马上写环境信息，训练中途出错也留得下
    model.add_callback("on_pretrain_routine_start",
                       lambda tr: (Path(tr.save_dir) / "环境.json").write_text(json.dumps(env, ensure_ascii=False, indent=1)))

    t0 = time.time()
    extra = {k: parse_value(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    model.train(
        data=str(ROOT / args.data),
        cfg=str(ROOT / args.cfg),
        epochs=args.epochs, patience=args.patience, batch=args.batch, imgsz=args.imgsz,
        workers=args.workers, seed=args.seed, deterministic=True, device=args.device,
        cache=False,  # cache="ram" 会让结果不可复现，"disk" 会把 4K 原图解码后整张存盘（20+ GB），所以不缓存
        project=str(ROOT / "runs"), name=args.name, exist_ok=False, plots=True,
        **extra,
    )
    train_min = (time.time() - t0) / 60

    best = out / "weights" / "best.pt"
    with open(out / "results.csv") as f:  # best.pt 存盘时 epoch 字段被清成 -1，按 mAP50-95 最高的一轮找
        rows = list(csv.DictReader(f))
    best_row = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    best_epoch = int(best_row["epoch"])
    m = YOLO(str(best)).val(data=str(ROOT / args.data), split="val", imgsz=args.imgsz, batch=args.batch,
                            device=args.device, plots=True, project=str(out), name="val_best", exist_ok=True)
    summary = {
        "名字": args.name,
        "模型": Path(args.model).name,
        "数据": args.data,
        "增强参数": args.cfg,
        "参数": vars(args),
        "best.pt 所在 epoch": best_epoch,
        "实际训练 epoch 数": len(rows),
        "训练用时_分钟": round(train_min, 1),
        "val 指标（best.pt）": {
            "P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4),
            "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
        },
        "推理速度_ms每张（GPU，含前后处理）": {k: round(v, 2) for k, v in m.speed.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
