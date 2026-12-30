"""在 val 上评估整条流水线（模型 A → 裁剪 → 模型 B → 投票）：按品牌算 P、R、mAP50、mAP50-95，并记录速度。

真值：data/own/labels/val 的车框 + data/own_brand/标注.json 里这辆车的品牌（裁剪图编号 = 原图名_b框序号）。
匹配和 AP 的算法直接用 Ultralytics 8.4.226 自己的（_match_iou、ap_per_class），和训练时报的指标口径一致。
评估时模型 A 的置信度阈值用 --det-conf（默认 0.05，比接口的 0.25 低，让 PR 曲线完整；
不用 0.001 是因为每个低分框都要再跑一次模型 B，太慢，而低于 0.05 的框对 AP 几乎没有贡献）。

输出到 --out 目录（旧目录不覆盖）：
  指标.json     各品牌和整体的指标、混淆统计、速度、设置
  预测.json     每张图每个框的预测（框、品牌、分数、各品牌票数）

用法（作业根目录）：
  ~/.local/bin/uv run python src/eval_pipeline.py --model weights/final --out 结果/方法一/流水线评估_<日期>
"""

import argparse
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import ultralytics
from ultralytics.engine.validator import _match_iou
from ultralytics.utils.metrics import ap_per_class, box_iou

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import Pipeline, load_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BRANDS = ["YADEA", "AIMA", "TAILG", "NineBot", "Luyuan", "NIU", "XDAO", "SUNRA", "JINJIAN", "LIMA", "Other", "Unknown"]
IOUV = np.linspace(0.5, 0.95, 10)


def ground_truth() -> dict:
    ann = json.loads((ROOT / "data/own_brand" / "标注.json").read_text())["crops"]
    gt = {}
    for img in sorted((ROOT / "data" / "own" / "images" / "val").glob("*.jpg")):
        lines = [ln for ln in (ROOT / "data" / "own" / "labels" / "val" / f"{img.stem}.txt").read_text().splitlines() if ln.strip()]
        im = load_image(img)
        H, W = im.shape[:2]
        rows = []
        for i, ln in enumerate(lines, 1):
            _, x, y, w, h = map(float, ln.split())
            rows.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H, ann[f"{img.stem}_b{i}"]["brand"]))
        gt[img] = rows
    return gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--det-conf", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", default="auto", choices=["auto", "openvino", "onnx", "pt"],
                    help="模型格式：auto = OpenVINO > ONNX > PyTorch")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} 已存在（旧结果不覆盖）")

    gt = ground_truth()
    pipe = Pipeline(ROOT / args.model, device=args.device, backend=args.backend)
    first = next(iter(gt))
    for _ in range(3):  # 预热
        pipe(first, det_conf=args.det_conf)

    stats, preds, times, matched = [], {}, [], Counter()
    for img, rows in gt.items():
        tm = {}
        objs = pipe(img, det_conf=args.det_conf, timing=tm)
        times.append(tm)
        preds[img.name] = objs
        tb = torch.tensor([r[:4] for r in rows], dtype=torch.float32).reshape(-1, 4)
        tc = np.array([BRANDS.index(r[4]) for r in rows])
        objs = sorted(objs, key=lambda o: -o["score"])
        pb = torch.tensor([o["box"] for o in objs], dtype=torch.float32).reshape(-1, 4)
        pc = np.array([BRANDS.index(o["brand"]) for o in objs], dtype=int)
        conf = np.array([o["score"] for o in objs])
        if len(objs) and len(rows):
            iou = box_iou(tb, pb).numpy()
            tp = _match_iou(iou * (tc[:, None] == pc[None, :]), IOUV)
            tp_agn = _match_iou(iou, IOUV)  # 不分品牌，只看框
            # 品牌混淆：每个真值车框找 IoU ≥ 0.5 里模型 A 分数最高的预测框，看品牌对不对（不管分数排序）
            for gi in range(len(rows)):
                cand = [j for j in range(len(objs)) if iou[gi, j] >= 0.5 and objs[j]["det_conf"] >= 0.25]
                if cand:
                    j = max(cand, key=lambda j: objs[j]["det_conf"])
                    matched[(rows[gi][4], objs[j]["brand"])] += 1
                else:
                    matched[(rows[gi][4], "漏检")] += 1
        else:
            tp = np.zeros((len(objs), len(IOUV)), dtype=bool)
            tp_agn = tp
            for r in rows:
                matched[(r[4], "漏检")] += 1
        stats.append((tp, conf, pc, tc, tp_agn))

    tp, conf, pc, tc, tp_agn = (np.concatenate([s[i] for s in stats]) for i in range(5))
    names = dict(enumerate(BRANDS))
    r = ap_per_class(tp, conf, pc, tc, names=names)
    p, rc, ap50_95 = r[2], r[3], r[5]
    classes = r[6].astype(int)
    per = {BRANDS[c]: {"真值车数": int((tc == c).sum()), "P": round(float(p[i]), 4), "R": round(float(rc[i]), 4),
                       "AP50": round(float(ap50_95[i, 0]), 4), "AP50-95": round(float(ap50_95[i].mean()), 4)}
           for i, c in enumerate(classes)}
    # 不分品牌（只看框）：所有类别当成一类，等于模型 A 在同样阈值下的检测指标
    r1 = ap_per_class(tp_agn, conf, np.zeros_like(pc), np.zeros_like(tc), names={0: "E-bike"})
    tsum = {k: round(float(np.mean([t[k] for t in times])) * 1000, 1) for k in ("读图", "模型A", "裁剪与模型B", "合计")}
    brand_ok = sum(n for (a, b), n in matched.items() if a == b)
    res = {
        "设置": {"模型目录": args.model, "模型文件": {k: [p.name for p in v] for k, v in pipe.model_files.items()},
                 "模型A置信度阈值": args.det_conf, "投票阈值": 0.25, "设备": args.device,
                 "imgsz": 640, "val 原图": len(gt), "val 车框": int(len(tc)),
                 "机器": f"{platform.machine()} {platform.processor() or ''} {platform.platform()}",
                 "PyTorch": torch.__version__, "Ultralytics": ultralytics.__version__,
                 "说明": "没有单独的 test 集；val 也用来选模型 B 的 best.pt 和选模型，指标偏乐观"},
        "按品牌（mAP 只算 val 里出现的品牌）": {
            "mAP50": round(float(ap50_95[:, 0].mean()), 4), "mAP50-95": round(float(ap50_95.mean()), 4),
            "P": round(float(p.mean()), 4), "R": round(float(rc.mean()), 4), "各品牌": per},
        "不分品牌（只看框）": {"AP50": round(float(r1[5][0, 0]), 4), "AP50-95": round(float(r1[5][0].mean()), 4)},
        "品牌判断（真值车框配上 IoU≥0.5、模型 A 分数≥0.25 的预测框）": {
            "判对": brand_ok, "真值车框": int(len(tc)), "准确率（含漏检）": round(brand_ok / len(tc), 4),
            "混淆（真→判，只列错的）": {f"{a}→{b}": n for (a, b), n in matched.most_common() if a != b}},
        "速度_毫秒每张（平均，预热 3 次后）": tsum,
        "平均每张车数（模型 A 阈值下）": round(float(np.mean([t["车数"] for t in times])), 2),
    }
    out.mkdir(parents=True)
    (out / "指标.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (out / "预测.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
