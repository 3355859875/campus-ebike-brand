"""五折交叉验证：每辆车、每张图都由没见过它的模型来预测，用来找可疑标注，也用来比较清洗前后。

  python cv_labels.py cls <n|s|m> <折> --out <目录> [--fix 品牌修正.json] [--seed 0] [--imgsz 320]   # 品牌模型
  python cv_labels.py det <n|s> <折> --out <目录> [--add 补框.json] [--imgsz 640]                  # 找车模型

数据是 data_merged/（build_merged.py 的输出，train 和 val 合在一起重新分折，按图片分，同一张图的车在同一折）。
--fix {裁剪图名: 新品牌，或 null 表示不用} 和 --add {图名: [补的框]} 只改训练的那几折；留出的那一折用原标注，全部预测。
轮数固定、取最后一轮，不用留出的那一折挑轮次。输出 <目录>/<任务>-<模型>-s<种子>-f<折>.json。
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("task", choices=["cls", "det"])
ap.add_argument("size")
ap.add_argument("fold", type=int)
ap.add_argument("--out", required=True)
ap.add_argument("--fix")
ap.add_argument("--add")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--imgsz", type=int)
ap.add_argument("--epochs", type=int)
ap.add_argument("--data", default="data_merged")
ap.add_argument("--weights", default="weights")
a = ap.parse_args()

from ultralytics import YOLO  # noqa: E402

K = 5
fold = lambda im: int(hashlib.md5(im.encode()).hexdigest(), 16) % K
DATA, OUT = Path(a.data).resolve(), Path(a.out).resolve()
tag = f"{a.task}-{a.size}{a.imgsz or ''}-s{a.seed}-f{a.fold}"
work = OUT / "work" / tag
shutil.rmtree(work, ignore_errors=True)
fix = json.loads(Path(a.fix).read_text()) if a.fix else {}
add = json.loads(Path(a.add).read_text()) if a.add else {}
common = dict(project=str(OUT / "runs"), name=tag, exist_ok=True, seed=a.seed, device=0, plots=False, verbose=False, workers=5, patience=1000)

if a.task == "cls":
    held = []
    for p in sorted(DATA.glob("brand/*/*/*.jpg")):
        im, brand = p.stem.rsplit("_", 1)[0], p.parent.name
        out = fold(im) == a.fold
        if out:
            held.append(p)
        else:
            brand = fix.get(p.stem, brand)
            if brand is None:
                continue
        d = work / ("val" if out else "train") / brand
        d.mkdir(parents=True, exist_ok=True)
        os.symlink(p, d / p.name)
    for b in {p.parent.name for p in DATA.glob("brand/*/*/*.jpg")}:
        for s in ("train", "val"):
            (work / s / b).mkdir(parents=True, exist_ok=True)
    m = YOLO(f"{a.weights}/yolo26{a.size}-cls.pt")
    m.train(data=str(work), epochs=a.epochs or 50, imgsz=a.imgsz or 320, batch=64, scale=0.4, fliplr=0.5, dropout=0.2, optimizer="AdamW", lr0=0.001, **common)
    m = YOLO(OUT / "runs" / tag / "weights/last.pt")
    res = {}
    for i in range(0, len(held), 64):
        for p, r in zip(held[i:i + 64], m.predict([str(x) for x in held[i:i + 64]], imgsz=a.imgsz or 320, device=0, verbose=False)):
            res[p.stem] = {"y": p.parent.name, "p": {r.names[k]: round(float(v), 5) for k, v in enumerate(r.probs.data.tolist())}}
else:
    held = []
    for p in sorted(DATA.glob("detect/images/*/*.jpg")):
        out = fold(p.stem) == a.fold
        held += [p] if out else []
        s = "val" if out else "train"
        for d, q in (("images", p), ("labels", DATA / f"detect/labels/{p.parent.name}/{p.stem}.txt")):
            (work / d / s).mkdir(parents=True, exist_ok=True)
            if d == "labels" and not out and p.stem in add:
                new = "".join(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n" for x1, y1, x2, y2 in add[p.stem])
                (work / d / s / q.name).write_text(q.read_text().rstrip("\n") + "\n" + new)
            else:
                os.symlink(q, work / d / s / q.name)
    y = work / "data.yaml"
    y.write_text(f'path: {work}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ["E-bike"]\n')
    m = YOLO(f"{a.weights}/yolo26{a.size}.pt")
    m.train(data=str(y), epochs=a.epochs or 50, imgsz=a.imgsz or 640, batch=32, mixup=0.05, **common)
    m = YOLO(OUT / "runs" / tag / "weights/last.pt")
    res = {}
    for i in range(0, len(held), 32):
        for p, r in zip(held[i:i + 32], m.predict([str(x) for x in held[i:i + 32]], imgsz=a.imgsz or 640, conf=0.05, device=0, verbose=False)):
            res[p.stem] = [[round(v, 5) for v in b] + [round(c, 4)] for b, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist())]
(OUT / f"{tag}.json").write_text(json.dumps(res))
shutil.rmtree(work)
