"""按课程评测页的说明在本地给 predict_txt.py 的结果打分：mAP@0.5 和 mAP@0.5:0.95。

  python3 src/eval_txt.py <结果.txt> --gt <真值.txt> --classes <classes.txt>

真值 txt 每行：图片名 类别号 cx cy w h。`--make-gt <真值.txt>` 用本项目 val 的标注生成它。
匹配方式（Pascal VOC）：同类的预测框按置信度从高到低，找同图同类 IoU 最大的真值框；
IoU 够且那个真值框还没被占用算对，否则算错。AP 是 PR 曲线包络下的面积，mAP 只对真值里出现的类别平均。
--gt 也可以给一个 YOLO 数据集目录（images/ + labels/）。--only <名单.txt> 只算名单里的图（每行一个图片名）。
--acc 另外算「品牌判对」：每个真值框找 IoU 最大的预测车（框分 ≥ 0.25、IoU ≥ 0.5），看它分数最高的品牌对不对，没框到算错；
只适用于方法二 -multi 的输出（同一个框各品牌分数相加约等于框的置信度）。
评测页没写 AP 的插值方式，所以本地分数可能和网页有小差别。
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_txt import read_classes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IOUS = np.linspace(0.5, 0.95, 10)


def corners(v):
    cx, cy, w, h = map(float, v)
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def average_precision(tp: np.ndarray, n_gt: int) -> float:
    if not len(tp):
        return 0.0
    c = np.cumsum(tp)
    r = np.concatenate([[0], c / n_gt, [1]])
    p = np.concatenate([[1], c / np.arange(1, len(tp) + 1), [0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def score(preds: list, gts: list) -> dict[int, np.ndarray]:
    """preds：(图, 类, 分数, 框)；gts：(图, 类, 框)。返回 类 → 10 档 IoU 的 AP。"""
    out = {}
    for k in sorted({g[1] for g in gts}):
        boxes = defaultdict(list)
        for im, c, b in gts:
            if c == k:
                boxes[im].append(b)
        ps = sorted((p for p in preds if p[1] == k), key=lambda p: -p[2])
        best = []
        for im, _, _, b in ps:
            v = [iou(b, g) for g in boxes.get(im, [])]
            best.append((im, int(np.argmax(v)), max(v)) if v else (im, -1, 0.0))
        ap = []
        for t in IOUS:
            used, tp = set(), np.zeros(len(ps))
            for i, (im, j, v) in enumerate(best):
                if v >= t and (im, j) not in used:
                    used.add((im, j))
                    tp[i] = 1
            ap.append(average_precision(tp, sum(map(len, boxes.values()))))
        out[k] = np.array(ap)
    return out


def accuracy(preds: list, gts: list) -> tuple[float, dict[int, float]]:
    cars = defaultdict(lambda: defaultdict(dict))
    for im, k, s, b in preds:
        cars[im][b][k] = s
    hit = defaultdict(list)
    for im, k, g in gts:
        v, ks = max(((iou(g, b), ks) for b, ks in cars[im].items() if sum(ks.values()) >= 0.25), key=lambda t: t[0], default=(0, {}))
        hit[k].append(v >= 0.5 and max(ks, key=ks.get) == k)
    return float(np.mean(sum(hit.values(), []))), {k: float(np.mean(v)) for k, v in hit.items()}


def _box_scores(preds: list) -> dict:
    out = defaultdict(float)
    for im, _, s, b in preds:
        out[im, b] += s
    return out


def read_gt(path: Path) -> list:
    if path.is_dir():
        rows = [[f.stem, *ln.split()] for f in sorted((path / "labels").glob("*.txt")) for ln in f.read_text().splitlines() if ln.strip()]
    else:
        rows = [ln.rsplit(" ", 5) for ln in path.read_text().splitlines()]
    return [(r[0], int(r[1]), corners(r[2:6])) for r in rows]


def make_gt(path: Path, cls: dict[str, int]) -> None:
    ann = json.loads((ROOT / "data/own_brand" / "标注.json").read_text())["crops"]
    lines = []
    for f in sorted((ROOT / "data" / "own" / "labels" / "val").glob("*.txt")):
        rows = [ln.split() for ln in f.read_text().splitlines() if ln.strip()]
        for i, r in enumerate(rows, 1):
            lines.append(" ".join([f.stem, str(cls[ann[f"{f.stem}_b{i}"]["brand"]]), *r[1:]]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"真值 {len(lines)} 个框 → {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", nargs="?")
    ap.add_argument("--gt")
    ap.add_argument("--classes", required=True)
    ap.add_argument("--make-gt")
    ap.add_argument("--only")
    ap.add_argument("--acc", action="store_true")
    args = ap.parse_args()
    cls = read_classes(Path(args.classes))
    if args.make_gt:
        make_gt(Path(args.make_gt), cls)
    if not args.pred:
        return
    gts = read_gt(Path(args.gt or args.make_gt))
    preds = [(r[0], int(r[1]), float(r[2]), corners(r[3:])) for r in (ln.rsplit(" ", 6) for ln in Path(args.pred).read_text().splitlines())]
    if args.only:
        keep = set(Path(args.only).read_text().split("\n"))
        gts, preds = [g for g in gts if g[0] in keep], [p for p in preds if p[0] in keep]
    res, names = score(preds, gts), list(cls)
    print(f"图 {len({g[0] for g in gts})}  车 {len(gts)}")
    acc, per = accuracy(preds, gts) if args.acc else (None, {})
    for k, a in res.items():
        print(f"{names[k]:8s} 真值 {sum(g[1] == k for g in gts):3d}  AP50 {a[0]:.3f}  AP50-95 {a.mean():.3f}" + (f"  判对 {per[k]:.2f}" if per else ""))
    m = np.array(list(res.values()))
    print(f"mAP@0.5 {m[:, 0].mean():.4f}   mAP@0.5:0.95 {m.mean():.4f}" + (f"   品牌判对 {acc:.4f}   各品牌平均 {np.mean(list(per.values())):.4f}" if per else ""))
    box = score([(im, 0, s, b) for (im, b), s in _box_scores(preds).items()], [(g[0], 0, g[2]) for g in gts])[0]
    print(f"只看框 AP50 {box[0]:.4f}   AP50-95 {box.mean():.4f}")


if __name__ == "__main__":
    main()
