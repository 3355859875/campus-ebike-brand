"""数据总清单：把 data/ 下每张原图列成一行，写到 data/清单.csv，并打印汇总。

  uv run python src/inventory.py

只读原数据。列：数据集、文件、宽高（按 EXIF 转正）、车数、各品牌辆数、用途、清洗情况、原始文件、md5。
data/own_brand/、data/merged/ 是从这四份原图裁剪或复制出来的，不单独列，去向写在「用途」里。
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from eval_txt import read_classes

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "结果"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SETS = [("自己标注-训练", "own/images/train"), ("自己标注-验证", "own/images/val"), ("老师训练集", "teacher_train/images"),
        ("老师验证集", "teacher_val/images"), ("老师测试集", "test/images")]
OUT = DATA / "清单.csv"


def table(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def probe(p: Path) -> tuple[int, int, str]:
    with Image.open(p) as im:
        w, h = im.size
        if im.getexif().get(274, 1) in (5, 6, 7, 8):
            w, h = h, w
    return w, h, hashlib.md5(p.read_bytes()).hexdigest()


def main() -> None:
    names = list(read_classes(DATA / "test/classes.txt"))
    crops = json.loads((DATA / "own_brand/标注.json").read_text())["crops"]
    use = {(r["来源"], r["文件"]): r["去向"] for r in table(DATA / "merged/清单.csv")}
    paper = set((RES / "方法二/方法二-蒸馏-20261230/考卷-531张.txt").read_text().split("\n"))
    origin = {r["文件名"]: r["原始文件"] for r in table(DATA / "own/清单.csv")}
    clean = defaultdict(Counter)
    for r in table(RES / "数据/数据清洗-20261230/清洗清单.csv"):
        clean[r["文件"]][r["处理"]] += 1
    files = [(s, p) for s, d in SETS for p in sorted((DATA / d).iterdir()) if p.suffix.lower() in EXTS and p.name[0] != "."]
    with ProcessPoolExecutor(4) as ex:
        info = list(ex.map(probe, [p for _, p in files], chunksize=16))
    rows, total = [], defaultdict(Counter)
    for (s, p), (w, h, md5) in zip(files, info):
        own = s.startswith("自己")
        lab = DATA / (f"own/labels/{p.parent.name}" if own else f"{p.parents[1].name}/labels") / f"{p.stem}.txt"
        brands = Counter()
        if s != "老师测试集":
            for k, r in enumerate(map(str.split, lab.read_text().splitlines())):
                if r:
                    brands[crops[f"{p.stem}_b{k + 1}"]["brand"] if own else names[int(r[0])]] += 1
        if s == "老师测试集":
            what = "只出预测，交评测页"
        elif s == "老师验证集":
            what = "考卷" if p.stem in paper else "不进考卷（和方法一或本数据集里的图重复）"
        else:
            u = use[("自己" if own else "老师", p.name)]
            what = {"train": "训练", "val": "训练时内部验证"}.get(u, u)
        n = sum(brands.values())
        rows.append([s, p.relative_to(DATA), w, h, "" if s == "老师测试集" else n, " ".join(f"{b}×{c}" for b, c in brands.most_common()), what,
                     " ".join(f"{k}×{c}" for k, c in clean[p.name].items()) if what.startswith("训练") else "", origin.get(p.name, ""), md5])
        total[s].update({"图": 1, "车": n, **{f"_{b}": c for b, c in brands.items()}, "用途：" + ("和考卷同图" if what.startswith("和考卷") else "重复" if what.startswith("和 ") else what): 1})
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["数据集", "文件", "宽", "高", "车数", "品牌", "用途", "清洗", "原始文件", "md5"])
        w.writerows(rows)
    print(f"{len(rows)} 张 → {OUT.relative_to(ROOT)}")
    for s, c in total.items():
        print(s, dict(c))


if __name__ == "__main__":
    main()
