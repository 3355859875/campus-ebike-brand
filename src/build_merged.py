"""把老师的训练集和自己标注的数据合并成一套，供方法二的两个模型训练。

  uv run python src/build_merged.py            # 输出到 data/merged/，已存在就报错
  uv run python src/build_merged.py --clean    # 输出到 data/clean/：再套用 clean_labels.py 的清洗清单和补框

来源：data/teacher_train/（老师训练集）、data/own/（自己标注的 train + val，品牌取 data/own_brand/标注.json）。
去重：判定见 dedupe.py（20261230 改；data/merged/ 是用旧规则「指纹差 ≤ 20」建的，误判了 39 对白底商品图、漏了 3 对）。
  1. 和老师验证集（data/teacher_val/）或测试集（data/test/）同图的，一律不进训练；
  2. 两边都有的图只留老师那份（考试按老师的标注打分），老师训练集内部重复的只留第一份；
  3. 剩下的图按「同图分在同一边」随机留 10% 作内部验证，只用来挑最好的一轮，不当成绩。
输出：
  detect/images|labels/{train,val}/   找车模型用，单类 E-bike，长边缩到 960（训练时本来就会缩到 640）
  brand/{train,val}/<品牌>/           品牌模型用，车框外扩 10% 裁剪，灰边补成 512 正方形
  清单.csv                            每张图的来源、去向和原因
"""

import collections
import csv
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from dedupe import same_pairs
from pipeline_whole import square_crop
from predict_txt import read_classes

ROOT = Path(__file__).resolve().parents[1]
CLEAN = "--clean" in sys.argv
OUT = ROOT / ("data/clean" if CLEAN else "data/merged")
RES = ROOT / "结果/数据/数据清洗-20261230"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def export(job) -> int:
    src, name, side, objs, extra = job
    im = Image.open(src)
    im.draft("RGB", (1800, 1800))
    im = ImageOps.exif_transpose(im).convert("RGB")
    small = im.copy()
    small.thumbnail((960, 960), Image.LANCZOS)
    small.save(OUT / f"detect/images/{side}/{name}.jpg", quality=92)
    (OUT / f"detect/labels/{side}/{name}.txt").write_text(
        "".join(f"0 {' '.join(o[1])}\n" for o in objs)
        + "".join(f"0 {(a + c) / 2:.6f} {(b + d) / 2:.6f} {c - a:.6f} {d - b:.6f}\n" for a, b, c, d in extra))
    n = 0
    for i, (brand, r) in enumerate(objs):
        if brand is None:       # 标注不可信，框还用来训练找车，品牌不用
            continue
        x, y, w, h = map(float, r)
        c = square_crop(im, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        if c:
            c.save(OUT / f"brand/{side}/{brand}/{name}_{i}.jpg", quality=93)
            n += 1
    return n


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} 已存在（旧数据不覆盖）")
    names = list(read_classes(ROOT / "data/test/classes.txt"))
    crops = json.loads((ROOT / "data/own_brand/标注.json").read_text())["crops"]
    ls = lambda d: sorted(p for p in (ROOT / d).iterdir() if p.suffix.lower() in EXTS and p.name[0] != ".")
    pool = [("老师", p) for p in ls("data/teacher_train/images")] + [("自己", p) for s in ("train", "val") for p in ls(f"data/own/images/{s}")]
    exam = ls("data/teacher_val/images") + ls("data/test/images")
    n = len(pool)
    pairs = same_pairs([p for _, p in pool] + exam)
    leak = {i for i, j, *_ in pairs if i < n <= j}
    same = collections.defaultdict(set)
    for i, j, *_ in pairs:
        same[i].add(j)
        same[j].add(i)
    fix = {}
    if CLEAN:
        for r in csv.DictReader(open(RES / "清洗清单.csv", encoding="utf-8-sig")):
            fix[r["车"]] = r["新品牌"] or None
    add = json.loads((RES / "补框.json").read_text()) if CLEAN else {}

    rnd, kept, why, jobs = random.Random(0), [], {}, []
    for i, (src, p) in enumerate(pool):       # 老师的排在前面，所以同图时留老师那份
        if i in leak:
            why[i] = "和考卷同图，不用"
            continue
        dup = next((j for j in kept if j in same[i]), None)
        if dup is not None:
            why[i] = f"和 {pool[dup][1].name} 同图，不重复用"
            continue
        kept.append(i)
        side = "val" if rnd.random() < .1 else "train"
        why[i] = side
        lab = p.parents[1] / "labels" / f"{p.stem}.txt" if src == "老师" else ROOT / f"data/own/labels/{p.parent.name}/{p.stem}.txt"
        objs = []
        for k, r in enumerate(map(str.split, lab.read_text().splitlines())):
            if r:
                objs.append((names[int(r[0])] if src == "老师" else crops[f"{p.stem}_b{k + 1}"]["brand"], r[1:5]))
        name = f"{'t' if src == '老师' else 'o'}{i:04d}"
        objs = [(fix.get(f"{name}_{k}", b), r) for k, (b, r) in enumerate(objs)]
        jobs.append((p, name, side, objs, add.get(name, [])))
    for s in ("train", "val"):
        for d in ("images", "labels"):
            (OUT / f"detect/{d}/{s}").mkdir(parents=True)
        for n in names:
            (OUT / f"brand/{s}/{n}").mkdir(parents=True)
    (OUT / "detect/data.yaml").write_text('train: images/train\nval: images/val\nnc: 1\nnames: ["E-bike"]\n')
    with ProcessPoolExecutor(6) as ex:
        cars = sum(ex.map(export, jobs, chunksize=8))
    with open(OUT / "清单.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["来源", "文件", "去向"])
        w.writerows([s, p.name, why[i]] for i, (s, p) in enumerate(pool))
    c = collections.Counter((s, why[i] if why[i] in ("train", "val") else why[i].split("，")[-1]) for i, (s, _) in enumerate(pool))
    print(dict(c), "车", cars)
    for s in ("train", "val"):
        print(s, {n: len(list((OUT / f"brand/{s}/{n}").iterdir())) for n in names})


if __name__ == "__main__":
    main()
