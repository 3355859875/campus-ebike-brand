"""把老师的训练集和自己标注的数据合并成一套，供方法二的两个模型训练。

  uv run python src/build_merged.py            # 输出到 data_merged/，已存在就报错

来源：passed_yolo_train/（老师训练集）、data/（自己标注的 train + val，品牌取 data_brand/标注.json）。
去重：图片缩成 17×16 灰度后算差分指纹，四个旋转方向里最小的汉明距离 ≤ 20 算同一张图。
  1. 和老师验证集（passed_yolo_val/）或测试集（test_images/）同图的，一律不进训练；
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from predict_txt import read_classes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_merged"
SAME = 20
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def fingerprint(p: Path) -> np.ndarray:
    im = Image.open(p)
    im.draft("L", (300, 300))
    g = ImageOps.exif_transpose(im).convert("L")
    h = []
    for r in (0, 90, 180, 270):
        d = np.asarray(g.rotate(r, expand=True).resize((17, 16), Image.BILINEAR), np.float32)
        h.append((d[:, 1:] > d[:, :-1]).ravel())
    return np.array(h, np.float32)


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a 的四个方向对 b 的正方向，取最小汉明距离。"""
    x, y = a.reshape(-1, 256), b[:, 0]
    return (x.sum(1)[:, None] + y.sum(1)[None] - 2 * x @ y.T).reshape(len(a), 4, -1).min(1)


def square_crop(im: Image.Image, box, size: int = 512) -> Image.Image | None:
    W, H = im.size
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    b = (max(0, x1 - .1 * w) * W, max(0, y1 - .1 * h) * H, min(1, x2 + .1 * w) * W, min(1, y2 + .1 * h) * H)
    if b[2] - b[0] < 3 or b[3] - b[1] < 3:
        return None
    c = im.crop(tuple(map(round, b)))
    s = size / max(c.size)
    c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.LANCZOS if s < 1 else Image.BICUBIC)
    q = Image.new("RGB", (size, size), (114,) * 3)
    q.paste(c, ((size - c.width) // 2, (size - c.height) // 2))
    return q


def export(job) -> int:
    src, name, side, objs = job
    im = Image.open(src)
    im.draft("RGB", (1800, 1800))
    im = ImageOps.exif_transpose(im).convert("RGB")
    small = im.copy()
    small.thumbnail((960, 960), Image.LANCZOS)
    small.save(OUT / f"detect/images/{side}/{name}.jpg", quality=92)
    (OUT / f"detect/labels/{side}/{name}.txt").write_text("".join(f"0 {' '.join(o[1])}\n" for o in objs))
    n = 0
    for i, (brand, r) in enumerate(objs):
        x, y, w, h = map(float, r)
        c = square_crop(im, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        if c:
            c.save(OUT / f"brand/{side}/{brand}/{name}_{i}.jpg", quality=93)
            n += 1
    return n


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} 已存在（旧数据不覆盖）")
    names = list(read_classes(ROOT / "test_images/classes.txt"))
    crops = json.loads((ROOT / "data_brand/标注.json").read_text())["crops"]
    ls = lambda d: sorted(p for p in (ROOT / d).iterdir() if p.suffix.lower() in EXTS and p.name[0] != ".")
    pool = [("老师", p) for p in ls("passed_yolo_train/images")] + [("自己", p) for s in ("train", "val") for p in ls(f"data/images/{s}")]
    exam = ls("passed_yolo_val/images") + ls("test_images/images")
    with ProcessPoolExecutor(6) as ex:
        H = np.array(list(ex.map(fingerprint, [p for _, p in pool] + exam, chunksize=16)))
    P, E = H[:len(pool)], H[len(pool):]
    leak = np.minimum(distance(P, E), distance(E, P).T).min(1) <= SAME
    D = distance(P, P)
    D = np.minimum(D, D.T)

    rnd, kept, why, jobs = random.Random(0), [], {}, []
    for i, (src, p) in enumerate(pool):       # 老师的排在前面，所以同图时留老师那份
        if leak[i]:
            why[i] = "和考卷同图，不用"
            continue
        dup = next((j for j in kept if D[i, j] <= SAME), None)
        if dup is not None:
            why[i] = f"和 {pool[dup][1].name} 同图，不重复用"
            continue
        kept.append(i)
        side = "val" if rnd.random() < .1 else "train"
        why[i] = side
        lab = p.parents[1] / "labels" / f"{p.stem}.txt" if src == "老师" else ROOT / f"data/labels/{p.parent.name}/{p.stem}.txt"
        objs = []
        for k, r in enumerate(map(str.split, lab.read_text().splitlines())):
            if r:
                objs.append((names[int(r[0])] if src == "老师" else crops[f"{p.stem}_b{k + 1}"]["brand"], r[1:5]))
        jobs.append((p, f"{'t' if src == '老师' else 'o'}{i:04d}", side, objs))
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
