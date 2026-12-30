"""数据体检（不靠模型的部分）：坏文件、标注格式、框异常、重复图和它们的标注是否一致、类别和来源分布。

  python src/eda.py            # 只读原数据，结果写到 结果/数据/数据清洗-20261230/体检.json、重复图.csv

范围：老师训练集 data/teacher_train/、自己标注的 data/own/（train + val）、老师验证集 data/teacher_val/、测试集 data/test/（只看图，没有标注）。
重复图的判定见 dedupe.py。
"""

import collections
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from build_merged import EXTS
from dedupe import rotate_box, same_pairs
from eval_txt import corners, iou
from predict_txt import read_classes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "结果/数据/数据清洗-20261230"
NAMES = list(read_classes(ROOT / "data/test/classes.txt"))


def listing() -> list[tuple[str, Path, Path | None]]:
    ls = lambda d: sorted(p for p in (ROOT / d).rglob("*") if p.suffix.lower() in EXTS and p.name[0] != ".")
    out = [("老师训练", p, ROOT / f"data/teacher_train/labels/{p.stem}.txt") for p in ls("data/teacher_train/images")]
    out += [("自己", p, ROOT / f"data/own/labels/{p.parent.name}/{p.stem}.txt") for p in ls("data/own/images")]
    out += [("老师验证", p, ROOT / f"data/teacher_val/labels/{p.stem}.txt") for p in ls("data/teacher_val/images")]
    return out + [("测试", p, None) for p in ls("data/test")]


def look(p: Path) -> tuple:
    """(宽, 高, 清晰度, 错误)。清晰度 = 缩到长边 512 后拉普拉斯的方差，越小越糊。"""
    try:
        im = Image.open(p)
        im.draft("L", (1024, 1024))
        w, h = Image.open(p).size
        g = ImageOps.exif_transpose(im).convert("L")
        if Image.open(p).getexif().get(274, 1) >= 5:
            w, h = h, w
        g.thumbnail((512, 512))
        a = np.asarray(g, np.float32)
        lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
        return w, h, float(lap.var()), None
    except Exception as e:
        return 0, 0, 0.0, f"{type(e).__name__}: {e}"


def labels(src: str, p: Path, lab: Path | None, crops: dict) -> tuple[list, list]:
    """→ ([(品牌, 角点框)], [问题])"""
    if lab is None:
        return [], []
    if not lab.exists():
        return [], ["没有标注文件"]
    objs, bad = [], []
    for k, r in enumerate(map(str.split, lab.read_text().splitlines())):
        if not r:
            continue
        try:
            v = [float(x) for x in r[1:5]]
            brand = NAMES[int(r[0])] if src != "自己" else crops[f"{p.stem}_b{k + 1}"]["brand"]
            assert len(r) == 5 and int(r[0]) >= 0
        except Exception:
            bad.append("标注行格式错")
            continue
        b = corners(v)
        if v[2] <= 0 or v[3] <= 0:
            bad.append("框宽高为零")
            continue
        if min(b) < -.01 or max(b) > 1.01:
            bad.append("框超出图片")
        if v[2] * v[3] < .002:
            bad.append("框极小（不到画面 0.2%）")
        for n, q in objs:
            if iou(b, q) > .8:
                bad.append("同一辆车框了两次" + ("，品牌还不同" if n != brand else ""))
        objs.append((brand, b))
    if not objs:
        bad.append("一辆车都没标")
    return objs, bad


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0, L = time.time(), listing()
    crops = json.loads((ROOT / "data/own_brand/标注.json").read_text())["crops"]
    with ProcessPoolExecutor(6) as ex:
        V = list(ex.map(look, [p for _, p, _ in L], chunksize=16))
    A = [labels(s, p, l, crops) for s, p, l in L]
    src = [s for s, *_ in L]
    pairs = same_pairs([p for _, p, _ in L])
    print("重复图用时", round(time.time() - t0), "秒")
    cmp_, rows = collections.defaultdict(collections.Counter), []
    for i, j, d, c, k in pairs:
        key = "—".join(sorted({src[i], src[j]}, key=["老师训练", "自己", "老师验证", "测试"].index)) if src[i] != src[j] else src[i] + "内部"
        cmp_[key]["对"] += 1
        a, b = [(n, rotate_box(q, k)) for n, q in A[i][0]], A[j][0]
        r = ""
        if L[i][2] and L[j][2]:
            m = [(x, y) for x in a for y in b if iou(x[1], y[1]) >= .5]
            if len(m) < max(len(a), len(b)):
                r = "框数或位置不同"
            if any(x[0] != y[0] for x, y in m):
                r += " 品牌不同：" + "；".join(f"{x[0]}/{y[0]}" for x, y in m if x[0] != y[0])
            cmp_[key]["配上的车"] += len(m)
            cmp_[key]["品牌不同的车"] += sum(x[0] != y[0] for x, y in m)
            cmp_[key]["框数不同的图对"] += len(a) != len(b)
        rows.append([key, L[i][1].name, L[j][1].name, d, c, r.strip()])
    with open(OUT / "重复图.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["范围", "图1", "图2", "指纹差", "彩色差", "标注差别"])
        w.writerows(rows)
    out = {}
    for s in ("老师训练", "自己", "老师验证", "测试"):
        I = [i for i in range(len(L)) if src[i] == s]
        n = collections.Counter(b for i in I for b, _ in A[i][0])
        areas = [(q[2] - q[0]) * (q[3] - q[1]) for i in I for _, q in A[i][0]]
        out[s] = {"图": len(I), "车": sum(n.values()), "坏文件": [(L[i][1].name, V[i][3]) for i in I if V[i][3]],
                  "各类车数": {k: n[k] for k in NAMES}, "标注问题": collections.Counter(b for i in I for b in A[i][1]),
                  "问题图": {b: [L[i][1].name for i in I if b in A[i][1]][:400] for b in {b for i in I for b in A[i][1]}},
                  "短边分位": np.percentile([min(V[i][:2]) for i in I], [1, 10, 50, 90]).tolist(),
                  "短边小于400": sum(min(V[i][:2]) < 400 for i in I),
                  "清晰度分位": np.round(np.percentile([V[i][2] for i in I], [1, 5, 50]), 1).tolist(),
                  "车占画面分位": np.round(np.percentile(areas, [5, 50, 95]), 3).tolist() if areas else None,
                  "每图车数": dict(sorted(collections.Counter(len(A[i][0]) for i in I).items()))}
    out["重复图"] = {k: dict(v) for k, v in cmp_.items()}
    (OUT / "体检.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for s, d in out.items():
        print(s, json.dumps({k: v for k, v in d.items() if k not in ("问题图",)} if s != "重复图" else d, ensure_ascii=False)[:1500], "\n")


if __name__ == "__main__":
    main()
