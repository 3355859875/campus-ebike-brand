"""品牌模型（方法二）是不是在看车标：把人工标过的车标盖住，看正确品牌的概率掉多少；再盖同样大小的别处作对照。

  python src/logo_cover_test.py -model cls.pt [cls2.pt ...] -images 名单.txt -out 结果.json

名单每行一个我们数据里的图片名（要选这个模型没训练过的图）。只统计模型原本判对、且标了车标的车。
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
GRAY = 114


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-model", required=True, nargs="+", help="多个模型时概率取平均")
    ap.add_argument("-device", default=None)
    ap.add_argument("-images", required=True)
    ap.add_argument("-out", required=True)
    ap.add_argument("-n", type=int, default=5, help="每辆车随机盖几次别处取平均")
    a = ap.parse_args()
    ok = set(Path(a.images).read_text().split())
    ann = json.loads((ROOT / "data/own_brand/标注.json").read_text())["crops"]
    ms, rnd = [YOLO(x) for x in a.model], random.Random(0)
    m = ms[0]
    ids = {n: i for i, n in m.names.items()}

    def prob(ims):
        out = []
        for i in range(0, len(ims), 64):
            b = [x[..., ::-1].copy() for x in ims[i:i + 64]]
            out += list(np.mean([[r.probs.data.cpu().numpy() for r in k.predict(b, imgsz=320, verbose=False, device=a.device)] for k in ms], 0))
        return np.array(out)

    cars = []
    for k, v in sorted(ann.items()):
        im, b = k.rsplit("_b", 1)
        p = next((q for s in ("train", "val") if (q := ROOT / f"data/own_brand/crops/{s}/{k}.jpg").exists()), None)
        if im not in ok or not v["features"] or p is None or v["brand"] not in ids:
            continue
        x = Image.open(p).convert("RGB")
        s = 512 / max(x.size)
        x = np.asarray(x.resize((max(1, round(x.width * s)), max(1, round(x.height * s))), Image.LANCZOS))
        h, w = x.shape[:2]
        boxes = []
        for f in v["features"]:
            cx, cy, bw, bh = f["b"]
            bw, bh = bw * 1.2, bh * 1.2
            boxes.append((int(max(0, cx - bw / 2) * w), int(max(0, cy - bh / 2) * h), int(np.ceil(min(1, cx + bw / 2) * w)), int(np.ceil(min(1, cy + bh / 2) * h))))
        cars.append((k, v["brand"], x, boxes))

    def pad(x):
        q = np.full((512, 512, 3), GRAY, np.uint8)
        h, w = x.shape[:2]
        q[(512 - h) // 2:(512 - h) // 2 + h, (512 - w) // 2:(512 - w) // 2 + w] = x
        return q

    def cover(x, bs):
        x = x.copy()
        for x1, y1, x2, y2 in bs:
            x[y1:y2, x1:x2] = GRAY
        return x

    def elsewhere(x, bs):
        """同样大小、在车框以内、不碰任何车标的位置。放不下返回 None。"""
        h, w = x.shape[:2]
        out = []
        for x1, y1, x2, y2 in bs:
            bw, bh = x2 - x1, y2 - y1
            for _ in range(200):
                u = rnd.randint(int(.08 * w), max(int(.08 * w), int(.92 * w) - bw))
                v = rnd.randint(int(.08 * h), max(int(.08 * h), int(.92 * h) - bh))
                if all(u + bw <= c[0] or u >= c[2] or v + bh <= c[1] or v >= c[3] for c in bs):
                    out.append((u, v, u + bw, v + bh))
                    break
            else:
                return None
        return out

    base = prob([pad(c[2]) for c in cars])
    rows, ims, idx = [], [], []
    for (k, brand, x, bs), p in zip(cars, base):
        if m.names[int(p.argmax())] != brand:
            continue
        alt = [elsewhere(x, bs) for _ in range(a.n)]
        if None in alt:
            continue
        rows.append({"车": k, "品牌": brand, "原来": float(p[ids[brand]]), "车标占图": sum((b[2] - b[0]) * (b[3] - b[1]) for b in bs) / x.shape[0] / x.shape[1]})
        for q in [bs, *alt]:
            ims.append(pad(cover(x, q)))
    P = prob(ims).reshape(len(rows), a.n + 1, -1)
    for r, p in zip(rows, P):
        i = ids[r["品牌"]]
        r.update(盖车标=float(p[0, i]), 盖车标后还对=bool(p[0].argmax() == i), 盖别处=float(p[1:, i].mean()), 盖别处后还对=float((p[1:].argmax(1) == i).mean()))
    g = lambda key: float(np.mean([r[key] for r in rows]))
    res = {"标了车标的车": len(cars), "其中判对并参加测试": len(rows), **{k: round(g(k), 3) for k in ("原来", "盖车标", "盖别处", "盖车标后还对", "盖别处后还对", "车标占图")},
           "盖车标比盖别处多掉0.3以上": round(float(np.mean([r["盖别处"] - r["盖车标"] > .3 for r in rows])), 3)}
    Path(a.out).write_text(json.dumps({"汇总": res, "每辆车": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
