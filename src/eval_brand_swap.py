"""找车模型不变、只换品牌模型时，在考卷上比较新旧两版（同样的框、同样的裁图，只有品牌概率不同）。

  python src/eval_brand_swap.py <新 cls-s*.pt 所在目录> <结果输出目录>

读旧版的 结果/方法二/方法二-合并数据-20261230/逐框概率.json（框、分数、旧模型概率），补上新模型的概率（记作 kd-s0/1/2），
写 逐框概率.json、验证集成绩.json（格式同旧版），并对考卷照片重复抽样，给出新旧之差的 95% 区间。
"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from eval_txt import accuracy, read_gt, score
from pipeline import IMG_EXTS, load_image
from pipeline_whole import square_crop
from predict_txt import read_classes

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "结果/方法二/方法二-合并数据-20261230"
N = list(read_classes(ROOT / "data/test/classes.txt"))
V2, V3 = ["m-s-s0", "m-s-s1", "m-s-s2"], ["kd-s0", "kd-s1", "kd-s2"]


def predict(models_dir: Path) -> list[dict]:
    D = [r for r in json.loads((OLD / "逐框概率.json").read_text()) if r["d"] == "new"]
    M = [YOLO(str(p)) for p in sorted(models_dir.glob("cls-s*.pt"))]
    assert len(M) == 3
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    by = defaultdict(list)
    for r in D:
        by[r["s"], r["im"]].append(r)
    for (s, im), rs in by.items():
        d = ROOT / ("data/teacher_val" if s == "val" else "data/test") / "images"
        p = next(q for q in d.iterdir() if q.stem == im and q.suffix.lower() in IMG_EXTS)
        a = Image.fromarray(load_image(p)[:, :, ::-1])
        g = [np.ascontiguousarray(np.asarray(square_crop(a, tuple(r["b"])))[:, :, ::-1]) for r in rs]
        for k, m in zip(V3, M):
            for r, o in zip(rs, m.predict(g, imgsz=320, verbose=False, device=dev)):
                q = {o.names[i]: v for i, v in enumerate(o.probs.data.tolist())}
                r["p"][k] = [round(q[n], 5) for n in r["names"]]
    return D


def rows(D, ms, keep):
    return [(r["im"], N.index(n), r["c"] * float(v), tuple(r["b"])) for r in D if r["s"] == "val" and r["im"] in keep
            for n, v in zip(r["names"], np.mean([r["p"][m] for m in ms], 0)) if v >= .01]


_S = {}


def _init(*a):
    _S["d"] = a


def _boot(seed):
    gt, A, B = _S["d"]
    ims = sorted({g[0] for g in gt})
    c = Counter(np.random.default_rng(seed).choice(ims, len(ims)).tolist())
    dup = lambda L: [(f"{x[0]}#{k}", *x[1:]) for x in L for k in range(c[x[0]])]
    G, out = dup(gt), []
    for P in (A, B):
        P = dup(P)
        s = np.array(list(score(P, G).values()))
        out += [accuracy(P, G)[0], s[:, 0].mean(), s.mean()]
    return np.array(out[3:]) - np.array(out[:3])


def main() -> None:
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    f = out / "逐框概率.json"
    D = json.loads(f.read_text()) if f.exists() else predict(Path(sys.argv[1]))
    f.write_text(json.dumps(D))
    gt = read_gt(ROOT / "data/teacher_val")
    C = set((OLD / "考卷-531张.txt").read_text().split("\n"))
    S = {531: C, 705: {g[0] for g in gt}, 530: set((OLD / "考卷-530张.txt").read_text().split("\n"))}      # 530：再去掉后来发现和训练图同图的一张
    Q = []
    for sub, keep in S.items():
        G = [g for g in gt if g[0] in keep]
        for n, ms in [("v2.0", V2), ("v3", V3)] + ([(m, [m]) for m in V2 + V3] if sub == 531 else []):
            P = rows(D, ms, keep)
            r, (acc, per) = score(P, G), accuracy(P, G)
            m = np.array(list(r.values()))
            Q.append(dict(name=n, sub=sub, acc=acc, macro=float(np.mean(list(per.values()))), map50=float(m[:, 0].mean()), map=float(m.mean()),
                          ap={N[k]: float(v[0]) for k, v in r.items()}, rec={N[k]: v for k, v in per.items()}))
            print(sub, n, *(f"{k} {Q[-1][k]:.4f}" for k in ("acc", "macro", "map50", "map")), flush=True)
    G = [g for g in gt if g[0] in C]
    with ProcessPoolExecutor(8, initializer=_init, initargs=(G, rows(D, V2, C), rows(D, V3, C))) as ex:
        B = np.array(list(ex.map(_boot, range(400), chunksize=10)))
    ci = {k: [float(np.percentile(B[:, i], q)) for q in (2.5, 97.5)] for i, k in enumerate(("acc", "map50", "map"))}
    print("新 − 旧 95% 区间", {k: [round(x, 4) for x in v] for k, v in ci.items()})
    (out / "验证集成绩.json").write_text(json.dumps({"成绩": Q, "新减旧95%区间": ci}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
