"""方法二报告用的分析数据，全部从结果文件算，输出 结果/方法二/报告图数据-v3.0-20261230/数据.json。

考卷：老师验证集里没有和任何训练图重复的 531 张 / 678 辆。方法一 = v1.0 提交版的预测；方法二 = 最终版 v3.0（老师教出来的 26s 三个平均）。
"""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eval_txt import corners, iou, read_gt, score
from predict_txt import read_classes

ROOT = Path(__file__).resolve().parents[1]
RES, WHOLE, KD = ROOT / "结果", ROOT / "结果/方法二/方法二-合并数据-20261230", ROOT / "结果/方法二/方法二-蒸馏-20261230"
OUT = RES / "方法二/报告图数据-v3.0-20261230"
N = list(read_classes(ROOT / "data/test/classes.txt"))
FINAL = ["kd-s0", "kd-s1", "kd-s2"]


def load():
    keep = set((WHOLE / "考卷-531张.txt").read_text().split("\n"))
    gt = [g for g in read_gt(ROOT / "data/teacher_val") if g[0] in keep]
    cars = {"new": defaultdict(list), "old": defaultdict(list)}
    old = [r for r in json.loads((WHOLE / "逐框概率.json").read_text()) if r["d"] == "old"]        # 原来的找车模型，只用它的框
    for r in json.loads((KD / "逐框概率.json").read_text()) + old:
        if r["s"] == "val" and r["im"] in keep:
            p = np.mean([r["p"][m] for m in (FINAL if r["d"] == "new" else ["m-s-s0"])], 0)
            q = np.zeros(12)
            for n, v in zip(r["names"], p):
                q[N.index(n)] = v
            cars[r["d"]][r["im"]].append((tuple(r["b"]), r["c"], q))
    base1, basem = defaultdict(list), []
    for l in (RES / "方法一/老师验证集评测-20261230/预测-每车一个品牌.txt").read_text().splitlines():
        r = l.rsplit(" ", 6)
        if r[0] in keep:
            base1[r[0]].append((corners(r[3:]), int(r[1]), float(r[2])))
    for l in (RES / "方法一/老师验证集评测-20261230/预测-每车多个候选品牌.txt").read_text().splitlines():
        r = l.rsplit(" ", 6)
        if r[0] in keep:
            basem.append((r[0], int(r[1]), float(r[2]), corners(r[3:])))
    return gt, cars, base1, basem


def match(gt, boxes):
    """每个真值框 → IoU 最大的预测（框分 ≥ 0.25、IoU ≥ 0.5），没有就 None。"""
    out = []
    for im, _, g in gt:
        v, x = max(((iou(g, x[0]), x) for x in boxes[im] if x[1] >= 0.25), key=lambda t: t[0], default=(0, None))
        out.append(x if v >= 0.5 else None)
    return out


def ap50(preds, gts):
    return float(np.mean([v[0] for v in score(preds, gts).values()]))


_S = {}


def _boot(seed):
    gt, final, basem, hf, hb = _S["d"]
    ims = sorted({g[0] for g in gt})
    c = Counter(np.random.default_rng(seed).choice(ims, len(ims)).tolist())
    w = np.array([c[g[0]] for g in gt])
    dup = lambda L: [(f"{x[0]}#{k}", *x[1:]) for x in L for k in range(c[x[0]])]
    G = dup(gt)
    return [(hf * w).sum() / w.sum(), (hb * w).sum() / w.sum(), ap50(dup(final), G), ap50(dup(basem), G)]


def _init(d):
    _S["d"] = d


def main():
    gt, cars, base1, basem = load()
    y = np.array([g[1] for g in gt])
    mf, mold = match(gt, cars["new"]), match(gt, cars["old"])
    pf = np.array([-1 if x is None else int(x[2].argmax()) for x in mf])
    # 方法一的框分从它自己的多候选输出还原：Unknown 分 + 其他品牌里最高的分 = 框置信度
    acc = defaultdict(lambda: [0.0, 0.0])
    for im, k, s, b in basem:
        i = 0 if N[k] == "Unknown" else 1
        acc[im, b][i] = max(acc[im, b][i], s)
    det = {}
    for (im, b), v in acc.items():
        det.setdefault(im, []).append((b, sum(v)))
    dconf = lambda im, b: max(((iou(b, q), c) for q, c in det.get(im, [])), default=(0, 0))[1]
    b1 = {im: [(b, dconf(im, b), k) for b, k, _ in v] for im, v in base1.items()}
    mb = match(gt, defaultdict(list, b1))
    pb = np.array([-1 if x is None else x[2] for x in mb])
    hf, hb = (pf == y).astype(float), (pb == y).astype(float)
    final = [(im, k, c * float(p[k]), b) for im, L in cars["new"].items() for b, c, p in L for k in range(12) if p[k] >= .01]
    U, O = N.index("Unknown"), N.index("Other")

    def confusion(p):
        M = np.zeros((12, 13), int)
        for a, b in zip(y, p):
            M[a, 12 if b < 0 else b] += 1
        return M.tolist()

    def errors(p):
        k = y != U
        return {"判对": int((p == y).sum()), "没框到车": int((p < 0).sum()), "有品牌判成看不出": int((k & (p == U)).sum()),
                "判成别的品牌": int((k & (p >= 0) & (p != U) & (p != y)).sum()), "看不出判成某品牌": int((~k & (p >= 0) & (p != y)).sum())}

    area = np.array([(g[2][2] - g[2][0]) * (g[2][3] - g[2][1]) for g in gt])
    edges = [0, .05, .15, .3, .5, 1.01]
    size = [{"段": [a, b], "车": int(m.sum()), "方法一": float(hb[m].mean()), "方法二": float(hf[m].mean())}
            for a, b in zip(edges, edges[1:]) if (m := (area >= a) & (area < b)).sum()]
    conf = np.array([np.nan if x is None else x[2].max() for x in mf])
    ce = [0, .4, .6, .8, .9, 1.01]
    rel = [{"段": [a, b], "车": int(m.sum()), "平均概率": float(conf[m].mean()), "判对": float(hf[m].mean())}
           for a, b in zip(ce, ce[1:]) if (m := (conf >= a) & (conf < b)).sum()]
    box = {}
    for n, d in (("原来的找车模型", "old"), ("重训的找车模型", "new")):
        P = [(im, 0, c, b) for im, L in cars[d].items() for b, c, _ in L]
        box[n] = score(P, [(g[0], 0, g[2]) for g in gt])[0].tolist()
    with ProcessPoolExecutor(8, initializer=_init, initargs=((gt, final, basem, hf, hb),)) as ex:
        B = np.array(list(ex.map(_boot, range(400), chunksize=10)))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {
        "类别": N, "车数": len(gt), "图数": len({g[0] for g in gt}), "每类车数": {N[k]: int((y == k).sum()) for k in range(12)},
        "配对": {"都对": int((hf * hb).sum()), "只有方法二对": int((hf * (1 - hb)).sum()), "只有方法一对": int(((1 - hf) * hb).sum()), "都错": int(((1 - hf) * (1 - hb)).sum())},
        "混淆": {"方法一": confusion(pb), "方法二": confusion(pf)}, "错误": {"方法一": errors(pb), "方法二": errors(pf)},
        "方法一判看不出而有品牌": {"车": int(((pb == U) & (y != U)).sum()), "方法二判对": int(((pb == U) & (y != U) & (pf == y)).sum())},
        "车大小": size, "置信度": rel, "找车AP": box,
        "自助法": {"次数": len(B), "判对_方法二": ci(B[:, 0]), "判对_方法一": ci(B[:, 1]), "判对_差": ci(B[:, 0] - B[:, 1]),
                 "mAP50_方法二": ci(B[:, 2]), "mAP50_方法一": ci(B[:, 3]), "mAP50_差": ci(B[:, 2] - B[:, 3])},
        "核对": {"判对_方法二": float(hf.mean()), "判对_方法一": float(hb.mean()), "mAP50_方法二": ap50(final, gt), "mAP50_方法一": ap50(basem, gt)},
        "其他类里判对": {"方法一": float(hb[y == O].mean()), "方法二": float(hf[y == O].mean())},
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "数据.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "混淆"}, ensure_ascii=False))
    wrong = [[g[0], x[0], N[g[1]], N[int(x[2].argmax())], float(x[2].max())] for g, x in zip(gt, mf) if x is not None and x[2].argmax() != g[1]]
    (KD / "判错的车.json").write_text(json.dumps(sorted(wrong, key=lambda t: -t[4]), ensure_ascii=False))
    M = np.array(out["混淆"]["方法二"])
    print("方法二主要混淆", sorted(((int(M[i, j]), N[i], (N + ["没框到"])[j]) for i in range(12) for j in range(13) if i != j and M[i, j] >= 6), reverse=True))


if __name__ == "__main__":
    main()
