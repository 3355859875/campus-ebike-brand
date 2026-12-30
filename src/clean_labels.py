"""自动清洗标注（不用人看），输出清单 结果/数据/数据清洗-20261230/清洗清单.csv，再由 build_merged.py --clean 用它重建数据。

  python src/clean_labels.py <交叉验证结果目录>

只处理训练用的图，考卷（老师验证集、测试集）一律不动。证据有三种，都不看考卷：
  概率：cv_labels.py 里没见过这张图的模型给出的 12 类概率（几个模型平均）；
  副本：同一张图被多人交过，别人标的品牌；
  文件名：文件名里写着品牌的单车图。
品牌规则（跑之前定死，没有按结果调）：
  可疑 = 副本标得不一样，或文件名和标注不一样，或给定品牌的概率 < 0.1 而另一类 ≥ 0.8；
  整批错 = 同一来源同一方向（A 标成 B）的可疑车 ≥ 5 辆，且占他标成 B 的车 ≥ 30%；
  可疑车：模型的首选得到副本、文件名或「整批错」支持 → 改成首选；没有支持 → 品牌训练里不用这辆。
框规则：没见过这张图的找车模型给分 ≥ 0.6、和已有框 IoU 都 < 0.3 的，当作漏标补上（只用于训练找车模型）。
"""

import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from dedupe import rotate_box, same_pairs
from eda import NAMES, OUT, ROOT, labels, listing
from eval_txt import iou

WORDS = {"YADEA": "yadea|雅迪|yadi", "AIMA": "aima|爱玛", "TAILG": "tailg|台铃|tailing", "NineBot": "ninebot|九号|jiuhao", "Luyuan": "luyuan|绿源|lvyuan",
         "NIU": "niu|小牛", "XDAO": "xdao|小刀|xiaodao", "SUNRA": "sunra|新日|xinri", "JINJIAN": "jinjian|金箭", "LIMA": "lima|立马"}


def std(n: str) -> str:
    return "Unknown" if n == "Unknow" else n


def name_brand(stem: str) -> str | None:
    s = stem.split("_", 1)[-1].lower()
    h = [k for k, w in WORDS.items() if any(re.search(r"(?<![a-z])" + x if x.isascii() else x, s) for x in w.split("|"))]
    return h[0] if len(h) == 1 else None


def main() -> None:
    cv = Path(sys.argv[1])
    cls, det, runs = collections.defaultdict(list), {}, collections.Counter()
    for f in sorted(cv.glob("cls-*.json")):
        runs[f.stem.rsplit("-", 1)[0]] += 1
        for k, v in json.loads(f.read_text()).items():
            cls[k].append([v["p"].get(n, 0) for n in NAMES])
    for f in sorted(cv.glob("det-*.json")):
        det.update(json.loads(f.read_text()))
    assert runs and set(runs.values()) == {5}, f"折数不全：{runs}"
    crops = json.loads((ROOT / "data/own_brand/标注.json").read_text())["crops"]
    # 顺序和 build_merged.py 一致：老师训练集在前，自己的 train、val 在后；t0012_0 = 第 12 张图的第 0 辆车
    L = [x for x in listing() if x[0] == "老师训练"]
    own = [x for x in listing() if x[0] == "自己"]
    L += [x for s in ("train", "val") for x in own if x[1].parent.name == s]
    A = [[(std(n), b) for n, b in labels(s, p, l, crops)[0]] for s, p, l in L]
    copies = collections.defaultdict(list)
    for i, j, _, _, k in same_pairs([p for _, p, _ in L]):
        copies[i].append((j, (4 - k) % 4))
        copies[j].append((i, k))
    who = lambda i: L[i][1].stem.split("_")[0] if L[i][0] == "老师训练" else "自己"
    rows, sus = [], collections.Counter()
    for key, ps in cls.items():
        im, k = key[1:].split("_")
        i, k = int(im), int(k)
        y, box = A[i][k]
        p = np.mean(ps, 0)
        top = NAMES[int(p.argmax())]
        top = std(top)
        P = {std(n): float(v) for n, v in zip(NAMES, p)}
        other = [n for j, r in copies[i] for n, b in A[j] if iou(rotate_box(b, r), box) >= .5]
        fn = name_brand(L[i][1].stem) if len(A[i]) == 1 and L[i][0] == "老师训练" else None
        why = []
        if any(o != y for o in other):
            why.append("副本标得不一样")
        if fn and fn != y:
            why.append("和文件名不一样")
        if P[y] < .1 and P[top] >= .8:
            why.append("模型强烈反对")
        if why and top != y:
            sus[who(i), y, top] += 1
        rows.append(dict(车=key, 文件=L[i][1].name, 来源=who(i), 标注=y, 首选=top, 标注概率=round(P[y], 3), 首选概率=round(P[top], 3), 副本="/".join(other), 文件名=fn or "", 原因="；".join(why)))
    total = collections.Counter((r["来源"], r["标注"]) for r in rows)
    batch = {(w, y, t) for (w, y, t), n in sus.items() if n >= 5 and n >= .3 * total[w, y] and w != "自己"}
    for r in rows:
        w = (r["来源"], r["标注"], r["首选"]) in batch
        if w and not r["原因"] and r["首选概率"] >= .5:
            r["原因"] = "整批标错"
        if not r["原因"]:
            r["处理"], r["新品牌"] = "保留", r["标注"]
        elif r["首选"] == r["标注"]:
            r["处理"], r["新品牌"] = "保留", r["标注"]        # 副本有分歧，但模型支持现在这份
        elif w or r["首选"] in r["副本"].split("/") or r["首选"] == r["文件名"]:
            r["处理"], r["新品牌"] = "改品牌", r["首选"]
        else:
            r["处理"], r["新品牌"] = "不用于品牌训练", ""
    with open(OUT / "清洗清单.csv", "w", newline="", encoding="utf-8-sig") as f:
        c = csv.DictWriter(f, rows[0])
        c.writeheader()
        c.writerows(rows)
    add, lost = {}, 0
    for key, bs in det.items():
        B = [b for _, b in A[int(key[1:])]]
        new = [b for b in bs if b[4] >= .6 and all(iou(b[:4], q) < .3 for q in B)]
        if new:
            add[key] = [b[:4] for b in new]
        lost += sum(all(iou(b[:4], q) < .3 for b in bs) for q in B)
    (OUT / "补框.json").write_text(json.dumps(add))
    out = {"模型": dict(runs), "车": len(rows), "处理": collections.Counter(r["处理"] for r in rows), "原因": collections.Counter(r["原因"] for r in rows if r["原因"]),
           "改品牌": collections.Counter(f"{r['标注']}→{r['新品牌']}" for r in rows if r["处理"] == "改品牌").most_common(),
           "不用": collections.Counter(f"{r['标注']}（模型认为 {r['首选']}）" for r in rows if r["处理"] == "不用于品牌训练").most_common(12),
           "整批错": [f"{y}→{t}：{sus[w, y, t]}/{total[w, y]} 辆" for w, y, t in batch], "交叉验证判对": float(np.mean([r["标注"] == r["首选"] for r in rows])),
           "漏标补框": {"图": len(add), "框": sum(map(len, add.values()))}, "有标注但模型完全没看到的框": lost}
    (OUT / "清洗统计.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
