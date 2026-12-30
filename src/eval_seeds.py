"""多随机种子：逐个种子评估 + 多种子集成评估。输出到 --out 目录（旧目录不覆盖）。

  ~/.local/bin/uv run python src/eval_seeds.py --out 结果/训练/多种子评估_20261208

模型 A 的种子：2026（原来的）、0、1、2；模型 B 的种子：42（原来的）、0、1、2。参数和原来的训练完全相同，只换种子。
做的事：
  1. 每个种子：模型 A、模型 B 的 val 指标（各训练目录的 summary.json，best.pt 在训练机上重新评估的结果）；
     模型 B + 投票在真值车框裁剪图上的品牌准确率（本机 CPU）。
  2. 按序号配对（A 第 k 个种子 + B 第 k 个种子）各跑一次整条流水线评估（src/eval_pipeline.py），得到流水线指标的均值和波动；
  3. 4 个 A + 4 个 B 的集成（src/pipeline.py 的集成方式）跑一次整条流水线评估，并算品牌准确率。
每组的模型目录在 <out>/模型/ 下（指向各训练 best.pt 的软链接），集成目录同时复制到 weights/ensemble/ 给接口和 Demo 用。
"""

import argparse
import os
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_vote import vote  # noqa: E402
from pipeline import Pipeline, load_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "结果"
SEEDS_A = [("2026", "yolo26n_e150_20261208"), ("0", "yolo26n_seed0_20261208"), ("1", "yolo26n_seed1_20261208"),
           ("2", "yolo26n_seed2_20261208")]
SEEDS_B = [("42", "brandB_yolo26n_aug_v1"), ("0", "brandB_yolo26n_aug_v1_seed0"), ("1", "brandB_yolo26n_aug_v1_seed1"),
           ("2", "brandB_yolo26n_aug_v1_seed2")]


def best(run: str) -> Path:
    return RES / f"训练/训练_{run}" / "weights" / "best.pt"


def link(dst: Path, src: Path) -> None:
    """相对路径的软链接：工作区在移动硬盘上换机器用，不能写死绝对路径。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(os.path.relpath(src.resolve(), dst.parent.resolve()))


def brand_accuracy(model_dir: Path) -> dict:
    """真值车框裁剪图（val 129 辆）→ 模型 B（或集成）→ 投票，和标注比。"""
    ann = json.loads((ROOT / "data/own_brand" / "标注.json").read_text())["crops"]
    pipe = Pipeline(model_dir, device="cpu")
    val = sorted((ROOT / "data/own_brand" / "crops" / "val").glob("*.jpg"))
    crops = [load_image(p) for p in val]
    # 一张一张送（和模型 B 对比表的算法一致）；成批送时 Ultralytics 会把每张都补边到 640×640，结果略有不同
    feats = [pipe.features([c])[0] for c in crops]
    ok, per, conf = 0, defaultdict(lambda: [0, 0]), Counter()
    for p, fs in zip(val, feats):
        g = ann[p.stem]["brand"]
        b = vote([x["f"] for x in fs], [x["conf"] for x in fs])["brand"]
        ok += b == g
        per[g][0] += b == g
        per[g][1] += 1
        if b != g:
            conf[f"{g}→{b}"] += 1
    known = [k for k in per if k != "Unknown"]
    return {"总准确率": round(ok / len(val), 4), "判对": ok, "车数": len(val),
            "有品牌的车准确率": round(sum(per[k][0] for k in known) / sum(per[k][1] for k in known), 4),
            "Unknown 准确率": round(per["Unknown"][0] / per["Unknown"][1], 4),
            "各品牌 对/总": {k: f"{a}/{n}" for k, (a, n) in sorted(per.items())},
            "错误(真→判)": dict(conf.most_common())}


def run_pipeline_eval(model_dir: Path, out: Path) -> dict:
    subprocess.run([sys.executable, str(ROOT / "src" / "eval_pipeline.py"), "--model", str(model_dir.relative_to(ROOT)),
                    "--out", str(out.relative_to(ROOT))], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads((out / "指标.json").read_text())


def pick(m: dict) -> dict:
    b = m["按品牌（mAP 只算 val 里出现的品牌）"]
    j = m["品牌判断（真值车框配上 IoU≥0.5、模型 A 分数≥0.25 的预测框）"]
    return {"品牌mAP50": b["mAP50"], "品牌mAP50-95": b["mAP50-95"], "框AP50": m["不分品牌（只看框）"]["AP50"],
            "框AP50-95": m["不分品牌（只看框）"]["AP50-95"], "品牌判对": j["判对"], "品牌准确率": j["准确率（含漏检）"],
            "各品牌AP50": {k: v["AP50"] for k, v in b["各品牌"].items()},
            "每张ms": m["速度_毫秒每张（平均，预热 3 次后）"]["合计"]}


def stats(xs: list[float]) -> dict:
    a = np.array(xs, float)
    return {"均值": round(float(a.mean()), 4), "标准差": round(float(a.std(ddof=1)), 4), "最小": round(float(a.min()), 4),
            "最大": round(float(a.max()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} 已存在，不覆盖")
    mdir = out / "模型"
    res = {"说明": "A 种子 2026/0/1/2，B 种子 42/0/1/2；参数和原训练相同。val 66 张 / 129 车，没有 test 集。",
           "模型A各种子": {}, "模型B各种子": {}, "配对流水线": {}, "集成": {}}

    for k, ((sa, ra), (sb, rb)) in enumerate(zip(SEEDS_A, SEEDS_B)):
        d = mdir / f"配对{k}_A{sa}_B{sb}"
        link(d / "detect.pt", best(ra))
        link(d / "brand.pt", best(rb))
        sA = json.loads((RES / f"训练/训练_{ra}" / "summary.json").read_text())
        sB = json.loads((RES / f"训练/训练_{rb}" / "summary.json").read_text())
        res["模型A各种子"][sa] = {"训练": ra, "最佳轮": sA["best.pt 所在 epoch"], "实际轮": sA["实际训练 epoch 数"],
                                 **sA["val 指标（best.pt）"]}
        res["模型B各种子"][sb] = {"训练": rb, "最佳轮": sB["best.pt 所在 epoch"], "实际轮": sB["实际训练 epoch 数"],
                                 **sB["val 指标（best.pt）"], "品牌准确率": brand_accuracy(d)}
        res["配对流水线"][f"A{sa}+B{sb}"] = pick(run_pipeline_eval(d, out / f"流水线_A{sa}_B{sb}"))
        print("done", sa, sb, flush=True)

    ens = mdir / "集成"
    for sa, ra in SEEDS_A:
        link(ens / f"detect-s{sa}.pt", best(ra))
    for sb, rb in SEEDS_B:
        link(ens / f"brand-s{sb}.pt", best(rb))
    res["集成"] = {"组成": "A×4（" + "、".join(s for s, _ in SEEDS_A) + "）+ B×4（" + "、".join(s for s, _ in SEEDS_B) + "）",
                   "流水线": pick(run_pipeline_eval(ens, out / "流水线_集成")), "品牌准确率": brand_accuracy(ens)}
    # 只集成模型 B（A 用原来的单模型），看提升来自哪一段
    half = mdir / "仅B集成"
    link(half / "detect.pt", best(SEEDS_A[0][1]))
    for sb, rb in SEEDS_B:
        link(half / f"brand-s{sb}.pt", best(rb))
    res["仅B集成"] = {"流水线": pick(run_pipeline_eval(half, out / "流水线_仅B集成"))}

    A = res["模型A各种子"].values()
    B = res["模型B各种子"].values()
    P = res["配对流水线"].values()
    res["汇总"] = {
        "模型A mAP50": stats([x["mAP50"] for x in A]), "模型A mAP50-95": stats([x["mAP50-95"] for x in A]),
        "模型B 特征mAP50": stats([x["mAP50"] for x in B]), "模型B 特征mAP50-95": stats([x["mAP50-95"] for x in B]),
        "模型B 品牌准确率": stats([x["品牌准确率"]["总准确率"] for x in B]),
        "流水线 品牌mAP50": stats([x["品牌mAP50"] for x in P]), "流水线 品牌mAP50-95": stats([x["品牌mAP50-95"] for x in P]),
        "流水线 品牌准确率": stats([x["品牌准确率"] for x in P]), "流水线 每张ms": stats([x["每张ms"] for x in P]),
    }
    (out / "汇总.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    w = ROOT / "weights" / "ensemble"
    if not w.exists():
        w.mkdir(parents=True)
        for p in sorted(ens.iterdir()):
            shutil.copy2(p.resolve(), w / p.name)
        (w / "说明.md").write_text(
            "# 多种子集成（" + out.name + " 生成）\n\n" + res["集成"]["组成"] + "。每个文件是对应训练的 best.pt 副本：\n\n"
            + "\n".join(f"- `detect-s{s}.pt` ← 训练 `{r}`" for s, r in SEEDS_A) + "\n"
            + "\n".join(f"- `brand-s{s}.pt` ← 训练 `{r}`" for s, r in SEEDS_B)
            + "\n\n融合方式见 `src/pipeline.py`。接口：`python3 src/predict.py -dir <图片> -model weights/ensemble -out <输出>`。\n")
    print(json.dumps(res["汇总"], ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k]["流水线"] for k in ("集成", "仅B集成")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
