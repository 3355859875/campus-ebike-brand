"""生成报告用的图（数字全部来自结果文件），输出到 report/图/。

  ~/.local/bin/uv run python src/report_figures.py --eval 结果/流水线评估_20261208

图_品牌分布.png        每个品牌的车数（train / val）
图_流水线各品牌AP.png  整条流水线在 val 上每个品牌的 AP50、AP50-95
图_品牌混淆矩阵.png    val 每个真值车框：真实品牌 → 流水线判出的品牌（含漏检）
图_预测示例.jpg        val 上几张图的预测结果（实线 = 预测：绿 = 品牌对，红 = 品牌错；白色虚线 = 真值车框）
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pipeline import BRANDS, ground_truth  # noqa: E402
from pipeline import load_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "图"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
CJK = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def setup_font() -> None:
    if Path(CJK).exists():
        font_manager.fontManager.addfont(CJK)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=CJK).get_name()
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def brand_distribution() -> None:
    ann = json.loads((ROOT / "data_brand" / "标注.json").read_text())["crops"]
    split = {p.stem: p.parent.name for p in (ROOT / "data_brand" / "crops").glob("*/*.jpg")}
    tr = Counter(a["brand"] for c, a in ann.items() if split[c] == "train")
    va = Counter(a["brand"] for c, a in ann.items() if split[c] == "val")
    order = sorted(BRANDS, key=lambda b: tr[b] + va[b])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    a = [tr[b] for b in order]
    v = [va[b] for b in order]
    ax.barh(y, a, height=0.62, color=BLUE, label="train", edgecolor="white", linewidth=1)
    ax.barh(y, v, left=a, height=0.62, color=ORANGE, label="val", edgecolor="white", linewidth=1)
    for i, b in enumerate(order):
        ax.text(a[i] + v[i] + 4, i, f"{a[i] + v[i]}（val {v[i]}）", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlabel("车数（每辆车一个框）")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(x + w for x, w in zip(a, v)) * 1.22)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("各品牌车数（共 1107 辆，train 978 / val 129）", color=INK, loc="left")
    fig.savefig(OUT / "图_品牌分布.png", dpi=200)
    plt.close(fig)


def per_brand_ap(m: dict) -> None:
    per = m["按品牌（mAP 只算 val 里出现的品牌）"]["各品牌"]
    order = sorted(per, key=lambda b: per[b]["AP50"])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4.4), constrained_layout=True)
    h = 0.36
    ax.barh(y + h / 2, [per[b]["AP50"] for b in order], height=h, color=BLUE, label="AP50")
    ax.barh(y - h / 2, [per[b]["AP50-95"] for b in order], height=h, color=ORANGE, label="AP50-95")
    for i, b in enumerate(order):
        ax.text(max(per[b]["AP50"], per[b]["AP50-95"]) + 0.015, i, f"{per[b]['AP50']:.2f}  （{per[b]['真值车数']} 辆）",
                va="center", color=INK, fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlim(0, 1.12)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    t = m["按品牌（mAP 只算 val 里出现的品牌）"]
    ax.set_title(f"流水线在 val 上各品牌的 AP（mAP50 {t['mAP50']:.3f}，mAP50-95 {t['mAP50-95']:.3f}）", color=INK, loc="left")
    fig.savefig(OUT / "图_流水线各品牌AP.png", dpi=200)
    plt.close(fig)


def confusion(gt: dict, preds: dict) -> None:
    labels = [b for b in BRANDS if any(r[4] == b for rows in gt.values() for r in rows)]
    cols = labels + [b for b in BRANDS if b not in labels] + ["漏检"]
    M = np.zeros((len(labels), len(cols)), dtype=int)
    for img, rows in gt.items():
        objs = [o for o in preds[img.name] if o["det_conf"] >= 0.25]
        for r in rows:
            cand = [o for o in objs if iou(r[:4], o["box"]) >= 0.5]
            p = max(cand, key=lambda o: o["det_conf"])["brand"] if cand else "漏检"
            M[labels.index(r[4]), cols.index(p)] += 1
    keep = [j for j, c in enumerate(cols) if M[:, j].sum() or c in labels]
    M, cols = M[:, keep], [cols[j] for j in keep]
    fig, ax = plt.subplots(figsize=(7.6, 5.6), constrained_layout=True)
    norm = M / M.sum(1, keepdims=True)
    ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"]),
              vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9, color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), [f"{b}（{M[i].sum()}）" for i, b in enumerate(labels)])
    ax.set_xlabel("流水线判出的品牌")
    ax.set_ylabel("真实品牌（车数）")
    ok = sum(M[i, cols.index(b)] for i, b in enumerate(labels))
    ax.set_title(f"val 品牌混淆（判对 {ok} / {M.sum()}；格子颜色 = 占该行的比例）", color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(OUT / "图_品牌混淆矩阵.png", dpi=200)
    plt.close(fig)


def examples(gt: dict, preds: dict, names: list[str]) -> None:
    font = ImageFont.truetype(CJK, 26)
    tiles = []
    by_name = {img.name: (img, rows) for img, rows in gt.items()}
    for n in names:
        img, rows = by_name[n]
        im = Image.fromarray(load_image(img)[:, :, ::-1])
        s = 900 / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)))
        d = ImageDraw.Draw(im)
        for r in rows:  # 真值：白色虚线
            x1, y1, x2, y2 = (v * s for v in r[:4])
            for k in range(int(x1), int(x2), 14):
                d.line([(k, y1), (min(x2, k + 7), y1)], fill="white", width=3)
                d.line([(k, y2), (min(x2, k + 7), y2)], fill="white", width=3)
            for k in range(int(y1), int(y2), 14):
                d.line([(x1, k), (x1, min(y2, k + 7))], fill="white", width=3)
                d.line([(x2, k), (x2, min(y2, k + 7))], fill="white", width=3)
        for o in preds[n]:
            if o["det_conf"] < 0.25:
                continue
            x1, y1, x2, y2 = (v * s for v in o["box"])
            truth = max(rows, key=lambda r: iou(r[:4], o["box"]))[4] if rows else None
            col = "#0aac23" if truth == o["brand"] else "#dc3c3d"
            d.rectangle([x1, y1, x2, y2], outline=col, width=5)
            t = f"{o['brand']} {o['score']:.2f}" + ("" if truth == o["brand"] else f"（真：{truth}）")
            tw = d.textlength(t, font=font)
            ty = y1 + 3  # 标签放在框内左上角，免得挤到图片上沿
            d.rectangle([x1 + 3, ty, x1 + tw + 15, ty + 34], fill=col)
            d.text((x1 + 9, ty + 2), t, fill="white", font=font)
        tiles.append(im)
    W = 2 * 900 + 20
    rows_h = [max(t.height for t in tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    sheet = Image.new("RGB", (W, sum(rows_h) + 20 * (len(rows_h) - 1)), "white")
    y = 0
    for k, h in enumerate(rows_h):
        for j, t in enumerate(tiles[2 * k:2 * k + 2]):
            sheet.paste(t, (j * 920, y))
        y += h + 20
    sheet.save(OUT / "图_预测示例.jpg", quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="src/eval_pipeline.py 的输出目录")
    ap.add_argument("--examples", nargs="*", default=["ebike_0010.jpg", "ebike_0027.jpg", "ebike_0449.jpg", "ebike_0155.jpg"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    setup_font()
    ev = ROOT / args.eval
    m = json.loads((ev / "指标.json").read_text())
    preds = json.loads((ev / "预测.json").read_text())
    gt = ground_truth()
    brand_distribution()
    per_brand_ap(m)
    confusion(gt, preds)
    examples(gt, preds, args.examples)
    print("→", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
