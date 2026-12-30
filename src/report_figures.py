"""生成报告用的全部图，输出到 report/图/。数字全部来自结果文件，不手填。

  ~/.local/bin/uv run python src/report_figures.py --eval 结果/方法一/流水线评估_20261208 --extra 结果/方法一/报告图数据_20261208 \
      [--seeds 结果/训练/多种子评估_20261208]

统计图存两份：.svg（报告引用）和 .pdf（纯矢量，热图用 pcolormesh、色条不栅格化）；照片拼图存 .jpg。
配色：一套调色板贯穿全文。train = 蓝、val = 橙；判对 = 绿、判错 = 红；数值大小用单一蓝色渐变。
"""

import argparse
import csv
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colorbar  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_vote import vote  # noqa: E402
from eval_pipeline import BRANDS, ground_truth  # noqa: E402
from pipeline import crop_vehicle, load_image  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "图"
RES = ROOT / "结果"

# 调色板（dataviz 参考色板浅色版，按固定顺序取用）
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
OK, BAD = "#008a17", "#ec4647"
INK, INK2, GRID, MUTE = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
TRAIN, VAL = BLUE, ORANGE
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#d6e8fc", "#86b9f1", "#257de0", "#0e3d7e"])
FONT_TTF = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"   # TrueType，嵌进 PDF 不乱码
PIL_FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
RUNS_B = [("brandB_yolo26n_e150_20261208", "26n 旧参数"), ("brandB_yolo26n_aug_v1", "26n 最终参数（采用）"),
          ("brandB_yolo26m_aug_v1", "26m 最终参数"), ("brandB_yolo26n_aug_v1_noflip", "26n 不翻转")]
COL_B = [MUTE, BLUE, ORANGE, AQUA]


# ---------------------------------------------------------------- 通用
def setup() -> None:
    font_manager.fontManager.addfont(FONT_TTF)
    name = font_manager.FontProperties(fname=FONT_TTF).get_name()
    matplotlib.colorbar.Colorbar.n_rasterize = 10**9
    plt.rcParams.update({
        "font.family": name, "font.size": 9.5, "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "path",
        "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.titlesize": 10.5,
        "axes.titlelocation": "left", "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.dpi": 100, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})


def grid(ax, axis="both") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def save_photo(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.jpg", dpi=170, pil_kwargs={"quality": 88})
    plt.close(fig)


def vheat(ax, M, **kw):
    M = np.asarray(M, float)
    q = ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, np.ma.masked_invalid(M),
                      shading="flat", edgecolors="face", linewidth=0.2, **kw)
    ax.set_xlim(-0.5, M.shape[1] - 0.5)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    return q


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def read_csv(run: str) -> dict:
    with open(RES / f"训练/训练_{run}" / "results.csv") as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def summary(run: str) -> dict:
    return json.loads((RES / f"训练/训练_{run}" / "summary.json").read_text())


def jload(p: Path):
    return json.loads(p.read_text())


# ---------------------------------------------------------------- 数据
class Data:
    def __init__(self):
        self.ann = jload(ROOT / "data/own_brand" / "标注.json")["crops"]
        self.ftab = {f["id"]: f for f in jload(ROOT / "data/own_brand" / "特征表.json")["features"]}
        self.split = {p.stem: p.parent.name for p in (ROOT / "data/own_brand" / "crops").glob("*/*.jpg")}
        self.sizes = {}
        with open(ROOT / "data" / "own" / "清单.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                w, h = map(int, r["尺寸"].split("x"))
                self.sizes[r["文件名"]] = (w, h, r["来源"])
        self.boxes = {"train": [], "val": []}   # (图名, x, y, w, h) 归一化
        for sp in ("train", "val"):
            for t in sorted((ROOT / "data" / "own" / "labels" / sp).glob("*.txt")):
                rows = [list(map(float, ln.split()[1:])) for ln in t.read_text().splitlines() if ln.strip()]
                self.boxes[sp].append((t.stem, rows))


def fig_method() -> None:
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    steps = [(1, "输入照片", "任意尺寸\nEXIF 转正", "#f3f3f3", INK),
             (21, "模型 A", "YOLO26n 单类 E-bike\n框出每辆车", "#d6e8fc", INK),
             (41, "裁剪", "车框外扩 10%\n长边 ≤ 1280", "#f3f3f3", INK),
             (61, "模型 B", "YOLO26n 25 类\n检测品牌特征", "#fde3d3", INK),
             (81, "投票", "同特征只计一次\n按品牌求和取最大", "#f3f3f3", INK)]
    for x, t, s, fc, c in steps:
        ax.add_patch(FancyBboxPatch((x, 16), 17, 14, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=INK2, lw=0.8))
        ax.text(x + 8.5, 26.3, t, ha="center", va="center", fontsize=11, color=c)
        ax.text(x + 8.5, 20.5, s, ha="center", va="center", fontsize=8.5, color=INK2, linespacing=1.4)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.add_patch(FancyArrowPatch((x, 23), (x + 2.2, 23), arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.2))
    ax.add_patch(FancyArrowPatch((89.5, 15.4), (89.5, 9.5), arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.2))
    ax.text(89.5, 6.8, "车框 + 品牌（12 类之一）+ 置信度\n→ 每张图一个 VOC xml", ha="center", va="center", fontsize=8.5,
            color=INK, linespacing=1.5)
    for x, t, c in ((29.5, "训练：541 张整图 / 978 个车框", BLUE), (69.5, "训练：976 张裁剪图 / 893 个特征框", ORANGE)):
        ax.plot([x - 7, x + 7], [13.2, 13.2], color=c, lw=3, solid_capstyle="round")
        ax.text(x, 10.3, t, ha="center", va="center", fontsize=8.5, color=INK)
    ax.text(49.5, 3.2, "一个品牌特征都没检到时输出 Unknown，不硬猜", ha="center", fontsize=8.5, color=INK2)
    save(fig, "方法流程")


def fig_pipeline_instance(name: str = "ebike_0015.jpg") -> None:
    """一张 val 图走完整条流水线：A 的框、每辆车的裁剪图与 B 检出的特征、投票结果。"""
    from ultralytics import YOLO
    A = YOLO(str(ROOT / "weights" / "final" / "detect.pt"))
    B = YOLO(str(ROOT / "weights" / "final" / "brand.pt"))
    img = load_image(ROOT / "data" / "own" / "images" / "val" / name)
    det = A.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    boxes, confs = det.boxes.xyxy.cpu().numpy().tolist(), det.boxes.conf.cpu().numpy().tolist()
    order = np.argsort([b[0] for b in boxes])
    boxes, confs = [boxes[i] for i in order], [confs[i] for i in order]
    crops = [crop_vehicle(img, b) for b in boxes]
    res = B.predict(crops, imgsz=640, conf=0.25, device="cpu", verbose=False)
    n = len(boxes)
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, n, height_ratios=[1.25, 1], hspace=0.32, wspace=0.08)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.imshow(img[:, :, ::-1])
    cols = [BLUE, ORANGE, AQUA, VIOLET, MAGENTA]
    for i, (b, c) in enumerate(zip(boxes, confs)):
        ax0.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=cols[i], lw=2.2))
        ax0.text(b[0] + 6, b[3] - 6, f"车{i + 1} {c:.2f}", color="white", fontsize=8.5, va="bottom",
                 bbox=dict(fc=cols[i], ec="none", pad=2))
    ax0.set_title("① 模型 A 在整张图上框出每辆车（数字是框的置信度）", fontsize=10)
    ax0.axis("off")
    for i, (c, r) in enumerate(zip(crops, res)):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(c[:, :, ::-1])
        names = [r.names[int(k)] for k in r.boxes.cls.cpu().numpy()]
        sc = r.boxes.conf.cpu().numpy().tolist()
        for (x1, y1, x2, y2), nm, s in zip(r.boxes.xyxy.cpu().numpy().tolist(), names, sc):
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=YELLOW, lw=1.8))
            ax.text(x1, y2 + 6, f"{nm} {s:.2f}", color=INK, fontsize=6.5, va="top", clip_on=True,
                    bbox=dict(fc=YELLOW, ec="none", pad=1))
        v = vote(names, sc, det_conf=confs[i])
        sc_txt = "、".join(f"{k} {s:.2f}" for k, s in sorted(v["scores"].items(), key=lambda t: -t[1])) or "无特征"
        ax.set_title(f"车 {i + 1} → {v['brand']}", fontsize=10, color=cols[i])
        ax.set_xlabel(f"品牌得分：{sc_txt}", fontsize=7.5, color=INK2)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(cols[i])
            s.set_linewidth(2)
    y = ax.get_position().y1 + 0.055
    fig.text(0.5, y, "② 按车框裁剪 → ③ 模型 B 检测品牌特征（黄框）→ ④ 投票得到品牌", fontsize=10, color=INK, ha="center")
    save_photo(fig, "流水线实例")


def fig_data_overview(D: Data) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    # (a) 每张图的车数
    ax = axes[0]
    mx = 8
    for k, (sp, c) in enumerate((("train", TRAIN), ("val", VAL))):
        cnt = Counter(min(len(r), mx) for _, r in D.boxes[sp])
        tot = len(D.boxes[sp])
        xs = np.arange(1, mx + 1)
        ax.bar(xs + (k - 0.5) * 0.38, [cnt[x] / tot * 100 for x in xs], width=0.36, color=c, label=f"{sp}（{tot} 张）")
    ax.set_xticks(range(1, mx + 1), [str(i) for i in range(1, mx)] + [f"≥{mx}"])
    ax.set_xlabel("每张图的车数")
    ax.set_ylabel("占图片数 %")
    ax.legend()
    grid(ax, "y")
    ax.set_title("(a) 每张图的车数")
    # (b) 车框相对面积
    ax = axes[1]
    bins = np.logspace(-3.5, 0, 26)
    for sp, c in (("train", TRAIN), ("val", VAL)):
        a = [w * h for _, rows in D.boxes[sp] for _, _, w, h in rows]
        ax.hist(a, bins=bins, color=c, alpha=0.55 if sp == "val" else 0.85, weights=np.full(len(a), 100 / len(a)),
                label=f"{sp}（{len(a)} 框）", edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("车框面积 / 整图面积")
    ax.set_ylabel("占车框数 %")
    ax.legend(loc="upper left")
    grid(ax, "y")
    ax.set_title("(b) 车框大小")
    # (c) 车框中心
    ax = axes[2]
    for sp, c, s in (("train", TRAIN, 6), ("val", VAL, 9)):
        xy = np.array([(x, y) for _, rows in D.boxes[sp] for x, y, _, _ in rows])
        ax.scatter(xy[:, 0], xy[:, 1], s=s, color=c, alpha=0.5, linewidths=0, label=sp)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("中心 x（归一化）")
    ax.set_ylabel("中心 y")
    ax.legend(loc="lower right", markerscale=2)
    ax.set_title("(c) 车框中心位置")
    # (d) 图片尺寸：同一尺寸的图合成一个气泡
    ax = axes[3]
    sp_of = {n: sp for sp in ("train", "val") for n, _ in D.boxes[sp]}
    for sp, c in (("train", TRAIN), ("val", VAL)):
        cnt = Counter(D.sizes[n + ".jpg"][:2] for n, s_ in sp_of.items() if s_ == sp)
        wh = np.array(list(cnt))
        ax.scatter(wh[:, 0], wh[:, 1], s=[8 + 1.6 * cnt[tuple(k)] for k in wh], color=c, alpha=0.5,
                   edgecolors="white", linewidths=0.8, label=sp)
    top = Counter(D.sizes[n + ".jpg"][:2] for n in sp_of).most_common(3)
    for (w, h), k in top:
        ax.annotate(f"{w}×{h}：{k} 张", (w, h), xytext=(6, -12), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xlabel("图宽（像素）")
    ax.set_ylabel("图高（像素）")
    ax.legend(loc="upper left", markerscale=0.6)
    grid(ax)
    ax.set_title("(d) 图片尺寸（气泡大小 = 张数）")
    save(fig, "车框数据概览")


def fig_brand_dist(D: Data) -> None:
    tr = Counter(a["brand"] for c, a in D.ann.items() if D.split[c] == "train")
    va = Counter(a["brand"] for c, a in D.ann.items() if D.split[c] == "val")
    order = sorted(BRANDS, key=lambda b: tr[b] + va[b])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    a, v = [tr[b] for b in order], [va[b] for b in order]
    ax.barh(y, a, height=0.64, color=TRAIN, label="train", edgecolor="white", linewidth=1)
    ax.barh(y, v, left=a, height=0.64, color=VAL, label="val", edgecolor="white", linewidth=1)
    for i in range(len(order)):
        ax.text(a[i] + v[i] + 5, i, f"{a[i] + v[i]}（val {v[i]}）", va="center", color=INK, fontsize=8.5)
    ax.set_yticks(y, order)
    ax.set_xlabel("车数（每个车框算一辆）")
    ax.set_xlim(0, max(x + w for x, w in zip(a, v)) * 1.2)
    grid(ax, "x")
    ax.legend(loc="lower right")
    ax.set_title(f"各品牌车数（共 {sum(tr.values()) + sum(va.values())} 辆：train {sum(tr.values())} / val {sum(va.values())}）")
    save(fig, "品牌分布")


def fig_feature_counts(D: Data) -> None:
    yolo_names = [ln for ln in (ROOT / "data/own_brand" / "yolo" / "data.yaml").read_text().splitlines() if ln.startswith("names")]
    used = set(json.loads(yolo_names[0].split(":", 1)[1]))
    tr, va = Counter(), Counter()
    for c, a in D.ann.items():
        for f in a["features"]:
            (tr if D.split[c] == "train" else va)[f["f"]] += 1
    feats = [f for f in D.ftab if D.ftab[f]["active"] and (tr[f] + va[f]) > 0]
    feats.sort(key=lambda f: (BRANDS.index(D.ftab[f]["brand"]), f))
    fig, ax = plt.subplots(figsize=(11, 3.9), constrained_layout=True)
    x = np.arange(len(feats))
    a, v = np.array([tr[f] for f in feats]), np.array([va[f] for f in feats])
    ca = [TRAIN if f in used else MUTE for f in feats]
    cv = [VAL if f in used else "#dedede" for f in feats]
    ax.bar(x, a, width=0.7, color=ca, edgecolor="white", linewidth=0.8)
    ax.bar(x, v, bottom=a, width=0.7, color=cv, edgecolor="white", linewidth=0.8)
    for i in range(len(feats)):
        ax.text(i, a[i] + v[i] + 2, str(a[i] + v[i]), ha="center", fontsize=7, color=INK)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_yticks([0, 3, 10, 30, 100, 300], ["0", "3", "10", "30", "100", "300"])
    ax.axhline(3, color=INK2, lw=0.8, ls=":")
    ax.text(-0.4, 2.2, "虚线 = 3 框：train 少于 3 框的特征不作为类别（灰色）", ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xticks(x, feats, rotation=60, ha="right", fontsize=7.5)
    ax.set_xlim(-0.6, len(feats) - 0.4)
    ax.set_ylabel("特征框数（对数刻度）")
    grid(ax, "y")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=TRAIN, label="train"), Patch(color=VAL, label="val"), Patch(color=MUTE, label="未参与训练")],
              loc="upper right", ncol=3)
    ax.set_title(f"每个品牌特征的标注框数（{len(feats)} 个特征，其中 {len(used)} 个作为模型 B 的类别）")
    save(fig, "特征框数")


def fig_feature_geometry(D: Data) -> None:
    rel, cx, cy, kinds = [], [], [], []
    for c, a in D.ann.items():
        for f in a["features"]:
            x, y, w, h = f["b"]
            rel.append(w * h)
            cx.append(x)
            cy.append(y)
            kinds.append(D.ftab[f["f"]]["kind"])
    vb = [w * h for sp in ("train", "val") for _, rows in D.boxes[sp] for _, _, w, h in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1, 0.9]})
    ax = axes[0]
    bins = np.logspace(-4.5, 0, 28)
    ax.hist(vb, bins=bins, color=BLUE, weights=np.full(len(vb), 100 / len(vb)), label=f"车框 / 整图（{len(vb)}）",
            edgecolor="white", linewidth=0.5)
    ax.hist(rel, bins=bins, color=ORANGE, weights=np.full(len(rel), 100 / len(rel)), alpha=0.85,
            label=f"特征框 / 裁剪图（{len(rel)}）", edgecolor="white", linewidth=0.5)
    ax.axvline(np.median(rel), color=ORANGE, lw=1, ls="--")
    ax.axvline(np.median(vb), color=BLUE, lw=1, ls="--")
    ax.text(np.median(rel), ax.get_ylim()[1] * 0.95, f"中位数 {np.median(rel) * 100:.2f}% ", ha="right", fontsize=8, color=INK, va="top")
    ax.text(np.median(vb), ax.get_ylim()[1] * 0.8, f" 中位数 {np.median(vb) * 100:.1f}%", fontsize=8, color=INK, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("面积占比")
    ax.set_ylabel("占框数 %")
    ax.legend(loc="upper left")
    grid(ax, "y")
    ax.set_title("(a) 特征框远小于车框（面积占比）")
    ax = axes[1]
    H, xe, ye = np.histogram2d(cy, cx, bins=12, range=[[0, 1], [0, 1]])
    q = vheat(ax, H, cmap=SEQ)
    ax.set_xticks([-0.5, 5.5, 11.5], ["左", "中", "右"])
    ax.set_yticks([-0.5, 5.5, 11.5], ["上", "中", "下"])
    cb = fig.colorbar(q, ax=ax, shrink=0.85)
    cb.set_label("特征框数")
    cb.outline.set_visible(False)
    ax.set_title("(b) 特征在车上的位置")
    ax = axes[2]
    kc = Counter(kinds)
    ks = [k for k, _ in kc.most_common()]
    ax.barh(range(len(ks)), [kc[k] for k in ks], color=BLUE, height=0.6)
    for i, k in enumerate(ks):
        ax.text(kc[k] + 8, i, str(kc[k]), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(ks)), ks)
    ax.invert_yaxis()
    ax.set_xlim(0, max(kc.values()) * 1.2)
    grid(ax, "x")
    ax.set_xlabel("特征框数")
    ax.set_title("(c) 特征类型")
    save(fig, "特征框几何")


# ---------------------------------------------------------------- 训练过程
def mark(ax, best, close_at=None):
    ax.axvline(best, color=INK2, lw=0.9, ls="--", alpha=0.7)
    if close_at:
        ax.axvspan(close_at, ax.get_xlim()[1], color="#f3f3f3", zorder=0)


def fig_train_A() -> None:
    n, s = read_csv("yolo26n_e150_20261208"), read_csv("yolo26s_e150_20261208")
    bn, bs = summary("yolo26n_e150_20261208")["best.pt 所在 epoch"], summary("yolo26s_e150_20261208")["best.pt 所在 epoch"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), constrained_layout=True)
    for ax, key, t in ((axes[0, 0], "box_loss", "(a) 框回归损失 box_loss"), (axes[0, 1], "cls_loss", "(b) 分类损失 cls_loss")):
        ax.plot(n["epoch"], n[f"train/{key}"], color=BLUE, lw=1.8, label="26n train")
        ax.plot(n["epoch"], n[f"val/{key}"], color=BLUE, lw=1.8, ls=(0, (4, 2)), label="26n val")
        ax.plot(s["epoch"], s[f"train/{key}"], color=ORANGE, lw=1.4, alpha=0.8, label="26s train")
        ax.plot(s["epoch"], s[f"val/{key}"], color=ORANGE, lw=1.4, ls=(0, (4, 2)), alpha=0.8, label="26s val")
        ax.set_xlim(0, 151)
        mark(ax, bn, 141)
        grid(ax)
        ax.set_xlabel("epoch")
        ax.set_title(t)
        ax.legend(ncol=2)
    axes[0, 0].set_ylim(top=1.6)
    ax = axes[0, 2]
    gap_n = n["val/box_loss"] - n["train/box_loss"]
    gap_s = s["val/box_loss"] - s["train/box_loss"]
    ax.plot(n["epoch"], gap_n, color=BLUE, lw=1.8, label="26n")
    ax.plot(s["epoch"], gap_s, color=ORANGE, lw=1.4, label="26s")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(0, 151)
    mark(ax, bn, 141)
    grid(ax)
    ax.set_xlabel("epoch")
    ax.set_title("(c) 泛化差距：val − train 的 box_loss")
    ax.legend()
    ax = axes[1, 0]
    for d, c, lab, b in ((n, BLUE, "26n", bn), (s, ORANGE, "26s", bs)):
        ax.plot(d["epoch"], d["metrics/mAP50(B)"], color=c, lw=1.4, ls=(0, (4, 2)), label=f"{lab} mAP50")
        ax.plot(d["epoch"], d["metrics/mAP50-95(B)"], color=c, lw=1.8, label=f"{lab} mAP50-95")
        i = int(np.argmax(d["metrics/mAP50-95(B)"]))
        ax.plot(d["epoch"][i], d["metrics/mAP50-95(B)"][i], "o", ms=7, color=c, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{lab} 第 {b} 轮 {d['metrics/mAP50-95(B)'][i]:.3f}", (d["epoch"][i], d["metrics/mAP50-95(B)"][i]),
                    xytext=(0, -26 if lab == "26n" else -40), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xlim(0, 151)
    ax.set_ylim(0.45, 1.0)
    mark(ax, bn, 141)
    grid(ax)
    ax.set_xlabel("epoch")
    ax.set_title("(d) val mAP（圆点 = best.pt）")
    ax.legend(ncol=2, loc="lower right")
    ax = axes[1, 1]
    ax.plot(n["epoch"], n["metrics/precision(B)"], color=BLUE, lw=1.8, label="26n P")
    ax.plot(n["epoch"], n["metrics/recall(B)"], color=BLUE, lw=1.8, ls=(0, (4, 2)), label="26n R")
    ax.plot(s["epoch"], s["metrics/precision(B)"], color=ORANGE, lw=1.4, label="26s P")
    ax.plot(s["epoch"], s["metrics/recall(B)"], color=ORANGE, lw=1.4, ls=(0, (4, 2)), label="26s R")
    ax.set_xlim(0, 151)
    ax.set_ylim(0.6, 1.0)
    mark(ax, bn, 141)
    grid(ax)
    ax.set_xlabel("epoch")
    ax.set_title("(e) val Precision / Recall")
    ax.legend(ncol=2, loc="lower right")
    ax = axes[1, 2]
    ax.plot(n["epoch"], n["lr/pg0"] * 1000, color=BLUE, lw=1.8, label="学习率（×10⁻³）")
    ax.set_xlim(0, 151)
    mark(ax, bn, 141)
    grid(ax)
    ax.set_xlabel("epoch")
    ax.set_ylabel("lr ×10⁻³")
    per = np.diff(np.concatenate([[0], n["time"]]))   # 每轮耗时写进标题，不画第二条纵轴
    ax.set_title(f"(f) 学习率（前 3 轮预热后线性衰减）；每轮约 {np.median(per):.1f} s")
    fig.suptitle("模型 A 训练过程（虚线竖线 = 26n 的 best.pt 第 %d 轮；灰底 = 关闭 mosaic 阶段，从第 141 轮开始）" % bn,
                 x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, "模型A训练过程")


def fig_pr_A(extra: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), constrained_layout=True)
    for run, c, lab in (("yolo26n_e150_20261208", BLUE, "26n"), ("yolo26s_e150_20261208", ORANGE, "26s")):
        v = jload(extra / f"val_{run}.json")
        cu = v["曲线"]
        axes[0].plot(cu["Precision-Recall"]["x"], cu["Precision-Recall"]["平均"], color=c, lw=1.8,
                     label=f"{lab}  AP50 {v['mAP50']:.3f}")
        f1 = np.array(cu["F1-Confidence"]["平均"])
        x = np.array(cu["F1-Confidence"]["x"])
        axes[1].plot(x, f1, color=c, lw=1.8, label=lab)
        i = int(np.argmax(f1))
        axes[1].plot(x[i], f1[i], "o", color=c, mec="white", mew=1.5, ms=7)
        axes[1].annotate(f"{lab} 最佳 F1 {f1[i]:.3f}\n@ 置信度 {x[i]:.2f}", (x[i], f1[i]),
                         xytext=(10, -34 if lab == "26n" else -62), textcoords="offset points", fontsize=8, color=INK)
        axes[2].plot(cu["Precision-Confidence"]["x"], cu["Precision-Confidence"]["平均"], color=c, lw=1.8, label=f"{lab} P")
        axes[2].plot(cu["Recall-Confidence"]["x"], cu["Recall-Confidence"]["平均"], color=c, lw=1.8, ls=(0, (4, 2)),
                     label=f"{lab} R")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.01)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("(a) PR 曲线（IoU 0.5）")
    axes[1].set_xlabel("置信度阈值")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("(b) F1–置信度")
    axes[1].axvline(0.25, color=INK2, lw=0.8, ls=":")
    axes[1].text(0.26, 0.05, "接口默认 0.25", fontsize=8, color=INK2)
    axes[2].set_xlabel("置信度阈值")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title("(c) P、R 随阈值变化")
    for ax in axes:
        grid(ax)
        ax.legend(loc="lower left")
    save(fig, "模型A_PR与F1")


def fig_det_errors(gt: dict, preds: dict) -> None:
    rows = []   # (相对面积, 最佳 IoU, 是否检出)
    fp_conf, tp_conf = [], []
    for img, g in gt.items():
        im = Image.open(img)
        W, H = im.size
        objs = [o for o in preds[img.name] if o["det_conf"] >= 0.25]
        used = set()
        for r in g:
            a = (r[2] - r[0]) * (r[3] - r[1]) / (W * H)
            ious = [iou(r[:4], o["box"]) for o in objs]
            best = max(ious) if ious else 0
            rows.append((a, best))
            if best >= 0.5:
                used.add(int(np.argmax(ious)))
        for j, o in enumerate(objs):
            (tp_conf if j in used else fp_conf).append(o["det_conf"])
    rows = np.array(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), constrained_layout=True)
    ax = axes[0]
    edges = [0, 0.02, 0.05, 0.1, 0.2, 1.01]
    labs = ["<2%", "2–5%", "5–10%", "10–20%", "≥20%"]
    rec, cnt = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        cnt.append(int(m.sum()))
        rec.append((rows[m, 1] >= 0.5).mean() * 100 if m.sum() else np.nan)
    ax.bar(range(5), rec, color=BLUE, width=0.6)
    for i in range(5):
        ax.text(i, rec[i] + 1.5, f"{rec[i]:.0f}%\n{cnt[i]} 辆", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(5), labs)
    ax.set_ylim(0, 118)
    ax.set_xlabel("车框面积占整图")
    ax.set_ylabel("召回率 %（IoU ≥ 0.5）")
    grid(ax, "y")
    ax.set_title("(a) 按车框大小的召回率")
    ax = axes[1]
    ok = rows[rows[:, 1] >= 0.5, 1]
    ax.hist(ok, bins=np.linspace(0.5, 1, 21), color=BLUE, edgecolor="white", linewidth=0.6)
    for t in (0.75, 0.9):
        ax.axvline(t, color=INK2, lw=0.8, ls=":")
        ax.text(t, ax.get_ylim()[1] * 0.97, f" {(ok >= t).mean() * 100:.0f}% ≥ {t}", fontsize=8, color=INK, va="top")
    ax.set_xlabel("检出框与真值框的 IoU")
    ax.set_ylabel("车数")
    grid(ax, "y")
    ax.set_title(f"(b) 定位精度（{len(ok)} 个检出的车）")
    ax = axes[2]
    bins = np.linspace(0.25, 1, 16)
    ax.hist(tp_conf, bins=bins, color=OK, alpha=0.85, label=f"正确检出（{len(tp_conf)}）", edgecolor="white", linewidth=0.5)
    ax.hist(fp_conf, bins=bins, color=BAD, alpha=0.85, label=f"误检（{len(fp_conf)}）", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("模型 A 置信度")
    ax.set_ylabel("框数")
    ax.legend(loc="upper left")
    grid(ax, "y")
    ax.set_title("(c) 正确检出与误检的置信度")
    save(fig, "模型A误差分析")


def fig_train_B() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
    ax = axes[0]
    for (run, lab), c in zip(RUNS_B, COL_B):
        d = read_csv(run)
        b = summary(run)["best.pt 所在 epoch"]
        ax.plot(d["epoch"], d["metrics/mAP50(B)"], color=c, lw=2.2 if "采用" in lab else 1.4, label=lab,
                zorder=4 if "采用" in lab else 3)
        i = int(np.argmax(d["metrics/mAP50-95(B)"]))
        ax.plot(b, d["metrics/mAP50(B)"][i], "o", ms=6, color=c, mec="white", mew=1.3, zorder=5)
        ax.plot(d["epoch"][-1], d["metrics/mAP50(B)"][-1], "|", ms=9, color=c, mew=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val 特征 mAP50")
    grid(ax)
    ax.legend(loc="lower right")
    ax.set_title("(a) 四组的 val 特征 mAP50（点 = best.pt，竖线 = 早停）")
    run = "brandB_yolo26n_aug_v1"
    d = read_csv(run)
    b = summary(run)["best.pt 所在 epoch"]
    for ax, key, t in ((axes[1], "box_loss", "(b) 采用组 box_loss"), (axes[2], "cls_loss", "(c) 采用组 cls_loss")):
        ax.plot(d["epoch"], d[f"train/{key}"], color=TRAIN, lw=1.8, label="train")
        ax.plot(d["epoch"], d[f"val/{key}"], color=VAL, lw=1.8, ls=(0, (4, 2)), label="val")
        vi = int(np.argmin(d[f"val/{key}"]))
        ax.plot(d["epoch"][vi], d[f"val/{key}"][vi], "o", color=VAL, mec="white", mew=1.3, ms=6)
        ax.annotate(f"val 最低：第 {int(d['epoch'][vi])} 轮", (d["epoch"][vi], d[f"val/{key}"][vi]), xytext=(4, 14),
                    textcoords="offset points", fontsize=8, color=INK)
        mark(ax, b)
        grid(ax)
        ax.set_xlabel("epoch")
        ax.legend(loc="upper right")
        ax.set_title(t + f"（虚线 = best.pt 第 {b} 轮）")
        if key == "cls_loss":
            ax.set_ylim(0, 5)
    save(fig, "模型B训练过程")


def fig_B_perclass(D: Data, extra: Path) -> None:
    v = jload(extra / "val_brandB_yolo26n_aug_v1.json")["每类"]
    tr = Counter()
    for c, a in D.ann.items():
        if D.split[c] == "train":
            for f in a["features"]:
                tr[f["f"]] += 1
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)
    ax = axes[0]
    xs = np.array([tr[f] for f in v])
    ys = np.array([v[f]["AP50"] for f in v])
    sz = np.array([v[f]["val框数"] for f in v])
    ax.scatter(xs, ys, s=18 + sz * 6, color=BLUE, alpha=0.75, edgecolors="white", linewidths=1)
    low = sorted((x, f) for f, x, y in zip(v, xs, ys) if y < 0.05)
    flip = {f: k % 2 for k, (_, f) in enumerate(low)}
    for f, x, y in zip(v, xs, ys):
        off = ((4, 7) if flip[f] else (4, -11)) if f in flip else (5, 3)
        ax.annotate(f, (x, y), xytext=off, textcoords="offset points", fontsize=7, color=INK2)
    lx = np.log10(xs)
    k, b0 = np.polyfit(lx, ys, 1)
    xx = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 50)
    ax.plot(xx, k * np.log10(xx) + b0, color=ORANGE, lw=1.4, ls="--", label=f"对数拟合：训练框数 ×10 → AP50 +{k:.2f}")
    r = np.corrcoef(lx, ys)[0, 1]
    ax.set_xscale("log")
    ax.set_xlabel("train 中该特征的框数（对数刻度）")
    ax.set_ylabel("val AP50")
    ax.set_ylim(-0.05, 1.08)
    grid(ax)
    ax.legend(loc="upper left")
    ax.set_title(f"(a) 每个特征的 AP50 与训练样本量（{len(v)} 类，点大小 = val 框数，r = {r:.2f}）")
    # (b) 品牌：训练车数 vs 品牌准确率（真值车框裁剪 → B → 投票）
    veh = jload(extra / "车辆_模型B.json")
    trb = Counter(a["brand"] for c, a in D.ann.items() if D.split[c] == "train")
    per = defaultdict(lambda: [0, 0])
    for r_ in veh:
        per[r_["真"]][0] += r_["真"] == r_["判"]
        per[r_["真"]][1] += 1
    ax = axes[1]
    for bnd, (okn, n) in per.items():
        c = MUTE if bnd == "Unknown" else BLUE
        ax.scatter(trb[bnd], okn / n * 100, s=25 + n * 7, color=c, alpha=0.8, edgecolors="white", linewidths=1)
        off = {"AIMA": (8, -12), "SUNRA": (6, -13), "LIMA": (-6, 6)}.get(bnd, (8, -3))
        ax.annotate(f"{bnd} {okn}/{n}", (trb[bnd], okn / n * 100), xytext=off, textcoords="offset points",
                    ha="right" if bnd == "LIMA" else "left",
                    fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("train 中该品牌的车数（对数刻度）")
    ax.set_ylabel("val 品牌准确率 %")
    ax.set_ylim(-8, 108)
    grid(ax)
    ax.set_title("(b) 每个品牌的准确率与训练车数（点大小 = val 车数）")
    save(fig, "样本量与效果")


def fig_B_compare(extra: Path) -> None:
    acc = jload(RES / "方法一/模型B对比_20261208" / "品牌准确率.json")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1.1, 0.8]})
    ax = axes[0]
    labs = [lab for _, lab in RUNS_B]
    metrics = [("总准确率", "全部 129 辆"), ("有品牌的车准确率", "有品牌 88 辆"), ("Unknown 准确率", "Unknown 41 辆")]
    for j, (k, t) in enumerate(metrics):
        for i, ((run, lab), c) in enumerate(zip(RUNS_B, COL_B)):
            val = acc[run][k] * 100
            ax.plot(val, j + (i - 1.5) * 0.17, "o", color=c, ms=8, mec="white", mew=1.2, label=lab if j == 0 else None)
            ax.text(val + 0.6, j + (i - 1.5) * 0.17, f"{val:.1f}", fontsize=7.5, va="center", color=INK)
    ax.set_yticks(range(3), [t for _, t in metrics])
    ax.invert_yaxis()
    ax.set_xlim(66, 100)
    ax.set_xlabel("品牌准确率 %（1 辆 ≈ 0.8 / 1.1 / 2.4 个百分点）")
    grid(ax, "x")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("(a) 品牌准确率")
    ax = axes[1]
    w = 0.2
    for i, ((run, lab), c) in enumerate(zip(RUNS_B, COL_B)):
        s = summary(run)["val 指标（best.pt）"]
        ax.bar(np.arange(2) + (i - 1.5) * w, [s["mAP50"], s["mAP50-95"]], width=w * 0.92, color=c, label=lab)
    ax.set_xticks([0, 1], ["特征 mAP50", "特征 mAP50-95"])
    ax.set_ylim(0, 0.62)
    grid(ax, "y")
    ax.set_title("(b) 特征检测指标")
    ax = axes[2]
    for i, ((run, lab), c) in enumerate(zip(RUNS_B, COL_B)):
        ms = acc[run]["CPU 每张 ms(本机 M4)"]
        ax.barh(i, ms, color=c, height=0.6)
        ax.text(ms + 1.5, i, f"{ms:.0f} ms", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(4), labs, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("每辆车耗时（M4 CPU，PyTorch）")
    grid(ax, "x")
    ax.set_title("(c) 速度")
    save(fig, "模型B四组对比")


def fig_B_brand_heat() -> None:
    acc = jload(RES / "方法一/模型B对比_20261208" / "品牌准确率.json")
    brands = ["AIMA", "YADEA", "XDAO", "TAILG", "Other", "LIMA", "Luyuan", "NineBot", "SUNRA", "Unknown"]
    M = np.zeros((len(RUNS_B), len(brands)))
    T = [[""] * len(brands) for _ in RUNS_B]
    for i, (run, _) in enumerate(RUNS_B):
        for j, b in enumerate(brands):
            a, n = map(int, acc[run]["各品牌 对/总"][b].split("/"))
            M[i, j] = a / n
            T[i][j] = f"{a}/{n}"
    fig, ax = plt.subplots(figsize=(10, 2.9), constrained_layout=True)
    q = vheat(ax, M, cmap=SEQ, vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, T[i][j], ha="center", va="center", fontsize=8.5, color="white" if M[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(brands)), brands)
    ax.set_yticks(range(len(RUNS_B)), [lab for _, lab in RUNS_B])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(q, ax=ax, shrink=0.9, pad=0.01)
    cb.set_label("判对比例")
    cb.outline.set_visible(False)
    ax.set_title("四组模型 B 在各品牌上判对的车数（真值车框裁剪，val）")
    save(fig, "模型B各品牌对错")


def draw_dashed(d, box, fill="white", width=3, step=14):
    x1, y1, x2, y2 = box
    for k in range(int(x1), int(x2), step):
        d.line([(k, y1), (min(x2, k + step // 2), y1)], fill=fill, width=width)
        d.line([(k, y2), (min(x2, k + step // 2), y2)], fill=fill, width=width)
    for k in range(int(y1), int(y2), step):
        d.line([(x1, k), (x1, min(y2, k + step // 2))], fill=fill, width=width)
        d.line([(x2, k), (x2, min(y2, k + step // 2))], fill=fill, width=width)


def label(d, font, x, y, text, col):
    tw = d.textlength(text, font=font)
    x = max(0, min(x, d.im.size[0] - tw - 12))
    d.rectangle([x, y, x + tw + 12, y + font.size + 8], fill=col)
    d.text((x + 6, y + 3), text, fill="white", font=font)


def fig_B_examples(extra: Path) -> None:
    veh = {r["车"]: r for r in jload(extra / "车辆_模型B.json")}
    picks = [("ebike_0010_b1", "对"), ("ebike_0476_b3", "对"), ("ebike_0027_b1", "对"), ("ebike_0534_b1", "对"),
             ("ebike_0018_b1", "错"), ("ebike_0155_b1", "错"), ("ebike_0063_b2", "错"), ("ebike_0016_b2", "错")]
    font = ImageFont.truetype(PIL_FONT, 22)
    tiles = []
    for k, _ in picks:
        r = veh[k]
        im = Image.open(ROOT / "data/own_brand" / "crops" / "val" / f"{k}.jpg").convert("RGB")
        s = 420 / im.height
        im = im.resize((round(im.width * s), 420))
        d = ImageDraw.Draw(im)
        for det in r["检出"]:
            if det["conf"] < 0.25:
                continue
            b = [v * s for v in det["box"]]
            d.rectangle(b, outline=YELLOW, width=3)
            t = f"{det['f']} {det['conf']:.2f}"
            label(d, ImageFont.truetype(PIL_FONT, 15), b[0], max(0, b[1] - 24), t, "#b07900")
        tiles.append((im, r))
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.4), constrained_layout=True)
    for ax, (im, r) in zip(axes.ravel(), tiles):
        ax.imshow(im)
        ok = r["真"] == r["判"]
        ax.set_title(f"真：{r['真']}  →  判：{r['判']}", color=OK if ok else BAD, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(OK if ok else BAD)
            sp.set_linewidth(2.5)
    del font
    save_photo(fig, "模型B检测示例")


# ---------------------------------------------------------------- 整体评估
def fig_ap(m: dict) -> None:
    t = m["按品牌（mAP 只算 val 里出现的品牌）"]
    per = t["各品牌"]
    order = sorted(per, key=lambda b: per[b]["AP50"])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    h = 0.38
    ax.barh(y + h / 2, [per[b]["AP50"] for b in order], height=h, color=BLUE, label="AP50")
    ax.barh(y - h / 2, [per[b]["AP50-95"] for b in order], height=h, color=ORANGE, label="AP50-95")
    for i, b in enumerate(order):
        ax.text(max(per[b]["AP50"], per[b]["AP50-95"]) + 0.015, i, f"{per[b]['AP50']:.2f}（{per[b]['真值车数']} 辆）",
                va="center", color=INK, fontsize=8.5)
    ax.axvline(t["mAP50"], color=BLUE, lw=0.9, ls="--")
    ax.text(t["mAP50"], len(order) - 0.4, f" mAP50 {t['mAP50']:.3f}", fontsize=8, color=INK)
    ax.set_yticks(y, order)
    ax.set_xlim(0, 1.15)
    grid(ax, "x")
    ax.legend(loc="lower right")
    ax.set_title(f"整条流水线在 val 上各品牌的 AP（mAP50 {t['mAP50']:.3f} / mAP50-95 {t['mAP50-95']:.3f}）")
    save(fig, "流水线各品牌AP")


def fig_confusion(gt: dict, preds: dict) -> None:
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
    norm = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.4), constrained_layout=True)
    q = vheat(ax, norm, cmap=SEQ, vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9, color="white" if norm[i, j] > 0.55 else INK)
    for i, b in enumerate(labels):
        ax.add_patch(Rectangle((cols.index(b) - 0.5, i - 0.5), 1, 1, fill=False, ec=INK2, lw=0.6))
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), [f"{b}（{M[i].sum()}）" for i, b in enumerate(labels)])
    ax.set_xlabel("流水线判出的品牌")
    ax.set_ylabel("真实品牌（车数）")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(q, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label("占该行比例")
    cb.outline.set_visible(False)
    ok = sum(M[i, cols.index(b)] for i, b in enumerate(labels))
    ax.set_title(f"品牌混淆矩阵（val，判对 {ok} / {M.sum()}；格子数字 = 车数，框线 = 对角线）")
    save(fig, "品牌混淆矩阵")


def fig_brand_errors(extra: Path) -> None:
    veh = jload(extra / "车辆_模型B.json")
    known = [r for r in veh if r["真"] != "Unknown"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    # (a) 各品牌有品牌车的去向：判对 / 判成 Unknown / 判成别的品牌
    ax = axes[0]
    order = ["AIMA", "YADEA", "XDAO", "TAILG", "Other", "LIMA", "Luyuan", "NineBot", "SUNRA"]
    parts = {"判对": [], "判成 Unknown": [], "判成别的品牌": []}
    ns = []
    for bnd in order:
        g = [r for r in known if r["真"] == bnd]
        ns.append(len(g))
        parts["判对"].append(sum(r["判"] == bnd for r in g))
        parts["判成 Unknown"].append(sum(r["判"] == "Unknown" for r in g))
        parts["判成别的品牌"].append(sum(r["判"] not in (bnd, "Unknown") for r in g))
    left = np.zeros(len(order))
    for (k, vals), c in zip(parts.items(), (OK, MUTE, BAD)):
        ax.barh(range(len(order)), vals, left=left, color=c, height=0.62, label=f"{k}（{sum(vals)}）",
                edgecolor="white", linewidth=1.2)
        for i, v in enumerate(vals):
            if v >= 2:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if c != MUTE else INK)
        left += np.array(vals)
    ax.set_yticks(range(len(order)), [f"{b_}（{n}）" for b_, n in zip(order, ns)])
    ax.invert_yaxis()
    ax.set_xlabel("车数")
    grid(ax, "x")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"(a) 有品牌的 {len(known)} 辆车判成了什么")
    # (b) 按标注特征数
    ax = axes[1]
    groups = [("1 个", lambda n: n == 1), ("2 个", lambda n: n == 2), ("≥3 个", lambda n: n >= 3)]
    vals, ns = [], []
    for _, f in groups:
        g = [r for r in known if f(r["标注特征数"])]
        ns.append(len(g))
        vals.append(sum(r["判"] == r["真"] for r in g) / max(1, len(g)) * 100)
    ax.bar(range(3), vals, color=BLUE, width=0.55)
    for i in range(3):
        ax.text(i, vals[i] + 2, f"{vals[i]:.0f}%（{ns[i]} 辆）", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), [g for g, _ in groups])
    ax.set_xlabel("这辆车上标注的品牌特征数")
    ax.set_ylabel("品牌准确率 %")
    ax.set_ylim(0, 110)
    grid(ax, "y")
    ax.set_title("(b) 可见特征越多越容易判对")
    # (c) 判出品牌的车：得分占比 与 对错
    ax = axes[2]
    sh_ok, sh_bad = [], []
    for r in veh:
        if r["判"] == "Unknown":
            continue
        sc = r["品牌分数"]
        top = max(sc.values())
        (sh_ok if r["判"] == r["真"] else sh_bad).append(top)
    bins = np.linspace(0.25, 2.0, 15)
    ax.hist(sh_ok, bins=bins, color=OK, alpha=0.85, label=f"判对（{len(sh_ok)}）", edgecolor="white", linewidth=0.5)
    ax.hist(sh_bad, bins=bins, color=BAD, alpha=0.9, label=f"判错（{len(sh_bad)}）", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("最高品牌得分（该品牌各特征置信度之和）")
    ax.set_ylabel("车数")
    ax.legend()
    grid(ax, "y")
    ax.set_title("(c) 判错的车得分普遍偏低")
    save(fig, "品牌错误归因")


def fig_examples(gt: dict, preds: dict, names: list[str], out: str, title: str) -> None:
    font = ImageFont.truetype(PIL_FONT, 26)
    by_name = {img.name: (img, rows) for img, rows in gt.items()}
    tiles = []
    for n in names:
        img, rows = by_name[n]
        im = Image.fromarray(load_image(img)[:, :, ::-1])
        s = 900 / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)))
        d = ImageDraw.Draw(im)
        for r in rows:
            draw_dashed(d, [v * s for v in r[:4]])
        for o in preds[n]:
            if o["det_conf"] < 0.25:
                continue
            b = [v * s for v in o["box"]]
            truth = max(rows, key=lambda r: iou(r[:4], o["box"]))[4] if rows else None
            col = OK if truth == o["brand"] else BAD
            d.rectangle(b, outline=col, width=5)
            t = f"{o['brand']} {o['score']:.2f}" + ("" if truth == o["brand"] else f"（真：{truth}）")
            label(d, font, b[0] + 3, b[1] + 3, t, col)
        tiles.append(im)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, im, n in zip(axes.ravel(), tiles, names):
        ax.imshow(im)
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    save_photo(fig, out)


def fig_speed(m: dict, extra: Path) -> None:
    rows = jload(extra / "速度_逐张.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    parts = [("读图", MUTE), ("模型A", BLUE), ("裁剪与模型B", ORANGE)]
    left = 0
    for k, c in parts:
        v = np.mean([r[k] for r in rows])
        ax.barh(0, v, left=left, color=c, height=0.5, edgecolor="white", linewidth=2, label=k)
        ax.text(left + v / 2, 0, f"{k}\n{v:.0f} ms", ha="center", va="center", fontsize=8.5,
                color=INK if c == MUTE else "white")
        left += v
    ax.text(left + 4, 0, f"合计 {left:.0f} ms", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, left * 1.28)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("每张图平均耗时（ms）")
    grid(ax, "x")
    ax.set_title(f"(a) 耗时分解（Apple M4 CPU，PyTorch，val {len(rows)} 张，平均 {np.mean([r['车数'] for r in rows]):.1f} 辆车/张）")
    ax = axes[1]
    n = np.array([r["车数"] for r in rows])
    t = np.array([r["合计"] for r in rows])
    tb = np.array([r["裁剪与模型B"] for r in rows])
    jit = (np.random.default_rng(0).random(len(n)) - 0.5) * 0.25
    ax.scatter(n + jit, t, s=22, color=BLUE, alpha=0.7, linewidths=0, label="整张图合计")
    ax.scatter(n + jit, tb, s=22, color=ORANGE, alpha=0.7, linewidths=0, label="裁剪与模型 B")
    k, b = np.polyfit(n, tb, 1)
    xx = np.array([n.min(), n.max()])
    ax.plot(xx, k * xx + b, color=ORANGE, lw=1.3, ls="--")
    ax.text(xx[1], k * xx[1] + b, f"  模型 B 部分：每多一辆车 +{k:.0f} ms", fontsize=8.5, color=INK, va="center")
    ax.set_xlabel("模型 A 检出的车数")
    ax.set_ylabel("耗时（ms）")
    ax.set_xlim(0.4, n.max() + 2.6)
    grid(ax)
    ax.legend(loc="upper left")
    ax.set_title("(b) 模型 B 部分随车数线性增长；合计的离散主要来自读大图")
    save(fig, "速度")


def fig_seeds(seeds: Path) -> None:
    """多随机种子：每个种子一个点，集成一条竖线。"""
    r = jload(seeds / "汇总.json")
    pairs = r["配对流水线"]
    rows = [("模型 A  mAP50-95", [v["mAP50-95"] for v in r["模型A各种子"].values()], None),
            ("模型 B  特征 mAP50", [v["mAP50"] for v in r["模型B各种子"].values()], None),
            ("模型 B  品牌准确率", [v["品牌准确率"]["总准确率"] for v in r["模型B各种子"].values()],
             r["集成"]["品牌准确率"]["总准确率"]),
            ("流水线  品牌 mAP50", [v["品牌mAP50"] for v in pairs.values()], r["集成"]["流水线"]["品牌mAP50"]),
            ("流水线  品牌 mAP50-95", [v["品牌mAP50-95"] for v in pairs.values()], r["集成"]["流水线"]["品牌mAP50-95"]),
            ("流水线  品牌准确率", [v["品牌准确率"] for v in pairs.values()], r["集成"]["流水线"]["品牌准确率"])]
    fig, axes = plt.subplots(len(rows), 1, figsize=(8.6, 0.78 * len(rows) + 0.9), constrained_layout=True, sharex=False)
    for ax, (lab, xs, ens) in zip(axes, rows):
        xs = np.array(xs)
        ax.plot([xs.min(), xs.max()], [0, 0], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(xs[1:], np.zeros(len(xs) - 1), s=46, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3,
                   label="新加的种子" if ax is axes[0] else None)
        ax.scatter(xs[:1], [0], s=52, facecolors="white", edgecolors=BLUE, linewidths=2, zorder=3,
                   label="原来的种子（报告第 6 节）" if ax is axes[0] else None)
        ax.plot([xs.mean()], [0], "|", color=INK, ms=14, mew=1.6, zorder=4, label="种子均值" if ax is axes[0] else None)
        txt = f"均值 {xs.mean():.3f} ± {xs.std(ddof=1):.3f}"
        if ens is not None:
            ax.plot([ens], [0], "D", color=ORANGE, ms=8, mec="white", mew=1.2, zorder=5, label="4 种子集成" if ax is axes[2] else None)
            txt += f"　集成 {ens:.3f}"
        lo = min(xs.min(), ens if ens is not None else 9)
        hi = max(xs.max(), ens if ens is not None else -9)
        pad = max(0.02, (hi - lo) * 0.25)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, 1.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(0, 0.78, lab, transform=ax.transAxes, fontsize=9.5, color=INK, va="center")
        ax.text(1, 0.78, txt, transform=ax.transAxes, fontsize=8.5, color=INK2, va="center", ha="right")
        ax.tick_params(axis="x", labelsize=8)
    h = [a.get_legend_handles_labels() for a in axes]
    fig.legend([x for hh, _ in h for x in hh], [y for _, ll in h for y in ll], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("4 个随机种子的波动与集成的效果（val）", x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, "多种子与集成")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="src/eval_pipeline.py 的输出目录")
    ap.add_argument("--extra", required=True, help="src/report_data.py 的输出目录")
    ap.add_argument("--seeds", help="src/eval_seeds.py 的输出目录（有就画多种子图）")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    ev, extra = ROOT / args.eval, ROOT / args.extra
    m = jload(ev / "指标.json")
    preds = jload(ev / "预测.json")
    gt = ground_truth()
    D = Data()
    fig_method()
    fig_pipeline_instance()
    fig_data_overview(D)
    fig_brand_dist(D)
    fig_feature_counts(D)
    fig_feature_geometry(D)
    fig_train_A()
    fig_pr_A(extra)
    fig_det_errors(gt, preds)
    fig_train_B()
    fig_B_perclass(D, extra)
    fig_B_compare(extra)
    fig_B_brand_heat()
    fig_B_examples(extra)
    fig_ap(m)
    fig_confusion(gt, preds)
    fig_brand_errors(extra)
    fig_examples(gt, preds, ["ebike_0014.jpg", "ebike_0010.jpg", "ebike_0476.jpg", "ebike_0027.jpg"], "预测示例_成功",
                 "判对的例子（绿框 = 品牌判对；白色虚线 = 真值车框；数字 = 输出置信度）")
    fig_examples(gt, preds, ["ebike_0155.jpg", "ebike_0063.jpg", "ebike_0013.jpg", "ebike_0495.jpg"], "预测示例_失败",
                 "判错的例子（红框 = 品牌判错，括号里是真实品牌）")
    fig_speed(m, extra)
    if args.seeds:
        fig_seeds(ROOT / args.seeds)
    print("→", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
