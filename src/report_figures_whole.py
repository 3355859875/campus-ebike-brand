"""方法二报告的统计图，输出到 report/图/（纯矢量 PDF）。数字全部来自结果文件。

  uv run python src/report_figures_whole.py [图名 ...]      # 不写图名就全画；照片类的图见 report_photos_whole.py

配色：方法二 = 红，方法一和对照 = 灰，辅助线条 = 深蓝。
"""

import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colorbar  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
OUT, RES = ROOT / "report/图", ROOT / "结果"
WHOLE, KD = RES / "方法二/方法二-合并数据-20261230", RES / "方法二/方法二-蒸馏-20261230"      # 前五组 / 最终版 v3.0
DATA = RES / "方法二/报告图数据-v3.0-20261230/数据.json"
RED, PINK, GRAY, DARK, NAVY, INK, INK2, GRID = "#d7263d", "#f3b6be", "#9aa1ac", "#59616e", "#1f4172", "#1c1e21", "#63676d", "#e6e8eb"
CN = dict(YADEA="雅迪", AIMA="爱玛", TAILG="台铃", NineBot="九号", Luyuan="绿源", NIU="小牛", Other="其他", Unknown="看不出", XDAO="小刀",
          SUNRA="新日", JINJIAN="金箭", LIMA="立马")
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def jload(p):
    return json.loads(Path(p).read_text())


def setup():
    font_manager.fontManager.addfont(FONT)
    matplotlib.colorbar.Colorbar.n_rasterize = 10**9
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=FONT).get_name(), "font.size": 9.5, "axes.unicode_minus": False, "pdf.fonttype": 42,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.titlesize": 10.5, "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8.8, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def rows(p):
    with open(p, encoding="utf-8-sig") as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def counts():
    own = Counter(v["brand"] for k, v in jload(ROOT / "data/own_brand/标注.json")["crops"].items() if (ROOT / f"data/own_brand/crops/train/{k}.jpg").exists())
    mer = {b: len(list((ROOT / f"data/merged/brand/train/{b}").glob("*.jpg"))) for b in CN}
    return own, mer


def data():
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.7), gridspec_kw={"width_ratios": [1, 1.35]}, constrained_layout=True)
    M = Counter((r["来源"], "用" if r["去向"] in ("train", "val") else "考" if r["去向"].startswith("和考卷") else "重") for r in rows(ROOT / "data/merged/清单.csv"))
    a = ax[0]
    for i, s in enumerate(("自己", "老师")):
        x = 0
        for k, c, n in (("用", RED, "进入合并数据"), ("重", GRAY, "重复，不再用"), ("考", NAVY, "和验证集、测试集同图")):
            v = M[s, k]
            a.barh(i, v, left=x, color=c, height=0.5, label=n if i else None, edgecolor="white")
            if v > 250:
                a.text(x + v / 2, i, v, ha="center", va="center", color="white", fontsize=9.5)
            else:
                a.annotate(str(v), (x + v / 2 + (30 if i == 0 and k == "用" else -45 if i and k == "重" else 35 if i and k == "考" else 0), i + 0.25), xytext=(0, 3), textcoords="offset points", ha="center", color=c, fontsize=9)
            x += v
    a.set_yticks([0, 1], ["自己标注的\n607 张", "老师训练集\n2820 张"])
    a.set_ylim(-0.6, 2.15)
    a.set_xlabel("图片数")
    a.legend(loc="upper left", ncol=1)
    a.set_title("(a) 每张图的去向")
    grid(a, "x")
    own, mer = counts()
    a, ks = ax[1], sorted(CN, key=lambda b: mer[b])
    for i, b in enumerate(ks):
        a.plot([own[b], mer[b]], [i, i], color=PINK, lw=3, solid_capstyle="round", zorder=1)
        a.scatter(own[b], i, color=GRAY, s=42, zorder=2)
        a.scatter(mer[b], i, color=RED, s=42, zorder=2)
        a.text(own[b] / 1.13, i, own[b], ha="right", va="center", fontsize=8.5, color=INK2)
        a.text(mer[b] * 1.13, i, mer[b], ha="left", va="center", fontsize=8.5, color=RED)
    a.set_xscale("log")
    a.set_xlim(3, 1200)
    a.set_xticks([5, 10, 50, 100, 500, 1000], ["5", "10", "50", "100", "500", "1000"])
    a.minorticks_off()
    a.set_yticks(range(12), [CN[b] for b in ks])
    a.set_xlabel("训练用的车数（对数刻度）")
    a.scatter([], [], color=GRAY, s=42, label=f"只有自己的数据（{sum(own.values())} 辆）")
    a.scatter([], [], color=RED, s=42, label=f"合并后（{sum(mer.values())} 辆）")
    a.legend(loc="upper left", borderaxespad=0.1, handletextpad=0.2)
    a.set_title("(b) 每个类别的训练车数")
    grid(a, "x")
    save(fig, "合并数据")


def train():
    T = WHOLE / "训练记录"
    d = rows(T / "m2_det_s0/results.csv")
    e = [int(r["epoch"]) for r in d]
    g = lambda k: [float(r[k]) for r in d]
    fig, ax = plt.subplots(2, 2, figsize=(8, 5.2), constrained_layout=True)
    ax = ax.ravel()
    a = ax[0]
    a.plot(e, g("train/box_loss"), color=GRAY, label="训练")
    a.plot(e, g("val/box_loss"), color=RED, label="验证")
    a.axvspan(70.5, 80, color="#f1f2f4", zorder=0)
    a.text(75, a.get_ylim()[1], "关闭\nmosaic", ha="center", va="top", fontsize=8, color=INK2)
    a.set_title("(a) 找车模型：框损失")
    a = ax[1]
    a.plot(e, g("metrics/mAP50(B)"), color=GRAY, label="mAP50")
    v = g("metrics/mAP50-95(B)")
    a.plot(e, v, color=RED, label="mAP50-95")
    i = int(np.argmax(v))
    a.scatter(e[i], v[i], color=RED, s=30, zorder=3)
    a.annotate(f"第 {e[i]} 轮 {v[i]:.3f}", (e[i], v[i]), xytext=(0, 7), textcoords="offset points", ha="right", fontsize=8.5, color=RED)
    a.set_title("(b) 找车模型：内部验证")
    a = ax[2]
    for s in range(3):
        for z, c in (("n", GRAY), ("s", RED)):
            r = rows(T / f"m-{z}-s{s}/results.csv")
            y = [float(x["metrics/accuracy_top1"]) * 100 for x in r]
            a.plot(range(1, len(y) + 1), y, color=c, lw=1, alpha=0.75, label={"n": "26n（3 个种子）", "s": "26s（3 个种子）"}[z] if s == 0 else None)
            j = int(np.argmax(y))
            a.scatter(j + 1, y[j], color=c, s=22, zorder=3, edgecolor="white", linewidth=0.6)
    a.set_ylabel("判对率 %")
    a.set_title("(c) 品牌模型：内部验证")
    a = ax[3]
    for s in range(3):
        r = rows(T / f"m-s-s{s}/results.csv")
        x = range(1, len(r) + 1)
        a.plot(x, [float(q["train/loss"]) for q in r], color=GRAY, lw=1.1, label="训练" if s == 0 else None)
        a.plot(x, [float(q["val/loss"]) for q in r], color=RED, lw=1.1, label="验证" if s == 0 else None)
    a.set_title("(d) 品牌模型 26s：损失")
    for a in ax:
        a.set_xlabel("训练轮数")
        a.legend(loc="lower right" if a is ax[1] else "best")
        grid(a)
    save(fig, "训练过程")


def final():
    return next(q for q in jload(KD / "验证集成绩.json")["成绩"] if q["name"] == "v3" and q["sub"] == 531)


def groups():
    """六组设置 → 每个指标的各次训练结果。"""
    Q = {(q["name"], q["sub"]): q for q in jload(WHOLE / "验证集成绩.json")}
    o = jload(RES / "方法二/品牌分类对比-20261230/结果.json")
    K = ("acc", "map50", "map")
    one = lambda q: [[q[k]] for k in K]
    many = lambda L: [[q[k] for q in L] for k in K]
    ours = np.array(o["runs"]["ours-n"])
    return [("方法一：找车标", one(o["base"])), ("换方法：看整车", [ours[:, 0].tolist(), ours[:, 2].tolist(), ours[:, 3].tolist()]),
            ("换数据：合并数据", many([Q[f"old/m-n-s{i}", 531] for i in range(3)])), ("换找车：重新训练", many([Q[f"new/m-n-s{i}", 531] for i in range(3)])),
            ("换网络：26s 三个平均", one(Q["new/s平均", 531])), ("最终版：加教师模型", one(final()))]


def main_result():
    G, D = groups(), jload(DATA)["自助法"]
    fig, ax = plt.subplots(1, 3, figsize=(8, 3.3), sharey=True, constrained_layout=True)
    for j, (t, f, ci) in enumerate((("品牌判对率", "{:.1%}", "判对"), ("mAP50", "{:.3f}", "mAP50"), ("mAP50-95", "{:.3f}", None))):
        a = ax[j]
        m = [np.mean(g[1][j]) for g in G]
        a.plot(m, range(6), color=GRID, lw=2, zorder=0)
        for i, (n, v) in enumerate(G):
            c = RED if i == 5 else GRAY if i == 0 else DARK
            if i in (0, 5) and ci:
                a.plot(D[f"{ci}_{'方法二' if i else '方法一'}"], [i, i], color=c, lw=2, alpha=0.55, zorder=1)
            if len(v[j]) > 1:
                a.scatter(v[j], [i] * len(v[j]), color=c, s=15, alpha=0.5, zorder=2, linewidths=0)
            a.scatter(m[i], i, color=c, s=62, zorder=3, edgecolor="white")
            a.text(m[i], i - 0.26, f.format(m[i]), ha="center", va="bottom", fontsize=9.5, color=c)
        a.set_title(f"({'abc'[j]}) {t}")
        lo, hi = a.get_xlim()
        a.set_xlim(lo - 0.02, hi + 0.02)
        grid(a, "x")
    ax[0].set_yticks(range(6), [g[0] for g in G])
    ax[0].set_ylim(5.45, -0.75)
    ax[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    save(fig, "主结果")


def brand_ap():
    f, b = final()["ap"], jload(RES / "方法二/品牌分类对比-20261230/结果.json")["base"]["ap"]
    D = jload(DATA)
    own, mer = counts()
    ks = sorted(CN, key=lambda k: f[k] - b[k])
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.9), gridspec_kw={"width_ratios": [1.35, 1]}, constrained_layout=True)
    a = ax[0]
    for i, k in enumerate(ks):
        a.plot([b[k], f[k]], [i, i], color=PINK, lw=4, solid_capstyle="round", zorder=1)
        a.scatter(b[k], i, color=GRAY, s=52, zorder=2)
        a.scatter(f[k], i, color=RED, s=52, zorder=2)
        a.text(f[k] + 0.025, i, f"{f[k]:.2f}", va="center", fontsize=8.8, color=RED)
        a.text(b[k] - 0.025, i, f"{b[k]:.2f}", va="center", ha="right", fontsize=8.8, color=INK2)
    a.set_yticks(range(12), [f"{CN[k]}（{D['每类车数'][k]} 辆）" for k in ks])
    a.set_xlim(-0.05, 1)
    a.set_xlabel("AP50（括号里是评测集中的车数）")
    a.scatter([], [], color=GRAY, s=52, label="方法一")
    a.scatter([], [], color=RED, s=52, label="方法二最终版")
    a.legend(loc="lower right", bbox_to_anchor=(1.01, 0.99), ncol=2, borderaxespad=0, columnspacing=1, handletextpad=0.1)
    a.set_title("(a) 各类别的 AP50")
    grid(a, "x")
    a = ax[1]
    kk = [k for k in CN if k not in ("Other", "Unknown")]
    x, y = np.array([mer[k] for k in kk]), np.array([f[k] for k in kk])
    a.scatter(x, y, color=RED, s=46, zorder=3)
    a.scatter([mer["Other"], mer["Unknown"]], [f["Other"], f["Unknown"]], facecolor="white", edgecolor=RED, s=46, zorder=3)
    off = {"雅迪": (-8, 7), "爱玛": (2, -14), "小刀": (6, 5), "台铃": (6, 4), "九号": (6, 3), "小牛": (6, 3), "其他": (6, -12), "看不出": (6, 4), "金箭": (-8, -14), "立马": (6, 5)}
    for k in CN:
        a.annotate(CN[k], (mer[k], f[k]), xytext=off.get(CN[k], (6, 3)), textcoords="offset points", fontsize=8.8, color=INK)
    r = np.corrcoef(np.log10(x), y)[0, 1]
    c = np.polyfit(np.log10(x), y, 1)
    xs = np.array([36, 760])
    a.plot(xs, np.polyval(c, np.log10(xs)), color=GRAY, ls="--", lw=1.2, zorder=1)
    a.text(0.03, 0.96, f"10 个品牌：r = {r:.2f}", transform=a.transAxes, va="top", fontsize=9, color=INK2)
    a.set_xscale("log")
    a.set_xticks([50, 100, 200, 500], ["50", "100", "200", "500"])
    a.minorticks_off()
    a.set_xlim(32, 1000)
    a.set_ylim(0, 1.05)
    a.set_xlabel("训练用的车数（对数刻度）")
    a.set_ylabel("AP50")
    a.set_title("(b) 车数与效果")
    grid(a)
    save(fig, "各品牌AP")
    print("样本量与AP r", r)


def confusion():
    D = jload(DATA)
    N, ks = D["类别"], sorted((k for k in CN if k not in ("Other", "Unknown")), key=lambda k: -D["每类车数"][k]) + ["Other", "Unknown"]
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 4.2), constrained_layout=True, sharey=True)
    for a, n, c in ((ax[0], "方法一", "#4a525c"), (ax[1], "方法二", RED)):
        M = np.array(D["混淆"][n])[[N.index(k) for k in ks]][:, [N.index(k) for k in ks] + [12]]
        P = M / M.sum(1, keepdims=True)
        a.pcolormesh(np.arange(14), np.arange(13), P, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff", c]), vmin=0, vmax=1, edgecolors="#eceef0", linewidth=0.6)
        for i in range(12):
            for j in range(13):
                if M[i, j]:
                    a.text(j + .5, i + .5, M[i, j], ha="center", va="center", fontsize=8.2, color="white" if P[i, j] > .5 else INK)
        a.set_xticks(np.arange(13) + .5, [CN[k] for k in ks] + ["没框到"], rotation=45, ha="right", rotation_mode="anchor")
        a.set_yticks(np.arange(12) + .5, [CN[k] for k in ks])
        a.set_ylim(12, 0)
        a.set_aspect("equal")
        a.tick_params(length=0)
        a.set_xlabel("判成")
        a.set_title(f"({'a' if n == '方法一' else 'b'}) {n}{'最终版' if n == '方法二' else ''}：判对 {int(np.trace(M[:, :12]))} / 678")
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].set_ylabel("实际")
    save(fig, "混淆矩阵")


def analysis():
    D = jload(DATA)
    fig, m = plt.subplot_mosaic([["a", "a"], ["b", "c"]], figsize=(8, 5.3), constrained_layout=True, height_ratios=[0.8, 1])
    ax = [m[k] for k in "abc"]
    a = ax[0]
    ks = [("判对", "#2f9e6e"), ("判成别的品牌", RED), ("有品牌判成看不出", GRAY), ("看不出判成某品牌", "#e8a33d"), ("没框到车", NAVY)]
    for i, n in enumerate(("方法二", "方法一")):
        x = 0
        for k, c in ks:
            v = D["错误"][n][k]
            a.barh(i, v, left=x, color=c, height=0.52, edgecolor="white", label=k if i else None)
            if v >= 20:
                a.text(x + v / 2, i, v, ha="center", va="center", color="white", fontsize=9)
            x += v
    a.set_yticks([0, 1], ["方法二\n最终版", "方法一"])
    a.set_ylim(-0.5, 1.95)
    a.set_xlim(0, 678)
    a.set_xlabel("车数")
    a.legend(loc="upper left", ncol=5, columnspacing=1.2, handlelength=1.2)
    a.set_title("(a) 678 辆车的结果构成")
    a = ax[1]
    S = D["车大小"]
    x = range(len(S))
    a.plot(x, [s["方法一"] * 100 for s in S], "-o", color=GRAY, label="方法一")
    a.plot(x, [s["方法二"] * 100 for s in S], "-o", color=RED, label="方法二最终版")
    lab = ["<5%", "5–15%", "15–30%", "30–50%", ">50%"]
    a.set_xticks(list(x), [f"{l}\n{s['车']} 辆" for l, s in zip(lab, S)])
    a.set_ylim(0, 100)
    a.set_xlabel("车框占整张图的面积")
    a.set_ylabel("判对率 %")
    a.legend(loc="upper left")
    a.set_title("(b) 车的大小")
    grid(a, "y")
    a = ax[2]
    C = D["置信度"]
    a.plot([0.2, 1], [20, 100], color=GRAY, ls="--", lw=1.2, label="概率 = 判对率")
    a.plot([c["平均概率"] for c in C], [c["判对"] * 100 for c in C], "-", color=RED, lw=1.4)
    a.scatter([c["平均概率"] for c in C], [c["判对"] * 100 for c in C], s=[20 + c["车"] for c in C], color=RED, zorder=3, label="方法二（点越大车越多）")
    a.set_xlim(0.25, 1.05)
    a.set_ylim(0, 105)
    a.set_xlabel("模型给最高品牌的概率")
    a.set_ylabel("判对率 %")
    lg = a.legend(loc="lower right")
    lg.legend_handles[-1].set_sizes([45])
    a.set_title("(c) 概率可不可信")
    grid(a)
    save(fig, "错误分析")


def locate():
    D = jload(DATA)["找车AP"]
    x = np.linspace(.5, .95, 10)
    fig, a = plt.subplots(figsize=(4.9, 3))
    for (n, v), c in zip(D.items(), (GRAY, RED)):
        a.plot(x, v, "-o", color=c, ms=4, label=f"{n}（AP50-95 {np.mean(v):.3f}）")
    a.fill_between(x, *D.values(), color=PINK, alpha=0.35, lw=0)
    a.set_xticks(x[::1], [f"{t:.2f}" for t in x], fontsize=8.5)
    a.set_ylim(0, 1)
    a.set_xlabel("算框对所要求的 IoU")
    a.set_ylabel("AP（只看框，不看品牌）")
    a.legend(loc="lower left")
    grid(a)
    save(fig, "找车定位")


def cover():
    D = jload(KD / "挡车标测试.json")
    R, S = D["每辆车"], D["汇总"]
    fig, m = plt.subplot_mosaic([["a", "b"], ["c", "c"]], figsize=(8, 5.6), constrained_layout=True, height_ratios=[1.15, 1])
    ax = [m[k] for k in "abc"]
    a = ax[0]
    for v, c, n in ((S["盖别处后还对"], GRAY, "挡同样大小的别处"), (S["盖车标后还对"], RED, "挡住车标")):
        a.plot([0, 1], [100, v * 100], "-o", color=c, lw=2.2, ms=7)
        a.text(1.05, v * 100, f"{v:.1%}\n{n}", va="center", color=c, fontsize=9.5)
    a.set_xticks([0, 1], ["不挡", "挡住一块"])
    a.set_xlim(-0.15, 1.85)
    a.set_ylim(0, 108)
    a.set_ylabel("还能判对的比例 %")
    a.set_title(f"(a) {S['其中判对并参加测试']} 辆原本判对的车")
    grid(a, "y")
    a = ax[1]
    a.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    a.scatter([r["盖别处"] for r in R], [r["盖车标"] for r in R], color=RED, s=20, alpha=0.55, linewidths=0)
    a.set_xlim(0, 1.03)
    a.set_ylim(-0.03, 1.03)
    a.set_xlabel("挡别处时，正确品牌的概率")
    a.set_ylabel("挡车标时，正确品牌的概率")
    a.set_title("(b) 每个点是一辆车")
    grid(a)
    a = ax[2]
    bs = [b for b, n in Counter(r["品牌"] for r in R).most_common() if n >= 3]
    lo = [r for r in R if r["品牌"] not in bs]
    L = [(f"{CN[b]}（{sum(r['品牌'] == b for r in R)} 辆）", [r for r in R if r["品牌"] == b]) for b in bs]
    if lo:
        L.append((f"其余（{len(lo)} 辆）", lo))
    for i, (n, q) in enumerate(L[::-1]):
        m = np.mean([r["盖车标"] for r in q]), np.mean([r["盖别处"] for r in q])
        a.plot(m, [i, i], color=PINK, lw=4, zorder=1)
        a.scatter(m[0], i, color=RED, s=48, zorder=2, label="挡车标" if i == 0 else None)
        a.scatter(m[1], i, color=GRAY, s=48, zorder=2, label="挡别处" if i == 0 else None)
    a.set_yticks(range(len(L)), [n for n, _ in L[::-1]])
    a.set_ylim(-0.6, len(L) + 0.6)
    a.set_xlim(0, 1.02)
    a.set_xlabel("正确品牌的平均概率")
    a.legend(loc="upper left", ncol=2)
    a.set_title("(c) 分品牌")
    grid(a, "x")
    save(fig, "挡车标测试")


INTEL = RES / "测速/测速-v3.0-i5-14600KF-20261230"


def _steps(intel=False):
    return jload(next(INTEL.glob("steps_*.json")) if intel else sorted((RES / "测速/测速-优化拆分-20261230/含方法一").glob("*.json"))[-1])


def speed():
    ks = ("读图", "模型A", "裁剪与模型B")
    m4 = {s["版本"]: [s["均值_ms"][k] for k in ks] for s in _steps()["步骤"]}
    it = {s["版本"]: [s["均值_ms"][k] for k in ks] for s in _steps(True)["步骤"]}
    b = {r["方案"]: [r["分段均值_ms"][k] for k in ks] for r in jload(next(INTEL.glob("bench_*.json")))["结果"]}
    it |= {"方法一 FP32": b["final:openvino"], "方法一 INT8": b["final_int8:openvino"]}
    L = [("方法一，FP32", "方法一 FP32", 0), ("方法一，INT8", "方法一 INT8", 0), ("方法二，基本写法", "PyTorch 原样", 1), ("+ 换成 OpenVINO", "换成 OpenVINO", 1),
         ("+ 按需解码", "大图按需解码", 1), ("+ 共用预处理", "直接调用", 1), ("+ 三个同时计算", "三个同时算", 1), ("+ INT8（提交版）", "INT8", 1)]
    pos = [i + (0.35 if i > 5 else 0) for i in range(len(L))]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    for a, S, n, mx in ((ax[0], it, "(a) Intel i5-14600KF", 262), (ax[1], m4, "(b) Apple M4", 194)):
        for y, (_, k, me) in zip(pos, L[::-1]):
            x = 0
            for w, c in zip(S[k], ("#e8a5ad", "#e06274", RED) if me else ("#d3d7dc", "#b4bac3", GRAY)):
                a.barh(y, w, left=x, color=c, height=0.66, edgecolor="white")
                a.text(x + w / 2, y, f"{int(w + 0.5)}", ha="center", va="center", fontsize=8.2, color="white" if c in (RED, "#e06274", GRAY) else INK)
                x += w
            a.text(x + 3, y, f"{x:.0f}", va="center", fontsize=9.5, color=RED if me else DARK)
        a.set_xlim(0, mx)
        a.set_title(n)
        a.set_xlabel("每张图的平均耗时（毫秒）")
        grid(a, "x")
    ax[0].set_yticks(pos, [n for n, _, _ in L[::-1]])
    fig.tight_layout(w_pad=1.2)
    save(fig, "速度")


def quant():
    Q = jload(ROOT / "report/展示PPT/数据/性能数据.json")["量化"]
    M4, S = ({s["版本"]: s for s in _steps(q)["步骤"]} for q in (False, True))
    amd = {r["方案"]: r["分段均值_ms"]["模型A"] for r in jload(next((RES / "测速/测速-方法二-20261230/AMD-7840H").rglob("*.json")))["结果"]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8, 2.6), gridspec_kw={"width_ratios": [1.05, 1, 1.05]})
    h = np.array(Q["直方图"]) / sum(Q["直方图"]) * 100
    a.bar(np.linspace(-125, 125, 51), h, width=4.6, color=RED)
    a.set_xlabel("量化后的整数")
    a.set_ylabel("占全部权重（%）")
    a.set_title("(a) 品牌模型的权重")
    grid(a, "y")
    M = [("Intel i5", S["三个同时算"]["均值_ms"]["模型A"], S["INT8"]["均值_ms"]["模型A"]), ("AMD R7", amd["whole:openvino"], amd["whole_int8:openvino"]),
         ("Apple M4", M4["三个同时算"]["均值_ms"]["模型A"], M4["INT8"]["均值_ms"]["模型A"])]
    for i, (_, x, y) in enumerate(M):
        for d, v, col in ((-0.19, x, GRAY), (0.19, y, RED)):
            b.bar(i + d, v, 0.36, color=col, label=(["FP32", "INT8"][d > 0]) if i == 0 else None)
            b.text(i + d, v + 0.4, f"{v:.0f}", ha="center", fontsize=8.8, color=INK)
    b.set_xticks(range(3), [m[0] for m in M])
    b.set_ylim(0, 33)
    b.set_ylabel("找车耗时（毫秒）")
    b.legend(loc="upper left", ncol=2, columnspacing=1)
    b.set_title("(b) 同一个找车网络")
    grid(b, "y")
    ver = ["PyTorch 原样", "换成 OpenVINO", "大图按需解码", "直接调用", "三个同时算", "INT8"]
    for big, col, n in ((True, RED, "大照片（28 张）"), (False, GRAY, "小照片（38 张）")):
        v = [np.mean([r["合计"] for r in S[k]["逐张"] if (r["短边"] >= 2560) == big]) for k in ver]
        c.plot(range(6), v, "-o", color=col, ms=4.5, label=n)
        for i in (0, 5):
            c.text(i, v[i] + (11 if big else -34), f"{v[i]:.0f}", ha="center", fontsize=8.8, color=col if big else DARK)
    c.set_xticks(range(6), ["基本", "+OV", "解码", "共用", "同时", "INT8"], fontsize=7.8)
    c.set_xlim(-0.5, 5.5)
    c.set_ylim(0, 400)
    c.set_ylabel("每张耗时（毫秒）")
    c.legend(loc="upper right")
    c.set_title("(c) Intel 上，按照片大小")
    grid(c, "y")
    fig.tight_layout(w_pad=1.6)
    save(fig, "量化与读图")


def distill():
    """老师教学生：交叉验证里没见过的车，按原标注算。"""
    B = RES / "数据/数据清洗-20261230"

    def L(pat, folds):
        d = {}
        for f in folds:
            d.update(jload(next(B.glob(pat.replace("#", str(f))))))
        return d

    def hit(d):
        y = np.array([v["y"] for v in d.values()])
        return y, np.array([max(v["p"], key=v["p"].get) == v["y"] for v in d.values()])

    S = [("原来的做法", "交叉验证-原始/cls-s-s0-f#.json", GRAY), ("换训练设置\n清洗标注", "蒸馏/kd-yolo26s-cls-320-a0-s0-f#.json", DARK),
         ("再加教师\n（最终做法）", "蒸馏/kd-yolo26s-cls-320-a0.7-s0-f#.json", RED), ("教师自己\nDINOv3-B", "交叉验证-老师/清洗后/*-s0-f#.json", NAVY)]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6), gridspec_kw={"width_ratios": [1, 1.05]}, constrained_layout=True)
    a = ax[0]
    m = []
    for i, (n, p, c) in enumerate(S):
        m.append(hit(L(p, (0, 1)))[1].mean() * 100)
        a.scatter([i] * 2, [hit(L(p, (f,)))[1].mean() * 100 for f in (0, 1)], color=c, s=16, alpha=0.55, linewidths=0)
        a.scatter(i, m[-1], color=c, s=70, zorder=3, edgecolor="white")
        a.annotate(f"{m[-1]:.1f}", (i, m[-1]), xytext=(9, -3), textcoords="offset points", fontsize=9.5, color=c)
    a.plot(range(3), m[:3], color=GRID, lw=2, zorder=0)
    a.set_xticks(range(4), [s[0] for s in S], fontsize=8.3)
    a.set_xlim(-0.45, 3.65)
    a.set_ylabel("判对率 %")
    a.set_title("(a) 同样大小的 26s，一步步改")
    grid(a, "y")
    (y, h), (y2, h2) = hit(L(S[0][1], range(5))), hit(L(S[3][1], range(5)))
    a, ks = ax[1], sorted(CN, key=lambda b: h2[y2 == b].mean() - h[y == b].mean())
    for i, b in enumerate(ks):
        u, v = h[y == b].mean() * 100, h2[y2 == b].mean() * 100
        a.plot([u, v], [i, i], color="#c5d0e0", lw=4, solid_capstyle="round", zorder=1)
        a.scatter(u, i, color=GRAY, s=44, zorder=2, label="26s，原来的做法" if not i else None)
        a.scatter(v, i, color=NAVY, s=44, zorder=2, label="教师 DINOv3-B" if not i else None)
    a.set_yticks(range(12), [f"{CN[b]}（{int((y == b).sum())} 辆）" for b in ks])
    a.set_xlim(0, 100)
    a.set_xlabel("判对率 %")
    a.legend(loc="lower right", bbox_to_anchor=(1.01, 0.99), ncol=2, fontsize=8, borderaxespad=0, columnspacing=0.8, handletextpad=0.1)
    a.set_title("(b) 逐类对比")
    grid(a, "x")
    save(fig, "教师指导")
    print("两折合计", [round(x, 2) for x in m], "五折", h.mean(), h2.mean(), {b: (round(h[y == b].mean(), 2), round(h2[y2 == b].mean(), 2)) for b in ks})


FIGS = {"教师指导": distill, "速度": speed, "量化与读图": quant, "合并数据": data, "训练过程": train, "主结果": main_result, "各品牌AP": brand_ap, "混淆矩阵": confusion, "错误分析": analysis, "找车定位": locate, "挡车标测试": cover}

if __name__ == "__main__":
    setup()
    for n in sys.argv[1:] or FIGS:
        FIGS[n]()
        print("✓", n)
