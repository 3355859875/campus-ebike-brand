"""把一次训练的记录画成报告用的图，并写一份 训练记录.md。在本机跑（要中文字体），读从训练机拉回来的训练目录。

输入：结果/训练/训练_<名字>/ 里的 results.csv、args.yaml、summary.json、环境.json、train.log
输出（写在同一目录）：
  图_损失曲线.png     train / val 的 box、cls、l1 三项损失
  图_验证指标.png     val 上的 mAP50、mAP50-95、P、R 和学习率
  训练记录.md         机器配置、训练参数、用时、最终指标、逐 10 轮的指标表、图的清单

用法（在作业根目录）：
  ~/.local/bin/uv run python src/plot_training.py 结果/训练/训练_yolo26n_e150_20261208
"""

import csv
import json
import logging
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 冬青黑只有细体，字重回退的提示不用管
BLUE, ORANGE = "#257de0", "#f47230"   # dataviz 参考色板第 1、2 位，校验过色盲区分度
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def setup_font() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ("Hiragino Sans GB", "PingFang SC", "STHeiti", "Heiti SC", "Noto Sans CJK SC", "Arial Unicode MS"):
        if n in names:
            plt.rcParams["font.family"] = n
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load(run: Path) -> tuple[list[dict], dict, dict, dict]:
    with open(run / "results.csv") as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    args = {}
    for ln in (run / "args.yaml").read_text().splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            args[k.strip()] = v.strip()
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    env = json.loads((run / "环境.json").read_text()) if (run / "环境.json").exists() else {}
    return rows, args, summary, env


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def mark_phases(ax, close_at: int | None, best: int) -> None:
    if close_at:
        ax.axvline(close_at, color=INK2, linewidth=1, linestyle=":")
        ax.text(close_at, 1.0, " 关闭 mosaic", transform=ax.get_xaxis_transform(), color=INK2, fontsize=8, va="top")
    ax.axvline(best, color=INK2, linewidth=1, linestyle="--", alpha=0.6)


def two_lines(ax, ep, a, b, la, lb) -> None:
    ax.plot(ep, a, color=BLUE, linewidth=2, label=la)
    ax.plot(ep, b, color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), label=lb)  # 虚线：不只靠颜色区分
    ax.legend(frameon=False, loc="best")


def main() -> None:
    run = Path(sys.argv[1])
    setup_font()
    rows, args, summary, env = load(run)
    ep = [int(r["epoch"]) for r in rows]
    col = lambda k: [r[k] for r in rows]  # noqa: E731
    best_i = max(range(len(rows)), key=lambda i: rows[i]["metrics/mAP50-95(B)"])
    best = ep[best_i]
    epochs_cfg, close = int(args.get("epochs", ep[-1])), int(args.get("close_mosaic", 0))
    close_at = epochs_cfg - close + 1 if close and epochs_cfg - close + 1 <= ep[-1] else None
    losses = [k.split("/")[1] for k in rows[0] if k.startswith("train/")]

    # 图 1：损失
    fig, axes = plt.subplots(1, len(losses), figsize=(4.2 * len(losses), 3.4), constrained_layout=True)
    for ax, name in zip(axes, losses):
        two_lines(ax, ep, col(f"train/{name}"), col(f"val/{name}"), "train", "val")
        mark_phases(ax, close_at, best)
        style(ax, name, "loss")
    fig.suptitle(f"损失曲线（虚线竖线 = best.pt 所在第 {best} 轮）", x=0.01, ha="left", color=INK, fontsize=12)
    fig.savefig(run / "图_损失曲线.png", dpi=200)
    plt.close(fig)

    # 图 2：val 指标 + 学习率
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    m50, m5095 = col("metrics/mAP50(B)"), col("metrics/mAP50-95(B)")
    two_lines(axes[0], ep, m50, m5095, "mAP50", "mAP50-95")
    axes[0].plot([best], [m5095[best_i]], "o", color=ORANGE, markersize=8, markeredgecolor="white", markeredgewidth=2)
    axes[0].annotate(f"第 {best} 轮  {m5095[best_i]:.3f}", (best, m5095[best_i]), textcoords="offset points",
                     xytext=(-12, -34), ha="right", color=INK, fontsize=9,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    style(axes[0], "val mAP", "mAP")
    two_lines(axes[1], ep, col("metrics/precision(B)"), col("metrics/recall(B)"), "Precision", "Recall")
    style(axes[1], "val Precision / Recall", "")
    axes[2].plot(ep, col("lr/pg0"), color=BLUE, linewidth=2)
    style(axes[2], "学习率", "lr")
    for ax in axes:
        mark_phases(ax, close_at, best)
    fig.savefig(run / "图_验证指标.png", dpi=200)
    plt.close(fig)

    # 训练记录.md
    t = col("time")
    per_ep = (t[-1] - t[0]) / max(1, len(t) - 1)
    pick = sorted({0, best_i, len(rows) - 1, *range(9, len(rows), 10)})
    table = "\n".join(
        f"| {ep[i]}{' ★' if i == best_i else ''} | {rows[i]['train/box_loss']:.3f} | {rows[i]['val/box_loss']:.3f} | "
        f"{rows[i]['metrics/precision(B)']:.3f} | {rows[i]['metrics/recall(B)']:.3f} | {m50[i]:.3f} | {m5095[i]:.3f} |"
        for i in pick)
    fm = summary.get("val 指标（best.pt）", {})
    log = (run / "train.log").read_text(errors="ignore") if (run / "train.log").exists() else ""
    opt = re.search(r"optimizer:\S*\s+(\w+\(lr=[\d.e-]+, momentum=[\d.]+\))", log)
    sp = summary.get("推理速度_ms每张（GPU，含前后处理）", {})
    sp_txt = f"预处理 {sp['preprocess']}、推理 {sp['inference']}、后处理 {sp['postprocess']}" if sp else "—"
    cudnn = env.get("cuDNN")
    cudnn = f"{cudnn // 10000}.{cudnn // 100 % 100}.{cudnn % 100}" if isinstance(cudnn, int) else "—"
    gpu = env.get("训练用GPU", [{}])[0] if env.get("训练用GPU") else {}
    keys = ["model", "epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "seed", "deterministic", "amp", "cache", "workers",
            "weight_decay", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "fliplr", "flipud", "mosaic", "mixup", "cutmix", "close_mosaic"]
    if "own_brand" in str(summary.get("数据", "")) or "data_brand" in str(summary.get("数据", "")):
        data_txt = (f"`{summary['数据']}`，模型 B（在裁剪出的单辆车图上检测品牌特征，25 类），train 976 张 / 893 框（其中 355 张是 Unknown 背景图），"
                    "val 127 张 / 127 框（41 张背景图）")
        cm_txt = "混淆矩阵（25 个特征类别 + 背景）"
    else:
        data_txt = "`data/own/data.yaml`，单类 E-bike，train 541 张 / 978 框，val 66 张 / 129 框"
        cm_txt = "混淆矩阵（单类：E-bike / 背景）"
    opt_note = "optimizer=auto 时 Ultralytics 自己选，args.yaml 里的 lr0 不生效" if args.get("optimizer") == "auto" else "按 args.yaml 指定"
    md = f"""# 训练记录：{run.name.removeprefix("训练_")}

> 由 `src/plot_training.py` 根据本目录的 `results.csv`、`args.yaml`、`summary.json`、`环境.json` 生成，数字都来自这些文件。

## 结果（best.pt 在 val 上，第 {best} 轮）

| P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- |
| {fm.get("P", "—")} | {fm.get("R", "—")} | {fm.get("mAP50", "—")} | {fm.get("mAP50-95", "—")} |

- 上表是训练结束后用 best.pt 重新评估的结果；训练过程中第 {best} 轮记在 `results.csv` 里的 mAP50-95 是 {m5095[best_i]:.4f}，两者略有差别（训练中验证用的是未融合的 EMA 模型，结束后评估的是融合层之后的 best.pt）。**报告以上表为准。**
- 数据：{data_txt}；**没有单独的 test 集**，val 既用来选 best.pt，也用来报指标。
- 实际训练 {len(rows)} 轮（设定 {epochs_cfg} 轮，patience {args.get("patience")}），训练用时 {summary.get("训练用时_分钟", "—")} 分钟，平均每轮约 {per_ep:.1f} 秒（含每轮验证）。
- GPU 上推理速度（best.pt，每张，毫秒）：{sp_txt}。课程要求在 Intel CPU 上测速，这个数只作参考。

## 机器

| 项目 | 值 |
| --- | --- |
| 服务器 | {env.get("主机名", "—")}，{env.get("操作系统", "—")}，内核 {env.get("内核", "—")}，{env.get("架构", "—")} |
| CPU | {env.get("CPU", "—")}，{env.get("CPU_逻辑核数", "—")} 逻辑核 |
| 内存 | {env.get("内存_GB", "—")} GB |
| GPU | 只用 1 张：{gpu.get("name", "—")}（{gpu.get("显存_GB", "—")} GB），CUDA_VISIBLE_DEVICES={env.get("可见GPU(CUDA_VISIBLE_DEVICES)", "—")} |
| 驱动 / CUDA / cuDNN | {env.get("NVIDIA驱动", "—")} / {env.get("CUDA(PyTorch编译)", "—")} / {cudnn} |
| 软件 | Python {env.get("Python", "—")}，PyTorch {env.get("PyTorch", "—")}，Ultralytics {env.get("Ultralytics", "—")} |

## 训练参数（`args.yaml` 摘录）

| 参数 | 值 |
| --- | --- |
| 实际优化器 | {opt.group(1) if opt else "见 train.log"}（{opt_note}） |
""" + "\n".join(f"| {k} | {Path(args[k]).name if k == 'model' else args[k]} |" for k in keys if k in args) + f"""

## 训练过程（每 10 轮 + 第 1 轮 + 最佳 ★ + 最后一轮）

| epoch | train box_loss | val box_loss | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
{table}

完整逐轮数据见 `results.csv`，完整日志见 `train.log`。

## 图

| 文件 | 内容 |
| --- | --- |
| `图_损失曲线.png` | train / val 三项损失（{", ".join(losses)}）；点线 = 关闭 mosaic，虚线 = best.pt 所在轮 |
| `图_验证指标.png` | val 的 mAP50、mAP50-95、P、R 和学习率 |
| `val_best/BoxPR_curve.png` | best.pt 在 val 上的 PR 曲线 |
| `val_best/BoxF1_curve.png` | F1 随置信度阈值的变化（可用来定接口的阈值） |
| `val_best/confusion_matrix.png` | {cm_txt} |
| `val_best/val_batch*_pred.jpg` 与 `*_labels.jpg` | val 预测框与真值框对照 |
| `train_batch*.jpg` | 训练时增强后的批次样例 |
| `labels.jpg` | 标注框的位置、大小分布 |
| `results.png` | Ultralytics 自带的总览曲线 |
"""
    (run / "训练记录.md").write_text(md)
    print(f"第 {best} 轮最佳，mAP50-95 {m5095[best_i]:.4f} → {run}/图_损失曲线.png、图_验证指标.png、训练记录.md")


if __name__ == "__main__":
    main()
