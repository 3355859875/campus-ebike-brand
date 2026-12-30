"""把几台机器上 src/bench.py 的测速结果放在一起比较：汇总表（Markdown + JSON）和报告用的对比图。

  ~/.local/bin/uv run python src/bench_compare.py \\
      --run "Apple M4|CPU|结果/测速/测速_AppleM4_20261208/bench_Apple_M4_20261208_214049.json" \\
      --run "Apple M4|CPU|结果/测速/测速_AppleM4_20261208/bench_Apple_M4_20261208_232404.json" \\
      --run "Intel i5-14600KF|CPU|结果/测速/测速_i5-14600KF_20261208/bench_Intel_R_Core_TM_i5-14600KF_20261208_231400.json" \\
      --run "RTX 4090|GPU|结果/测速/测速_RTX4090_20261208/bench_NVIDIA_GeForce_RTX_4090_20261208_232440.json" \\
      --gpu-micro 结果/测速/测速_RTX4090_20261208/gpu_micro.json --out 结果/测速/测速对比_20261208

--run 写成「设备名|CPU 或 GPU|结果 json」。同一设备给了多个文件时，同一方案以先给的为准，后面的只补缺的方案。
图存到 report/图/速度对比.svg/.pdf，配色和其他报告图一致（读图 = 灰、模型 A = 蓝、裁剪 + 模型 B = 橙）。
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_figures import AQUA, BLUE, GRID, INK, INK2, MUTE, ORANGE, OUT, ROOT, VIOLET, YELLOW, grid, save, setup  # noqa: E402

CONFIGS = [("final:pt", "单模型 · PyTorch"), ("final:openvino", "单模型 · OpenVINO FP32"),
           ("final_int8:openvino", "单模型 · OpenVINO INT8"), ("ensemble:pt", "集成 · PyTorch"),
           ("ensemble:openvino", "集成 · OpenVINO FP32"), ("ensemble_int8:openvino", "集成 · OpenVINO INT8")]
DEV_COLORS = [VIOLET, AQUA, YELLOW]
SEGS = [("读图", MUTE), ("模型A", BLUE), ("裁剪与模型B", ORANGE)]


def load_runs(specs: list[str]) -> list[dict]:
    """按设备合并：{名称, 类型, 机器信息, 方案 → 结果}。"""
    devs: dict[str, dict] = {}
    for spec in specs:
        name, kind, path = spec.split("|")
        d = json.loads((ROOT / path).read_text(encoding="utf-8"))
        dev = devs.setdefault(name, {"名称": name, "类型": kind, "机器": d["机器"], "方案": {}, "文件": []})
        dev["文件"].append(path)
        for r in d["结果"]:
            if "错误" not in r and r["方案"] not in dev["方案"]:
                dev["方案"][r["方案"]] = r | {"来源": Path(path).name}
    return list(devs.values())


def image_mp(images: Path) -> dict[str, float]:
    out = {}
    for p in images.iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            with Image.open(p) as im:
                out[p.name] = im.size[0] * im.size[1] / 1e6
    return out


def table(devs: list[dict], micro: dict | None) -> tuple[str, list[dict]]:
    rows = []
    for dev in devs:
        for cfg, lab in CONFIGS:
            r = dev["方案"].get(cfg)
            if r is None:
                continue
            seg = r["分段均值_ms"]
            c = r.get("与参考结果比对")
            rows.append({"设备": dev["名称"], "方案": lab, "配置": cfg, "读图": seg["读图"], "模型A": seg["模型A"],
                         "裁剪与模型B": seg["裁剪与模型B"], "网络推理": seg.get("网络推理"), "合计": r["每张_ms"]["均值"],
                         "中位数": r["每张_ms"]["中位数"], "接口口径": r["接口口径_每张_ms"], "平均车数": r["平均车数"],
                         "与参考一致": f"{c['一致张数']}/{c['比对张数']}" if c and dev["名称"] != "Apple M4" else None, "来源": r["来源"]})
    lines = ["# 测速对比", "", "验证集 66 张，模型 A 阈值 0.25，预热后逐张计时，单位毫秒 / 张。「网络推理」是 Ultralytics 自己计的两个网络的推理时间之和"
             "（不含前后处理），只有补测的文件里有。「与参考一致」是和 Apple M4 上同一方案的输出逐张比对。", "",
             "## 机器", "", "| 设备 | 类型 | CPU | 系统 | 线程 | 内存 GB | PyTorch | OpenVINO | 结果文件 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for dev in devs:
        m = dev["机器"]
        cpu = m["CPU"] + (f"（GPU {m['GPU']}，CUDA {m['CUDA']}）" if m.get("GPU") else "")
        lines.append(f"| {dev['名称']} | {dev['类型']} | {cpu} | {m['系统']} | {m['逻辑核数']} | {m['内存_GB']} | {m['torch']} | "
                     f"{(m['openvino'] or '—').split('-')[0]} | {'、'.join(Path(f).name for f in dev['文件'])} |")
    lines += ["", "## 速度", "", "| 设备 | 方案 | 读图 | 模型 A | 裁剪 + 模型 B | 网络推理 A+B | 每张合计 | 中位数 | 接口口径 | 平均车数 | 与 M4 一致 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['设备']} | {r['方案']} | {r['读图']} | {r['模型A']} | {r['裁剪与模型B']} | {r['网络推理'] or '—'} | "
                     f"{r['合计']} | {r['中位数']} | {r['接口口径']} | {r['平均车数']} | {r['与参考一致'] or '—'} |")
    if micro:
        lines += ["", "## GPU 只测网络前向（模型 A，640×640）", "", "| 设置 | 每次前向 ms | 每张 ms |", "| --- | --- | --- |"]
        for k, v in micro.items():
            if isinstance(v, dict):
                lines.append(f"| {k} | {v['每次前向_ms']} | {v['每张_ms']} |")
        lines += ["", f"batch 1 时 GPU 实际计算 {micro['FP32_batch1_GPU实际计算_ms']} ms / 次，一次前向发射 "
                  f"{micro['每次前向的kernel发射次数']:.0f} 个 kernel。"]
    return "\n".join(lines) + "\n", rows


def figure(devs: list[dict], rows: list[dict], mp: dict[str, float], micro: dict | None) -> None:
    fig = plt.figure(figsize=(12, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], width_ratios=[1.15, 1])
    col = {d["名称"]: c for d, c in zip(devs, DEV_COLORS)}

    # (a) 每个方案、每台设备的耗时分解
    ax = fig.add_subplot(gs[0, :])
    y, ticks, labs, groups = 0.3, [], [], []
    for cfg, lab in CONFIGS:
        rs = [r for r in rows if r["配置"] == cfg]
        if not rs:
            continue
        y0 = y
        for r in rs:
            left = 0.0
            for k, c in SEGS:
                ax.barh(y, r[k], left=left, color=c, height=0.72, edgecolor="white", linewidth=1.2,
                        label=k.replace("与", " + ").replace("A", " A").replace("B", " B") if not ticks else None)
                left += r[k]
            ax.text(left + 6, y, f"{r['合计']:.0f}", va="center", fontsize=8.5, color=INK)
            ax.plot([-6], [y], "s", ms=6, color=col[r["设备"]], clip_on=False)
            ticks.append(y)
            labs.append(r["设备"])
            y += 1
        groups.append((y0, y - 1, lab))
        y += 1.0
    ax.set_yticks(ticks, labs, fontsize=8.5)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.invert_yaxis()
    xmax = max(r["合计"] for r in rows) * 1.12
    ax.set_xlim(0, xmax)
    for y0, _, lab in groups:
        ax.text(2, y0 - 0.62, lab, ha="left", va="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_xlabel("每张图平均耗时（ms），数字为合计")
    grid(ax, "x")
    ax.legend(loc="lower right", ncol=3, bbox_to_anchor=(1, -0.16))
    ax.set_title("(a) 各方案在三台机器上的耗时分解（RTX 4090 只有 PyTorch；它的「读图」和前后处理在主机 CPU 鲲鹏 920 上）")

    # (b) 读图耗时 vs 图片像素数：每张图取该设备所有方案的平均
    ax = fig.add_subplot(gs[1, 0])
    for dev in devs:
        per = {}
        for r in dev["方案"].values():
            for x in r["逐张"]:
                per.setdefault(x["图"], []).append(x["读图"])
        names = sorted(per)
        xs = np.array([mp[n] for n in names])
        ys = np.array([st.mean(per[n]) for n in names])
        big = xs >= 10
        ax.scatter(xs, ys, s=18, color=col[dev["名称"]], alpha=0.75, linewidths=0,
                   label=f"{dev['名称']}（≥ 1000 万像素的图平均 {ys[big].mean():.0f} ms）")
    ax.set_xlabel("图片像素数（百万）")
    ax.set_ylabel("读图耗时（ms）")
    ax.set_xlim(0, 26)
    grid(ax)
    ax.legend(loc="upper left")
    ax.set_title("(b) 读图（解码 + 按 EXIF 转正），每张图取各方案的平均")

    # (c) 模型 A 一段（前处理 + 推理 + 后处理，每张图跑一次，与车数无关）
    ax = fig.add_subplot(gs[1, 1])
    backs = [("final:pt", "PyTorch"), ("final:openvino", "OpenVINO FP32"), ("final_int8:openvino", "OpenVINO INT8")]
    w = 0.26
    for i, dev in enumerate(devs):
        for j, (cfg, _) in enumerate(backs):
            r = dev["方案"].get(cfg)
            if r is None:
                continue
            v = r["分段均值_ms"]["模型A"]
            x = j + (i - 1) * w
            ax.bar(x, v, w * 0.92, color=col[dev["名称"]], label=dev["名称"] if j == 0 else None)
            ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, color=INK)
            if micro and dev["类型"] == "GPU" and cfg == "final:pt":
                g = micro["FP32_batch1_GPU实际计算_ms"]
                ax.bar(x, g, w * 0.92, color="white", hatch="////", edgecolor=col[dev["名称"]], linewidth=0)
                ax.text(x, g + 1.5, f"GPU 实际计算 {g:.1f} ms", rotation=90, ha="center", va="bottom", fontsize=8,
                        color=INK)
    ax.set_xticks(range(len(backs)), [b for _, b in backs])
    ax.set_ylabel("模型 A 一段耗时（ms / 张）")
    ax.set_ylim(0, 45)
    grid(ax, "y")
    ax.legend(loc="upper right")
    ax.set_title("(c) 模型 A 一段（含前后处理，与车数无关）")
    save(fig, "速度对比")


def main() -> None:
    ap = argparse.ArgumentParser(description="多台机器的测速对比")
    ap.add_argument("--run", action="append", required=True, help="设备名|CPU 或 GPU|bench 结果 json")
    ap.add_argument("--gpu-micro", help="src/gpu_micro.py 的输出")
    ap.add_argument("--images", default="data/own/images/val")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    setup()
    devs = load_runs(a.run)
    micro = json.loads((ROOT / a.gpu_micro).read_text(encoding="utf-8")) if a.gpu_micro else None
    md, rows = table(devs, micro)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "对比.md").write_text(md, encoding="utf-8")
    (out / "对比.json").write_text(json.dumps({"设备": [{k: v for k, v in d.items() if k != "方案"} for d in devs],
                                              "速度": rows, "GPU前向": micro}, ensure_ascii=False, indent=1), encoding="utf-8")
    figure(devs, rows, image_mp(ROOT / a.images), micro)
    print(md)
    print("→", out.relative_to(ROOT), "和", (OUT / "速度对比.svg").relative_to(ROOT))


if __name__ == "__main__":
    main()
