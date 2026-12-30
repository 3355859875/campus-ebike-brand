"""方法二的优化一步一步加上去，每一步各省多少毫秒。

  python src/bench_steps.py [--out results] [--limit 66]        # 测速包里由 run_bench 自动运行

每张图把所有版本轮流跑一遍（次序逐张轮换），机器发热降频时各版本受的影响相同，差值才可信。
版本：PyTorch 原样 → 换 OpenVINO → 大图按需解码 → 直接调 OpenVINO、预处理共用 → 三个模型同时算 → INT8。
同时记录每个版本和最终 FP32 版的输出是否一致（车数、品牌相同，框 IoU ≥ 0.9）。
另外单独测每个网络（FP32 / INT8），记下 OpenVINO 给每层选了哪种计算实现（例如 avx2_vnni 就是 INT8 专用指令）和各段耗时。
输出 steps_<CPU>_<时间>.json 和同名 .md。
"""
import argparse
import json
import re
import statistics as st
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from bench import compare
from pipeline import IMG_EXTS, Pipeline
from pipeline_whole import CLS_SIZE, FastClassifiers, WholePipeline
from sysinfo import hardware, info

ROOT = Path(__file__).resolve().parents[1]
KIT = (ROOT / "models/whole").exists()          # 在测速包里
FP32, INT8 = (ROOT / "models/whole", ROOT / "models/whole_int8") if KIT else (ROOT / "weights/v3.0", ROOT / "weights/v3.0_int8")
IMAGES = ROOT / ("images" if KIT else "data/own/images/val")


class Serial(FastClassifiers):
    """预处理共用，但几个模型一个接一个算。"""

    def __call__(self, crop):
        x = np.asarray(crop.resize((CLS_SIZE, CLS_SIZE), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        acc = {}
        for q, names in zip(self.reqs, self.names):
            q.infer([x], share_inputs=True)
            for n, p in zip(names, q.get_output_tensor(0).data[0].tolist()):
                acc[n] = acc.get(n, 0.0) + p / len(self.reqs)
        return acc


def build(d, backend, side, mode):
    if mode == "method1":
        return Pipeline(d, device="cpu", backend=backend)
    p = WholePipeline(d, device="cpu", backend=backend)
    p.read_side = side
    if mode == "ultralytics":
        p.fast = None
        _ = p.classifiers
    elif mode == "serial":
        p.fast = Serial(p.model_files["cls"])
    return p


STEPS = [("PyTorch 原样", FP32, "pt", 0, "ultralytics"), ("换成 OpenVINO", FP32, "openvino", 0, "ultralytics"),
         ("大图按需解码", FP32, "openvino", 1280, "ultralytics"), ("直接调用", FP32, "openvino", 1280, "serial"),
         ("三个同时算", FP32, "openvino", 1280, "async"), ("INT8", INT8, "openvino", 1280, "async")]


def networks(repeat=60):
    """单独测每个网络：耗时（不开逐层统计）、每种计算实现占的时间、品牌模型每一段占的时间。"""
    import openvino as ov
    core, out = ov.Core(), []
    for prec, d in (("FP32", FP32), ("INT8", INT8)):
        for name in ("detect", "cls-s0"):
            xml = str(next((d / f"{name}_openvino_model").glob("*.xml")))
            x = np.random.default_rng(0).random((1, 3, *[640 if name == "detect" else CLS_SIZE] * 2), np.float32)
            ms = []
            q = core.compile_model(xml, "CPU", {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()
            for _ in range(repeat):
                t = time.perf_counter()
                q.infer([x])
                ms.append((time.perf_counter() - t) * 1000)
            q = core.compile_model(xml, "CPU", {"PERFORMANCE_HINT": "LATENCY", "PERF_COUNT": True}).create_infer_request()
            kind, stage, n = defaultdict(float), defaultdict(float), 20
            for k in range(n + 5):
                q.infer([x])
                for p in q.get_profiling_info() if k >= 5 else []:
                    v = p.real_time.total_seconds() * 1000 / n
                    if v:
                        kind[f"{p.node_type} {p.exec_type}"] += v
                        m = re.search(r"model\.(\d+)", p.node_name)
                        stage[m[1] if m else "其他"] += v
            out.append({"网络": name, "精度": prec, "输入": x.shape[2], "中位数_ms": round(st.median(ms[10:]), 2),
                        "计算实现_ms": {k: round(v, 3) for k, v in sorted(kind.items(), key=lambda z: -z[1]) if v > 0.01},
                        "各段_ms": {k: round(v, 3) for k, v in stage.items()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--more", action="store_true", help="再加上方法一（FP32 / INT8）和 INT8 读满原图，放在同一轮里比")
    a = ap.parse_args()
    if a.more:
        old = [ROOT / ("models" if KIT else "weights") / n for n in ("final", "final_int8")]
        STEPS.extend([("方法一 FP32", old[0], "openvino", None, "method1"), ("方法一 INT8", old[1], "openvino", None, "method1"),
                      ("INT8 读满原图", INT8, "openvino", 0, "async")])
    imgs = sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in IMG_EXTS)
    imgs = imgs[:a.limit] if a.limit else imgs
    si = info() | {"硬件": hardware()}
    print("\n逐步优化拆分：六个版本轮流跑，大约一两分钟，请不要关窗口 ……", flush=True)
    nets = networks()
    pipes = [build(*s[1:]) for s in STEPS]
    for p in imgs[:3]:
        for q in pipes:
            q(p)
    rows, preds = [[] for _ in STEPS], [{} for _ in STEPS]
    for k, p in enumerate(imgs):
        with Image.open(p) as im:
            side = min(im.size)
        for j in range(len(STEPS)):
            i = (j + k) % len(STEPS)
            t = {}
            preds[i][p.name] = pipes[i](p, timing=t)
            rows[i].append({x: round(v * 1000, 2) if x != "车数" else v for x, v in t.items()} | {"图": p.name, "短边": side})
    res, md = [], [f"# 逐步优化拆分：{si['CPU']}", "", f"- {si['系统']}；OpenVINO {si['openvino']}，PyTorch {si['torch']}；{len(imgs)} 张图，每张图六个版本轮流跑", "",
                   "| 版本（逐步叠加） | 读图 | 找车 | 裁剪+认品牌 | 合计 ms | 与 FP32 最终版一致 |", "| --- | --- | --- | --- | --- | --- |"]
    for s, r, d in zip(STEPS, rows, preds):
        m = {k: round(st.mean(x[k] for x in r), 1) for k in ("读图", "模型A", "裁剪与模型B", "合计")}
        c = compare(d, preds[4])
        res.append({"版本": s[0], "均值_ms": m, "一致": f"{c['一致张数']}/{c['比对张数']}", "逐张": r})
        md.append("| " + " | ".join([s[0], *map(str, m.values()), res[-1]["一致"]]) + " |")
    md += ["", "| 单个网络 | 精度 | 输入 | 中位数 ms | 最耗时的计算实现 |", "| --- | --- | --- | --- | --- |"]
    md += [f"| {n['网络']} | {n['精度']} | {n['输入']} | {n['中位数_ms']} | " + "；".join(f"{k} {v:.1f}" for k, v in list(n["计算实现_ms"].items())[:3]) + " |" for n in nets]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"steps_{re.sub(r'[^A-Za-z0-9.-]+', '_', si['CPU']).strip('_')[:40]}_{datetime.now():%Y%m%d_%H%M%S}"
    f.with_name(f.name + ".json").write_text(json.dumps({"机器": si, "图片数": len(imgs), "步骤": res, "单个网络": nets}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    f.with_name(f.name + ".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md) + f"\n\n结果已保存：{f}.json / .md")


if __name__ == "__main__":
    main()
