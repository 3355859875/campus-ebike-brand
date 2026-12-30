"""CPU 测速：对一组图片跑整条流水线，逐张计时，比较不同模型方案和推理后端；顺便和参考结果比对，确认换机器后输出没变。

  python src/bench.py                                  # 默认：所有找得到的方案
  python src/bench.py --configs final:openvino final_int8:openvino --limit 20
  python src/bench.py --threads 6                      # 限制 OpenVINO 线程数（默认用满）
  python src/bench.py --device cuda:0 --configs final:pt ensemble:pt   # 在 GPU 上测（只有 PyTorch 后端）

方案写成 <模型目录名>:<后端>，模型目录在 --models 下（默认 models/，在项目里是 weights/）。
后端：openvino / pt（PyTorch）/ onnx。
每个方案：先预热 --warmup 张，再对每张图计时（读图、模型 A、裁剪 + 模型 B、合计），模型 A 阈值 0.25（和接口默认一致）。
另外整体跑一遍接口（读图 + 推理 + 写 xml）计总时间，这是课程测速最接近的口径。
--ref 目录里如果有 <方案>.json（参考机器上的输出），会逐张比对车框和品牌是否一致。

输出到 --out（默认 results/）：bench_<CPU>_<时间>.json（全部明细）和同名 .md（汇总表），终端也打印汇总表。
"""

import argparse
import json
import os
import re
import statistics as st
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline import IMG_EXTS, Pipeline  # noqa: E402
from pipeline_whole import open_pipeline  # noqa: E402
from sysinfo import hardware, info  # noqa: E402

DEFAULT_CONFIGS = ["whole_int8:openvino", "whole:openvino", "whole:pt", "final_int8:openvino", "final:openvino"]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def compare(pred: dict, ref: dict) -> dict:
    """逐张比较：车数相同、每辆车都能在参考里找到 IoU ≥ 0.9 且品牌相同的框，算这张一致。"""
    same, diff = 0, []
    for name, objs in pred.items():
        r = ref.get(name)
        if r is None:
            continue
        ok = len(objs) == len(r) and all(any(_iou(o["box"], x["box"]) >= 0.9 and o["brand"] == x["brand"] for x in r) for o in objs)
        same += ok
        if not ok:
            diff.append(name)
    n = len([k for k in pred if k in ref])
    return {"比对张数": n, "一致张数": same, "不一致的图": diff[:20]}


def run_config(cfg: str, models: Path, imgs: list[Path], warmup: int, det_conf: float,
               device: str = "cpu", full_read: bool = False) -> tuple[dict, dict]:
    name, backend = cfg.split(":")
    t_load = time.perf_counter()
    pipe = open_pipeline(models / name, device=device, backend=backend)
    if full_read:
        pipe.read_side = 0
    fast = getattr(pipe, "fast", None)      # 方法二的 OpenVINO 直接调用，自己计时
    second = [] if fast else pipe.classifiers if hasattr(pipe, "fast") else pipe.brands   # 第二段：方法二是整车分类，方法一是找车标
    t_load = time.perf_counter() - t_load
    # 记下 Ultralytics 自己计的「网络推理」时间（GPU 上它会先同步再计时），用来把纯网络和前后处理分开
    net = {"ms": 0.0}
    for m in pipe.detectors + second:
        def predict(*args, _orig=m.predict, **kw):
            res = _orig(*args, **kw)
            net["ms"] += sum(r.speed["inference"] for r in res)
            return res
        m.predict = predict
    for p in imgs[:warmup]:
        pipe(p, det_conf=det_conf)
    rows, preds = [], {}
    for p in imgs:
        t = {}
        net["ms"] = 0.0
        if fast:
            fast.ms = 0.0
        preds[p.name] = pipe(p, det_conf=det_conf, timing=t)
        rows.append({k: (round(v * 1000, 2) if k != "车数" else v) for k, v in t.items()}
                    | {"网络推理": round(net["ms"] + (fast.ms if fast else 0), 2), "图": p.name})
    # 接口口径：读图 + 推理 + 写 xml，整体计时（和 predict.py 一样）
    from predict import run_file, write_voc
    with tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter()
        for p in imgs:
            objs, w, h = run_file(pipe, p, det_conf)
            write_voc(Path(td) / f"{p.stem}.xml", p, w, h, objs)
        api_ms = (time.perf_counter() - t0) / len(imgs) * 1000
    tot = [r["合计"] for r in rows]
    summary = {
        "方案": cfg, "模型数（A/B）": "{}/{}".format(*pipe.ensemble_size),
        "模型文件": {k: [p.name for p in v] for k, v in pipe.model_files.items()},
        "加载_s": round(t_load, 2), "图片数": len(imgs), "平均车数": round(st.mean(r["车数"] for r in rows), 2),
        "每张_ms": {"均值": round(st.mean(tot), 1), "中位数": round(st.median(tot), 1), "P90": round(pct(tot, 90), 1),
                   "最小": round(min(tot), 1), "最大": round(max(tot), 1)},
        "分段均值_ms": {k: round(st.mean(r[k] for r in rows), 1) for k in ("读图", "模型A", "裁剪与模型B", "网络推理")},
        "接口口径_每张_ms": round(api_ms, 1), "吞吐_张每秒": round(1000 / api_ms, 2),
    }
    return summary | {"逐张": rows}, preds


def main() -> None:
    ap = argparse.ArgumentParser(description="电瓶车流水线 CPU 测速")
    ap.add_argument("--models", default=None, help="模型根目录（默认：存在 models/ 就用它，否则用 weights/）")
    ap.add_argument("--images", default=None, help="图片目录（默认：images/ 或 data/own/images/val）")
    ap.add_argument("--configs", nargs="*", default=None, help="方案列表，如 final:openvino；默认测所有找得到的")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张图（0 = 全部）")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.25, help="模型 A 阈值，默认和接口一致")
    ap.add_argument("--device", default="cpu", help="cpu（默认）或 cuda:0；GPU 只支持 pt 后端")
    ap.add_argument("--full-read", action="store_true", help="方法二也把原图解满（默认大图按 1/2 解码），对比读图耗时用")
    ap.add_argument("--threads", type=int, default=0, help="OpenVINO / PyTorch 线程数（0 = 默认，用满）")
    ap.add_argument("--ref", default=None, help="参考输出目录（默认 reference/，没有就不比对）")
    ap.add_argument("--save-ref", action="store_true", help="把这次的输出存成参考（在参考机器上用）")
    ap.add_argument("--out", default=None, help="结果目录（默认 results/）")
    a = ap.parse_args()

    root = HERE.parent
    models = Path(a.models) if a.models else (root / "models" if (root / "models").exists() else root / "weights")
    images = Path(a.images) if a.images else (root / "images" if (root / "images").exists() else root / "data" / "own" / "images" / "val")
    refdir = Path(a.ref) if a.ref else root / "reference"
    outdir = Path(a.out) if a.out else root / "results"
    if a.threads:
        os.environ["OMP_NUM_THREADS"] = str(a.threads)
        import torch
        torch.set_num_threads(a.threads)
        import openvino as ov
        import openvino.properties as props
        _compile = ov.Core.compile_model   # 让 Ultralytics 编译 OpenVINO 模型时带上线程数

        def compile_model(self, model, device_name=None, config=None, *args, **kw):
            config = dict(config or {})
            config[props.inference_num_threads()] = a.threads
            return _compile(self, model, device_name, config, *args, **kw)
        ov.Core.compile_model = compile_model

    imgs = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXTS)
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        sys.exit(f"{images} 里没有图片")
    configs = a.configs
    if not configs:
        configs = []
        for c in DEFAULT_CONFIGS:
            n, b = c.split(":")
            try:
                Pipeline._find(models / n, "detect", b), Pipeline._find(models / n, "cls" if any((models / n).glob("cls*")) else "brand", b)
                configs.append(c)
            except FileNotFoundError:
                pass
    sysi = info() | {"线程设置": a.threads or "默认", "推理设备": a.device, "硬件": hardware()}
    if a.device.startswith("cuda"):
        import torch
        sysi["GPU"] = torch.cuda.get_device_name(torch.device(a.device))
        sysi["CUDA"] = torch.version.cuda
    print(f"CPU：{sysi['CPU']}（{sysi['逻辑核数']} 线程），{sysi['系统']}；OpenVINO {sysi['openvino']}，PyTorch {sysi['torch']}")
    print("配置：" + "；".join(f"{k} {v}" for k, v in sysi["硬件"].items()))
    print(f"图片 {len(imgs)} 张（{images}），方案：{', '.join(configs)}\n")

    results = []
    for cfg in configs:
        print(f"→ {cfg} …", flush=True)
        try:
            r, preds = run_config(cfg, models, imgs, a.warmup, a.conf, a.device, a.full_read)
        except Exception as e:  # 一个方案失败不影响其他方案
            print(f"  失败：{e}")
            results.append({"方案": cfg, "错误": str(e)})
            continue
        safe = cfg.replace(":", "_")
        if a.save_ref:
            refdir.mkdir(parents=True, exist_ok=True)
            (refdir / f"{safe}.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
        elif (refdir / f"{safe}.json").exists():
            r["与参考结果比对"] = compare(preds, json.loads((refdir / f"{safe}.json").read_text(encoding="utf-8")))
        print(f"  每张 {r['每张_ms']['均值']} ms（中位数 {r['每张_ms']['中位数']}，P90 {r['每张_ms']['P90']}），"
              f"接口口径 {r['接口口径_每张_ms']} ms" + (f"，与参考一致 {r['与参考结果比对']['一致张数']}/{r['与参考结果比对']['比对张数']}"
                                                    if "与参考结果比对" in r else ""))
        results.append(r)

    outdir.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^\w.-]+", "_", sysi.get("GPU") or sysi["CPU"]).strip("_")[:40] or "cpu"
    stem = f"bench_{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    (outdir / f"{stem}.json").write_text(json.dumps({"机器": sysi, "设置": vars(a) | {"图片数": len(imgs)}, "结果": results},
                                                    ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    dev = f"{sysi['GPU']}（CUDA {sysi['CUDA']}，CPU {sysi['CPU']}）" if "GPU" in sysi else sysi["CPU"]
    lines = [f"# 测速：{dev}", "", f"- 系统：{sysi['系统']}；逻辑线程 {sysi['逻辑核数']}；内存 {sysi['内存_GB']} GB",
             "- 配置：" + "；".join(f"{k} {v}" for k, v in sysi["硬件"].items()),
             f"- Python {sysi['Python']}，OpenVINO {sysi['openvino']}，PyTorch {sysi['torch']}，Ultralytics {sysi['ultralytics']}",
             f"- 图片 {len(imgs)} 张，模型 A 阈值 {a.conf}，预热 {a.warmup} 张，线程 {sysi['线程设置']}", "",
             "| 方案 | 模型数 A/B | 每张均值 ms | 中位数 | P90 | 读图 | 模型 A | 裁剪+模型 B | 网络推理 A+B | 接口口径 ms | 张/秒 | 与参考一致 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        if "错误" in r:
            lines.append(f"| {r['方案']} | 失败：{r['错误'][:60]} |" + " |" * 10)
            continue
        c = r.get("与参考结果比对")
        agree = f"{c['一致张数']}/{c['比对张数']}" if c else "—"
        lines.append(f"| {r['方案']} | {r['模型数（A/B）']} | {r['每张_ms']['均值']} | {r['每张_ms']['中位数']} | {r['每张_ms']['P90']} | "
                     f"{r['分段均值_ms']['读图']} | {r['分段均值_ms']['模型A']} | {r['分段均值_ms']['裁剪与模型B']} | {r['分段均值_ms']['网络推理']} | "
                     f"{r['接口口径_每张_ms']} | {r['吞吐_张每秒']} | {agree} |")
    md = "\n".join(lines) + "\n"
    (outdir / f"{stem}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"结果已保存：{outdir / stem}.json / .md")


if __name__ == "__main__":
    main()
