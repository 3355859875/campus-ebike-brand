"""为报告补算画图用的数据（本机 CPU），输出到 --out 目录（旧目录不覆盖）。

  ~/.local/bin/uv run python src/report_data.py --out 结果/方法一/报告图数据_20261208

val_<训练名>.json   该训练的 best.pt 在 val 上重新评估：整体 P/R/mAP、每类 AP、PR / F1 / P / R 曲线（降采样到 101 点）
                    （训练机 GPU 上评估过一次，数字以那次为准；这里在 CPU 上重算是为了拿到曲线和每类 AP，差别在千分位）
车辆_模型B.json     用真值车框裁的 val 129 辆车，最终模型 B 检出的特征、投票结果、车框大小
速度_逐张.json      val 66 张，整条流水线（模型 A 阈值 0.25）逐张计时，预热 3 次
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_vote import vote  # noqa: E402
from pipeline import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS_A = ["yolo26n_e150_20261208", "yolo26s_e150_20261208"]
RUNS_B = ["brandB_yolo26n_e150_20261208", "brandB_yolo26n_aug_v1", "brandB_yolo26m_aug_v1", "brandB_yolo26n_aug_v1_noflip"]
FINAL_B = "brandB_yolo26n_aug_v1"


def val_run(run: str, data: Path, tmp: Path) -> dict:
    m = YOLO(str(ROOT / "结果" / f"训练/训练_{run}" / "weights" / "best.pt"))
    r = m.val(data=str(data), imgsz=640, batch=16, device="cpu", plots=False, verbose=False,
              project=str(tmp), name=run, exist_ok=True)
    idx = np.linspace(0, 999, 101).astype(int)
    curves = {}
    for x, y, xl, yl in r.curves_results:
        y = np.asarray(y)
        curves[f"{yl}-{xl}"] = {"x": np.asarray(x)[idx].round(4).tolist(),
                                "每类": y[:, idx].round(4).tolist(), "平均": y.mean(0)[idx].round(4).tolist()}
    names = r.names
    cls = r.box.ap_class_index.tolist()
    nt = r.nt_per_class.tolist() if hasattr(r, "nt_per_class") else None
    return {"训练": run, "P": round(float(r.box.mp), 4), "R": round(float(r.box.mr), 4),
            "mAP50": round(float(r.box.map50), 4), "mAP50-95": round(float(r.box.map), 4),
            "每类": {names[c]: {"AP50": round(float(r.box.ap50[i]), 4), "AP50-95": round(float(r.box.ap[i]), 4),
                               "P": round(float(r.box.p[i]), 4), "R": round(float(r.box.r[i]), 4),
                               "val框数": int(nt[c]) if nt else None} for i, c in enumerate(cls)},
            "曲线": curves}


def vehicles(out: Path) -> None:
    ann = json.loads((ROOT / "data/own_brand" / "标注.json").read_text())["crops"]
    m = YOLO(str(ROOT / "结果" / f"训练/训练_{FINAL_B}" / "weights" / "best.pt"))
    rows = []
    for p in sorted((ROOT / "data/own_brand" / "crops" / "val").glob("*.jpg")):
        res = m.predict(str(p), imgsz=640, conf=0.10, device="cpu", verbose=False)[0]
        names = [res.names[int(c)] for c in res.boxes.cls]
        conf = res.boxes.conf.tolist()
        v = vote(names, conf)
        with Image.open(p) as im:
            w, h = im.size
        rows.append({"车": p.stem, "真": ann[p.stem]["brand"], "判": v["brand"], "品牌分数": v["scores"],
                     "检出": [{"f": n, "conf": round(c, 4), "box": [round(x, 1) for x in b]}
                              for n, c, b in zip(names, conf, res.boxes.xyxy.tolist())],
                     "标注特征数": len(ann[p.stem]["features"]), "裁剪图宽高": [w, h]})
    (out / "车辆_模型B.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


def speed(out: Path) -> None:
    pipe = Pipeline(ROOT / "weights" / "final", device="cpu")
    imgs = sorted((ROOT / "data" / "own" / "images" / "val").glob("*.jpg"))
    for p in imgs[:3]:
        pipe(p)
    rows = []
    for p in imgs:
        t = {}
        pipe(p, det_conf=0.25, timing=t)
        rows.append({"图": p.name, **{k: (round(v * 1000, 2) if k != "车数" else v) for k, v in t.items()}})
    (out / "速度_逐张.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} 已存在，不覆盖")
    out.mkdir(parents=True)
    tmp = out / "_ultralytics_val"
    t0 = time.time()
    for run in RUNS_A:
        (out / f"val_{run}.json").write_text(json.dumps(val_run(run, ROOT / "data" / "own" / "data.yaml", tmp), ensure_ascii=False))
    for run in RUNS_B:
        (out / f"val_{run}.json").write_text(json.dumps(val_run(run, ROOT / "data/own_brand" / "yolo" / "data.yaml", tmp),
                                                        ensure_ascii=False))
    vehicles(out)
    speed(out)
    for f in sorted(tmp.rglob("*"), reverse=True):  # Ultralytics val 的空输出目录
        f.unlink() if f.is_file() else f.rmdir()
    tmp.rmdir()
    print(f"→ {out.relative_to(ROOT)}（{time.time() - t0:.0f} s）")


if __name__ == "__main__":
    main()
