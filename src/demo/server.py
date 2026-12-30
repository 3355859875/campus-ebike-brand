"""展示 Demo：上传一张照片，跑两段式流水线，把模型 A、裁剪、模型 B、投票每一步的结果都返回给网页。

只服务本机。用法（在作业根目录）：
  ~/.local/bin/uv run python src/demo/server.py            # 浏览器打开 http://127.0.0.1:8770
  ~/.local/bin/uv run python src/demo/server.py --port 9000 --host 0.0.0.0   # 给同一局域网的人看

模型方案：weights/ 下每个含 detect* 和 brand* 的子目录都是一套（final = 单模型；ensemble = 多种子集成），
网页里可以切换。
"""

import argparse
import base64
import io
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brand_vote import brand_of, vote  # noqa: E402
from occlusion_heatmap import heatmap  # noqa: E402
from pipeline import Pipeline, crop_vehicle, crop_window  # noqa: E402
from pipeline_whole import WholePipeline, open_pipeline, square_crop  # noqa: E402
from sysinfo import cpu_name  # noqa: E402

MAX_BYTES = 25 * 1024 * 1024
SHOW_FEAT = 0.10          # 置信度 ≥ 这个的特征都显示出来（低于投票阈值的灰掉）
DISPLAY_SIDE = 1600       # 返回给网页的大图长边
CROP_SIDE = 520           # 返回给网页的裁剪图长边
SAMPLES = ["ebike_0018", "ebike_0026", "ebike_0002", "ebike_0455", "ebike_0462", "ebike_0466", "ebike_0191", "ebike_0452"]   # 方法二训练没用过的
MODEL_NAMES = {"v3.0_int8": "方法二 · INT8", "v3.0": "方法二", "whole_int8": "方法二 v2.0 · INT8", "whole": "方法二 v2.0", "final": "方法一 · 单模型", "ensemble": "方法一 · 4 种子集成",
               "final_int8": "方法一 · INT8", "ensemble_int8": "方法一 · 集成 INT8"}
DEFAULT = "v3.0_int8"
BACKEND_NAMES = {"openvino": "OpenVINO", "onnx": "ONNX", "pt": "PyTorch"}

app = FastAPI(title="校园电瓶车品牌识别 Demo")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
_pipes: dict[tuple[str, str], Pipeline] = {}
_lock = threading.Lock()


def feature_table() -> dict:
    p = ROOT / "data/own_brand" / "特征表.json"
    if not p.exists():
        return {}
    return {f["id"]: {"desc": f["desc"], "kind": f["kind"]} for f in json.loads(p.read_text())["features"]}


FEATURES = feature_table()


def model_sets() -> dict[str, Path]:
    order = list(MODEL_NAMES)
    found = [d for d in (ROOT / "weights").iterdir() if d.is_dir() and any(d.glob("detect*")) and (any(d.glob("brand*")) or any(d.glob("cls*")))]
    found.sort(key=lambda d: (order.index(d.name) if d.name in order else len(order), d.name))
    return {d.name: d for d in found}


def get_pipe(name: str, backend: str = "auto") -> Pipeline:
    sets = model_sets()
    if name not in sets:
        raise HTTPException(404, f"没有模型方案 {name}")
    if (name, backend) not in _pipes:
        try:
            _pipes[(name, backend)] = open_pipeline(sets[name], device="cpu", backend=backend)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(400, f"{MODEL_NAMES.get(name, name)} 没有 {BACKEND_NAMES.get(backend, backend)} 格式的模型") from e
    return _pipes[(name, backend)]


def backend_of(p: Path) -> str:
    return "openvino" if p.name.endswith("_openvino_model") else "onnx" if p.suffix == ".onnx" else "pt"


def to_data_url(bgr: np.ndarray, side: int, quality: int = 85) -> tuple[str, float, int, int]:
    im = Image.fromarray(bgr[:, :, ::-1])
    s = min(1.0, side / max(im.size))
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), s, im.width, im.height


def r1(v):
    return [round(float(x), 1) for x in v]


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/models")
def models():
    out = []
    for name, d in model_sets().items():
        backends, second = [], "cls" if any(d.glob("cls*")) else "brand"
        for b in BACKEND_NAMES:
            try:
                Pipeline._find(d, "detect", b), Pipeline._find(d, second, b)
                backends.append(b)
            except FileNotFoundError:
                pass
        out.append({"id": name, "name": MODEL_NAMES.get(name, name), "detect": len(Pipeline._find(d, "detect")),
                    "brand": len(Pipeline._find(d, second)), "whole": second == "cls", "backends": backends})
    return out


@app.get("/api/samples")
def samples():
    return [n for n in SAMPLES if (ROOT / "data" / "own" / "images" / "val" / f"{n}.jpg").exists()]


@app.get("/api/samples/{name}")
def sample(name: str, size: int = 0):
    if name not in SAMPLES:
        raise HTTPException(404)
    p = ROOT / "data" / "own" / "images" / "val" / f"{name}.jpg"
    if not size:
        return FileResponse(p, media_type="image/jpeg")
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.post("/api/predict")
def predict(file: UploadFile = File(...), model: str = Form(DEFAULT), backend: str = Form("auto"),
            det_conf: float = Form(0.25), vote_conf: float = Form(0.25)):
    det_conf = min(max(det_conf, 0.05), 0.95)
    vote_conf = min(max(vote_conf, SHOW_FEAT), 0.95)
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "图片超过 25 MB")
    t0 = time.perf_counter()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            img = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "读不出这张图片（支持 jpg、png、bmp、webp、tif；iPhone 的 HEIC 请先转成 jpg）")
    H, W = img.shape[:2]
    with _lock:
        pipe = get_pipe(model, backend)
        t1 = time.perf_counter()
        det = {}
        boxes, confs = pipe.detect(img, det_conf, details=det)
        order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])   # 车从左到右编号
        boxes, confs = [boxes[i] for i in order], [confs[i] for i in order]
        det["检出模型数"] = [det["检出模型数"][i] for i in order]
        t2 = time.perf_counter()
        whole = isinstance(pipe, WholePipeline)
        if whole:      # 方法二：整车裁剪成正方形，直接给出 12 类概率
            full = Image.fromarray(img[:, :, ::-1])
            sq = [square_crop(full, (b[0] / W, b[1] / H, b[2] / W, b[3] / H)) for b in boxes]
            ok = [i for i, q in enumerate(sq) if q is not None]
            boxes, confs, sq = [boxes[i] for i in ok], [confs[i] for i in ok], [sq[i] for i in ok]
            det["检出模型数"] = [det["检出模型数"][i] for i in ok]
        crops = [crop_vehicle(img, b) for b in boxes]
        t3 = time.perf_counter()
        probs = pipe.classify(sq) if whole else [None] * len(crops)
        feats = [[] for _ in crops] if whole else pipe.features(crops, conf=SHOW_FEAT)
        t4 = time.perf_counter()
    disp, s, dw, dh = to_data_url(img, DISPLAY_SIDE)
    vehicles = []
    for i, (b, c, crop, fs, pr) in enumerate(zip(boxes, confs, crops, feats, probs)):
        top = max(pr, key=pr.get) if whole else None
        v = {"brand": top, "conf": c * pr[top], "scores": pr} if whole else vote([x["f"] for x in fs], [x["conf"] for x in fs], det_conf=c, conf_min=vote_conf)
        curl, cs, cw, ch = to_data_url(crop, CROP_SIDE)
        total = sum(v["scores"].values())
        vehicles.append({
            "id": i + 1, "box": r1(np.array(b) * s), "det_conf": round(c, 4),
            "n_models": det["检出模型数"][i], "crop_box": r1(np.array(crop_window(img.shape, b)) * s),
            "crop": {"data": curl, "w": cw, "h": ch, "src_w": crop.shape[1], "src_h": crop.shape[0]},
            "features": [{"f": x["f"], "brand": brand_of(x["f"]), "conf": round(x["conf"], 4),
                          "box": r1(np.array(x["box"]) * cs), "used": x["conf"] >= vote_conf,
                          "n_models": x.get("模型数", 1), **FEATURES.get(x["f"], {"desc": "", "kind": ""})}
                         for x in sorted(fs, key=lambda x: -x["conf"])],
            "scores": {k: round(v_, 4) for k, v_ in sorted(v["scores"].items(), key=lambda t: -t[1])},
            "share": round(max(v["scores"].values()) / total, 4) if total else None,
            "brand": v["brand"], "score": round(v["conf"], 4),
        })
    t5 = time.perf_counter()
    per_model = [{"boxes": [r1(np.array(b) * s) for b, c in zip(m["boxes"], m["confs"]) if c >= min(det_conf, 0.05)],
                  "confs": [round(c, 4) for c in m["confs"] if c >= min(det_conf, 0.05)]} for m in det["各模型"]]
    nd, nb = pipe.ensemble_size
    return {
        "image": {"data": disp, "w": dw, "h": dh, "src_w": W, "src_h": H},
        "model": {"id": model, "whole": whole, "name": MODEL_NAMES.get(model, model), "detect": nd, "brand": nb,
                  "backend": BACKEND_NAMES[backend_of(pipe.model_files["detect"][0])], "device": cpu_name()},
        "params": {"det_conf": det_conf, "vote_conf": vote_conf},
        "timing_ms": {"读图": round((t1 - t0) * 1000, 1), "模型A": round((t2 - t1) * 1000, 1),
                      "裁剪": round((t3 - t2) * 1000, 1), "模型B": round((t4 - t3) * 1000, 1),
                      "投票与编码": round((t5 - t4) * 1000, 1), "合计": round((t5 - t0) * 1000, 1)},
        "detect_per_model": per_model,
        "vehicles": vehicles,
        "summary": dict(Counter(v["brand"] for v in vehicles).most_common()),
    }


@app.post("/api/heatmap")
def look(file: UploadFile = File(...), model: str = Form(...), brand: str = Form(...), backend: str = Form("auto")):
    """方法二：依次挡住这辆车的每个位置，看 brand 的概率掉多少，返回叠好颜色的图。"""
    im = Image.open(io.BytesIO(file.file.read(MAX_BYTES))).convert("RGB")
    with _lock:
        pipe = get_pipe(model, backend)
        if not isinstance(pipe, WholePipeline):
            raise HTTPException(400, "只有方法二能看热力图")
        ids = {n: i for i, n in pipe.classifiers[0].names.items()}
        if brand not in ids:
            raise HTTPException(400, f"没有类别 {brand}")
        p, drop, m = heatmap(pipe.classifiers, im, ids[brand], steps=14, device="cpu", batch=1)
    g = np.asarray(im.convert("L").convert("RGB")).astype(float)
    al = (m ** 1.2 * 0.75)[..., None]
    out = (g * (1 - al) + np.array([215, 38, 61]) * al).astype("uint8")
    return {"data": to_data_url(out[:, :, ::-1], CROP_SIDE)[0], "prob": round(float(p), 4), "drop": round(float(drop), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    pipe = get_pipe(DEFAULT)   # 先把默认模型加载好、空跑一次，第一次识别不用等
    pipe(ROOT / "data" / "own" / "images" / "val" / f"{SAMPLES[0]}.jpg")
    print(f"Demo：http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
