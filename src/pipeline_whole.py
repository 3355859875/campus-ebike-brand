"""方法二：模型 A 框出每辆车 → 整车裁剪成正方形 → 品牌模型看整辆车，给出 12 个类别各自的概率。

    from pipeline_whole import open_pipeline
    pipe = open_pipeline("weights/whole")     # 目录里有 cls* 就用方法二，否则用方法一（pipeline.py）
    for obj in pipe(image_path): obj["box"], obj["brand"], obj["score"]

模型目录：detect.pt（或 detect-*.pt）和 cls.pt（或 cls-*.pt，多个种子时概率取平均），同样支持 OpenVINO / ONNX。
裁剪必须和训练时一致（src/build_merged.py 也用这里的 square_crop）：车框四周外扩 10%，等比缩到 512，灰边补成正方形。
输出分数 = 框置信度 × 品牌概率。
"""

import time
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

from pipeline import PAD, Pipeline

CROP, CLS_SIZE, GRAY = 512, 320, 114
READ_SIDE = 1280      # JPEG 按 1/2、1/4 解码，只要短边不小于它（整车图只要 512，用不上手机原图的全部像素）


def open_photo(path, side: int = READ_SIDE) -> tuple[Image.Image, int, int]:
    """读图并按 EXIF 转正，返回 (RGB 图, 原图宽, 原图高)。JPEG 够大时直接解码成一半或四分之一，省一大半读图时间；side=0 表示不缩。"""
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(0x0112, 1) >= 5:      # 旋转 90 度的
            w, h = h, w
        if side:
            im.draft("RGB", (side, side))         # 只对 JPEG 起作用
        return ImageOps.exif_transpose(im).convert("RGB"), w, h


def bgr_array(im: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def read_photo(path, side: int = READ_SIDE) -> tuple[np.ndarray, int, int]:
    """同 open_photo，但第一项是 BGR 数组。"""
    im, w, h = open_photo(path, side)
    return bgr_array(im), w, h


def square_crop(im: Image.Image, box, size: int = CROP) -> Image.Image | None:
    """box 是归一化的 x1 y1 x2 y2。框太小（不到 3 像素）返回 None。"""
    W, H = im.size
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    b = (max(0, x1 - PAD * w) * W, max(0, y1 - PAD * h) * H, min(1, x2 + PAD * w) * W, min(1, y2 + PAD * h) * H)
    if b[2] - b[0] < 3 or b[3] - b[1] < 3:
        return None
    c = im.crop(tuple(map(round, b)))
    s = size / max(c.size)
    c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.LANCZOS if s < 1 else Image.BICUBIC)
    q = Image.new("RGB", (size, size), (GRAY,) * 3)
    q.paste(c, ((size - c.width) // 2, (size - c.height) // 2))
    return q


class FastClassifiers:
    """直接调 OpenVINO 跑几个品牌模型：缩图、转数组只做一次，几个模型同时算。

    和 Ultralytics 的 predict 用同样的预处理（双线性缩到 CLS_SIZE、除以 255），结果一致，省掉每次调用的外壳开销。
    """

    def __init__(self, dirs: list[Path]):
        import openvino as ov
        core, self.ms = ov.Core(), 0.0
        opt = {"PERFORMANCE_HINT": "LATENCY"}
        self.models = [core.compile_model(str(next(d.glob("*.xml"))), "CPU", opt) for d in dirs]
        self.reqs = [m.create_infer_request() for m in self.models]
        self.names = [_names(d) for d in dirs]

    def __call__(self, crop: Image.Image) -> dict[str, float]:
        x = np.asarray(crop.resize((CLS_SIZE, CLS_SIZE), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        t = time.perf_counter()
        for q in self.reqs:
            q.start_async([x], share_inputs=True)
        acc: dict[str, float] = {}
        for q, names in zip(self.reqs, self.names):
            q.wait()
            for n, p in zip(names, q.get_output_tensor(0).data[0].tolist()):
                acc[n] = acc.get(n, 0.0) + p / len(self.reqs)
        self.ms += (time.perf_counter() - t) * 1000
        return acc


def _names(d: Path) -> list[str]:
    """从导出目录的 metadata.yaml 读类别名（names: 下面的「  0: XX」）。"""
    out, on = {}, False
    for ln in (d / "metadata.yaml").read_text(encoding="utf-8").splitlines():
        if ln.startswith("names:"):
            on = True
        elif on and ln.startswith(" "):
            k, v = ln.split(":", 1)
            out[int(k)] = v.strip().strip("'\"")
        else:
            on = False
    return [out[i] for i in range(len(out))]


class WholePipeline(Pipeline):
    def __init__(self, model_dir, device=None, imgsz: int = 640, backend: str = "auto"):
        d = Path(model_dir)
        self.model_files = {k: self._find(d, k, backend) for k in ("detect", "cls")}
        self.detectors = [YOLO(str(p), task="detect") for p in self.model_files["detect"]]
        ov = all(p.is_dir() for p in self.model_files["cls"])
        self.fast = FastClassifiers(self.model_files["cls"]) if ov else None
        self.detector, self.device, self.imgsz = self.detectors[0], device, imgsz
        self.names, self.read_side = None, READ_SIDE

    @cached_property
    def classifiers(self) -> list[YOLO]:
        """Ultralytics 形式的品牌模型。非 OpenVINO 时用它推理；OpenVINO 时只有热力图用得到，用到才加载。"""
        return [YOLO(str(p), task="classify") for p in self.model_files["cls"]]

    @property
    def brand_names(self) -> set[str]:
        return {n for m in self.fast.names for n in m} if self.fast else {n for m in self.classifiers for n in m.names.values()}

    @property
    def ensemble_size(self) -> tuple[int, int]:
        return len(self.detectors), len(self.model_files["cls"])

    def classify(self, crops: list[Image.Image]) -> list[dict[str, float]]:
        """每张整车图 → {品牌: 概率}。逐张送，和 OpenVINO 的 batch 1 一致；多个模型取平均。"""
        if self.fast:
            return [self.fast(c) for c in crops]
        out = []
        for c in crops:
            bgr = np.ascontiguousarray(np.asarray(c)[:, :, ::-1])
            acc: dict[str, float] = {}
            for m in self.classifiers:
                r = m.predict(bgr, imgsz=CLS_SIZE, device=self.device, verbose=False)[0]
                for i, p in enumerate(r.probs.data.cpu().numpy().tolist()):
                    acc[r.names[i]] = acc.get(r.names[i], 0.0) + p / len(self.classifiers)
            out.append(acc)
        return out

    def __call__(self, image, det_conf: float = 0.25, timing: dict | None = None) -> list[dict]:
        t0 = time.perf_counter()
        if isinstance(image, np.ndarray):
            img, W, H = image, image.shape[1], image.shape[0]
            im = Image.fromarray(img[:, :, ::-1])
        else:
            im, W, H = open_photo(image, self.read_side)
            img = bgr_array(im)
        self.last_size = W, H                     # 原图大小，写 xml 用
        t1 = time.perf_counter()
        boxes, confs = self.detect(img, det_conf)
        t2 = time.perf_counter()
        h, w = img.shape[:2]
        cars = [(b, c, square_crop(im, (b[0] / w, b[1] / h, b[2] / w, b[3] / h))) for b, c in zip(boxes, confs)]
        cars = [x for x in cars if x[2] is not None]
        out = []
        for (b, c, _), p in zip(cars, self.classify([x[2] for x in cars])):
            k = max(p, key=p.get)
            out.append({"box": [round(x * s, 1) for x, s in zip(b, (W / w, H / h) * 2)], "brand": k, "score": c * p[k], "det_conf": c, "brand_scores": p})
        t3 = time.perf_counter()
        if timing is not None:
            timing.update(读图=t1 - t0, 模型A=t2 - t1, 裁剪与模型B=t3 - t2, 合计=t3 - t0, 车数=len(out))
        return out


def open_pipeline(model_dir, **kw) -> Pipeline:
    return (WholePipeline if any(Path(model_dir).glob("cls*")) else Pipeline)(model_dir, **kw)
