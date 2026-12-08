"""两段式流水线：模型 A 框出每辆电瓶车 → 按框裁剪 → 模型 B 检测品牌特征 → 按品牌投票。

    from pipeline import Pipeline
    pipe = Pipeline("weights/final")          # 目录里放 detect.pt（模型 A）和 brand.pt（模型 B）
    for obj in pipe(image_path):              # 每辆车一个 dict
        obj["box"], obj["brand"], obj["score"]

裁剪方式和训练模型 B 时一致（src/make_crops.py）：车框四周外扩 10%，长边超过 1280 的缩到 1280。
投票规则见 src/brand_vote.py。输出分数 = 模型 A 的框置信度 × 最高品牌分数占比。
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

from brand_vote import vote

PAD = 0.10
MAX_SIDE = 1280
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_image(path: str | Path) -> np.ndarray:
    """读图：按 EXIF 转正（和人眼看到的一致），统一成 RGB，返回 BGR 数组（Ultralytics 的约定）。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def crop_vehicle(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, round(x1 - PAD * bw)), max(0, round(y1 - PAD * bh))
    cx2, cy2 = min(W, round(x2 + PAD * bw)), min(H, round(y2 + PAD * bh))
    c = img[cy1:cy2, cx1:cx2]
    s = MAX_SIDE / max(c.shape[:2])
    if s < 1:
        c = np.asarray(Image.fromarray(c[:, :, ::-1]).resize(
            (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), Image.LANCZOS))[:, :, ::-1]
    return np.ascontiguousarray(c)


class Pipeline:
    def __init__(self, model_dir: str | Path, device: str | None = None, imgsz: int = 640):
        d = Path(model_dir)
        self.detector = YOLO(str(self._find(d, "detect")), task="detect")
        self.brand = YOLO(str(self._find(d, "brand")), task="detect")
        self.device, self.imgsz = device, imgsz

    @staticmethod
    def _find(d: Path, stem: str) -> Path:
        """优先 OpenVINO 目录（<stem>_openvino_model/），其次 ONNX，最后 .pt。"""
        for p in (d / f"{stem}_openvino_model", d / f"{stem}.onnx", d / f"{stem}.pt"):
            if p.exists():
                return p
        raise FileNotFoundError(f"{d} 里没有 {stem}.pt / {stem}.onnx / {stem}_openvino_model/")

    def __call__(self, image: str | Path | np.ndarray, det_conf: float = 0.25, timing: dict | None = None) -> list[dict]:
        import time
        t0 = time.perf_counter()
        img = load_image(image) if not isinstance(image, np.ndarray) else image
        t1 = time.perf_counter()
        det = self.detector.predict(img, imgsz=self.imgsz, conf=det_conf, device=self.device, verbose=False)[0]
        boxes = det.boxes.xyxy.cpu().numpy().tolist()
        confs = det.boxes.conf.cpu().numpy().tolist()
        t2 = time.perf_counter()
        out = []
        if boxes:
            crops = [crop_vehicle(img, b) for b in boxes]
            # brand_vote 只看置信度 ≥ 0.25 的特征，所以这里直接用 0.25 过滤，省后处理时间
            res = self.brand.predict(crops, imgsz=self.imgsz, conf=0.25, device=self.device, verbose=False)
            for b, c, r in zip(boxes, confs, res):
                names = [r.names[int(k)] for k in r.boxes.cls.cpu().numpy()]
                v = vote(names, r.boxes.conf.cpu().numpy().tolist(), det_conf=c)
                out.append({"box": [round(x, 1) for x in b], "brand": v["brand"], "score": v["conf"],
                            "det_conf": c, "brand_scores": v["scores"]})
        t3 = time.perf_counter()
        if timing is not None:
            timing.update(读图=t1 - t0, 模型A=t2 - t1, 裁剪与模型B=t3 - t2, 合计=t3 - t0, 车数=len(boxes))
        return out
