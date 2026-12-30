"""两段式流水线：模型 A 框出每辆电瓶车 → 按框裁剪 → 模型 B 检测品牌特征 → 按品牌投票。

    from pipeline import Pipeline
    pipe = Pipeline("weights/final")          # 目录里放 detect.pt（模型 A）和 brand.pt（模型 B）
    for obj in pipe(image_path):              # 每辆车一个 dict
        obj["box"], obj["brand"], obj["score"]

模型目录里每个模型可以是单个（detect.pt / detect.onnx / detect_openvino_model/），
也可以是多个随机种子的集成（detect-s0.pt、detect-s1.pt……，按文件名排序）：
  - 模型 A 集成：各模型的框按 IoU ≥ 0.55 聚类，框坐标按置信度加权平均，置信度 = 各模型置信度之和 / 模型数
    （某个模型没检出这辆车就按 0 算，所以只有多数模型都检出的车才会拿到高分）。
  - 模型 B 集成：每个特征在每个模型里取最高置信度，再对模型求平均（没检出按 0 算），然后照常投票。
单个模型时和原来的做法完全一样。

裁剪方式和训练模型 B 时一致（src/make_crops.py）：车框四周外扩 10%，长边超过 1280 的缩到 1280。
投票规则见 src/brand_vote.py。输出分数 = 模型 A 的框置信度 × 最高品牌分数占比。
"""

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

from brand_vote import CONF_MIN, vote

PAD = 0.10
MAX_SIDE = 1280
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FUSE_IOU = 0.55


def load_image(path: str | Path) -> np.ndarray:
    """读图：按 EXIF 转正（和人眼看到的一致），统一成 RGB，返回 BGR 数组（Ultralytics 的约定）。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def crop_window(shape, box) -> tuple[int, int, int, int]:
    H, W = shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (max(0, round(x1 - PAD * bw)), max(0, round(y1 - PAD * bh)),
            min(W, round(x2 + PAD * bw)), min(H, round(y2 + PAD * bh)))


def crop_vehicle(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    cx1, cy1, cx2, cy2 = crop_window(img.shape, box)
    c = img[cy1:cy2, cx1:cx2]
    s = MAX_SIDE / max(c.shape[:2])
    if s < 1:
        c = np.asarray(Image.fromarray(c[:, :, ::-1]).resize(
            (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), Image.LANCZOS))[:, :, ::-1]
    return np.ascontiguousarray(c)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def fuse_boxes(per_model: list[tuple[list, list]], iou_thr: float = FUSE_IOU) -> tuple[list, list, list]:
    """多个模型 A 的结果融合（加权框融合的简化版）。返回 框、置信度、每个框有几个模型检出。"""
    n = len(per_model)
    items = sorted(((c, b, m) for m, (bs, cs) in enumerate(per_model) for b, c in zip(bs, cs)), key=lambda t: -t[0])
    clusters = []   # 每个：{"members": [(c, b, m)], "box": 融合后的框}
    for c, b, m in items:
        best, best_iou = None, iou_thr
        for cl in clusters:
            if m in {x[2] for x in cl["members"]}:
                continue
            v = _iou(cl["box"], b)
            if v >= best_iou:
                best, best_iou = cl, v
        if best is None:
            clusters.append({"members": [(c, b, m)], "box": list(b)})
        else:
            best["members"].append((c, b, m))
            w = np.array([x[0] for x in best["members"]])
            best["box"] = (np.array([x[1] for x in best["members"]]) * w[:, None]).sum(0) / w.sum()
            best["box"] = best["box"].tolist()
    boxes = [cl["box"] for cl in clusters]
    confs = [sum(x[0] for x in cl["members"]) / n for cl in clusters]
    votes = [len(cl["members"]) for cl in clusters]
    return boxes, confs, votes


BACKENDS = {"openvino": "{}_openvino_model", "onnx": "{}.onnx", "pt": "{}.pt"}


class Pipeline:
    def __init__(self, model_dir: str | Path, device: str | None = None, imgsz: int = 640, backend: str = "auto"):
        """backend：auto = 按 OpenVINO > ONNX > PyTorch 的顺序找；也可以指定 openvino / onnx / pt（用来对比速度）。"""
        d = Path(model_dir)
        self.model_files = {k: self._find(d, k, backend) for k in ("detect", "brand")}
        self.detectors = [YOLO(str(p), task="detect") for p in self.model_files["detect"]]
        self.brands = [YOLO(str(p), task="detect") for p in self.model_files["brand"]]
        self.detector, self.brand = self.detectors[0], self.brands[0]   # 兼容旧代码
        self.device, self.imgsz = device, imgsz

    @staticmethod
    def _find(d: Path, stem: str, backend: str = "auto") -> list[Path]:
        """单个模型：优先 OpenVINO 目录（<stem>_openvino_model/），其次 ONNX，最后 .pt。
        多个模型（集成）：<stem>-<编号>，每个编号同样按 OpenVINO > ONNX > .pt 取一个。"""
        if backend != "auto" and backend not in BACKENDS:
            raise ValueError(f"backend 只能是 auto / {' / '.join(BACKENDS)}")
        pats = list(BACKENDS.values()) if backend == "auto" else [BACKENDS[backend]]
        for pat in pats:
            if (d / pat.format(stem)).exists():
                return [d / pat.format(stem)]
        tags = sorted({p.name.split("-", 1)[1].split(".")[0].removesuffix("_openvino_model")
                       for p in d.glob(f"{stem}-*")})
        found = []
        for t in tags:
            for pat in pats:
                if (d / pat.format(f"{stem}-{t}")).exists():
                    found.append(d / pat.format(f"{stem}-{t}"))
                    break
        if not found:
            want = "、".join(pat.format(stem) for pat in pats)
            raise FileNotFoundError(f"{d} 里没有 {want}，也没有 {stem}-<编号> 形式的集成模型")
        return found

    @property
    def ensemble_size(self) -> tuple[int, int]:
        return len(self.detectors), len(self.brands)

    # ---- 模型 A
    def detect(self, img: np.ndarray, conf: float, details: dict | None = None) -> tuple[list, list]:
        if len(self.detectors) == 1:
            r = self.detector.predict(img, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False)[0]
            boxes, confs = r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()
            if details is not None:
                details["各模型"] = [{"boxes": boxes, "confs": confs}]
                details["检出模型数"] = [1] * len(boxes)
            return boxes, confs
        per = []
        low = min(conf, 0.05)   # 单个模型的低分框也要参与融合
        for m in self.detectors:
            r = m.predict(img, imgsz=self.imgsz, conf=low, device=self.device, verbose=False)[0]
            per.append((r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()))
        boxes, confs, votes = fuse_boxes(per)
        keep = [i for i, c in enumerate(confs) if c >= conf]
        if details is not None:
            details["各模型"] = [{"boxes": b, "confs": c} for b, c in per]
            details["检出模型数"] = [votes[i] for i in keep]
        return [boxes[i] for i in keep], [confs[i] for i in keep]

    # ---- 模型 B
    def features(self, crops: list[np.ndarray], conf: float = CONF_MIN) -> list[list[dict]]:
        """每张裁剪图检出的品牌特征：[{f, conf, box}]。集成时每个特征只留一条（各模型平均后的置信度）。"""
        if not crops:
            return []
        if len(self.brands) == 1:
            out = []
            for r in self.brand.predict(crops, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False):
                out.append([{"f": r.names[int(k)], "conf": float(c), "box": b}
                            for k, c, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                               r.boxes.xyxy.cpu().numpy().tolist())])
            return out
        n = len(self.brands)
        acc = [dict() for _ in crops]   # 特征 → [置信度之和, 最高置信度, 那个框, 检出模型数]
        for m in self.brands:
            for i, r in enumerate(m.predict(crops, imgsz=self.imgsz, conf=min(conf, 0.05), device=self.device,
                                            verbose=False)):
                best = {}
                for k, c, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy().tolist()):
                    f = r.names[int(k)]
                    if c > best.get(f, (0,))[0]:
                        best[f] = (float(c), b)
                for f, (c, b) in best.items():
                    a = acc[i].setdefault(f, [0.0, 0.0, None, 0])
                    a[0] += c
                    a[3] += 1
                    if c > a[1]:
                        a[1], a[2] = c, b
        return [[{"f": f, "conf": a[0] / n, "box": a[2], "模型数": a[3]} for f, a in sorted(d.items(), key=lambda t: -t[1][0])
                 if a[0] / n >= conf] for d in acc]

    def __call__(self, image: str | Path | np.ndarray, det_conf: float = 0.25, timing: dict | None = None) -> list[dict]:
        t0 = time.perf_counter()
        img = load_image(image) if not isinstance(image, np.ndarray) else image
        t1 = time.perf_counter()
        boxes, confs = self.detect(img, det_conf)
        # 阈值很低时偶尔会出现宽或高接近 0 的框，裁出来是空图，模型 B 会报错，这里去掉
        keep = [i for i, b in enumerate(boxes) if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
        boxes, confs = [boxes[i] for i in keep], [confs[i] for i in keep]
        t2 = time.perf_counter()
        out = []
        if boxes:
            crops = [crop_vehicle(img, b) for b in boxes]
            # brand_vote 只看置信度 ≥ 0.25 的特征，所以这里直接用 0.25 过滤，省后处理时间
            feats = self.features(crops, conf=CONF_MIN)
            for b, c, fs in zip(boxes, confs, feats):
                v = vote([x["f"] for x in fs], [x["conf"] for x in fs], det_conf=c)
                out.append({"box": [round(x, 1) for x in b], "brand": v["brand"], "score": v["conf"],
                            "det_conf": c, "brand_scores": v["scores"]})
        t3 = time.perf_counter()
        if timing is not None:
            timing.update(读图=t1 - t0, 模型A=t2 - t1, 裁剪与模型B=t3 - t2, 合计=t3 - t0, 车数=len(boxes))
        return out
