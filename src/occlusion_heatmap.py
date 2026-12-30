"""遮挡热力图：用灰块依次盖住整车图的每个位置，看正确品牌的概率掉多少；掉得越多越红，说明模型越依赖那里。

用法：python src/occlusion_heatmap.py -model best.pt [更多.pt] -out 目录 -items 品牌英文名=图片 ...
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO


def heatmap(models, im, cls, patch=0.17, steps=20, device=None, batch=64):
    """返回 (原概率, 最大下降, 与原图同大小的 0~1 热力图)。下降不到 0.3 的不放大，免得把噪声画成红色。
    先和推理时一样等比缩放、灰边补成 512 正方形，否则分类推理的中心裁剪会切掉车头车尾。"""
    s = 512 / max(im.size)
    a = np.asarray(im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS))
    h, w = a.shape[:2]
    oy, ox = (512 - h) // 2, (512 - w) // 2

    def pad(x):
        q = np.full((512, 512, 3), 114, np.uint8)
        q[oy:oy + h, ox:ox + w] = x
        return q[..., ::-1].copy()  # numpy 输入按 BGR 处理

    p = int((h * w) ** 0.5 * patch)
    ys, xs = np.linspace(0, h - 1, steps).astype(int), np.linspace(0, w - 1, steps).astype(int)
    ims = [pad(a)]
    for y in ys:
        for x in xs:
            b = a.copy()
            b[max(0, y - p // 2):y + p // 2, max(0, x - p // 2):x + p // 2] = 114
            ims.append(pad(b))
    prob = []
    for i in range(0, len(ims), batch):   # OpenVINO 模型固定 batch 1
        prob += np.mean([[float(r.probs.data[cls]) for r in m.predict(ims[i:i + batch], imgsz=320, verbose=False, device=device)]
                         for m in models], 0).tolist()
    drop = np.clip(prob[0] - np.array(prob[1:]).reshape(steps, steps), 0, None)
    m = Image.fromarray((drop / max(drop.max(), 0.3) * 255).astype("uint8")).resize(im.size, Image.BICUBIC)
    return prob[0], drop.max(), np.asarray(m) / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-model", required=True, nargs="+", help="多个模型时概率取平均")
    ap.add_argument("-device", default=None)
    ap.add_argument("-out", type=Path, required=True)
    ap.add_argument("-items", nargs="+", required=True)
    a = ap.parse_args()
    models = [YOLO(x) for x in a.model]
    ids = {n: i for i, n in models[0].names.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    for it in a.items:
        name, f = it.split("=", 1)
        im = Image.open(f).convert("RGB")
        p, d, m = heatmap(models, im, ids[name], device=a.device)
        g = np.asarray(im.convert("L").convert("RGB")).astype(float)
        al = (m ** 1.2 * 0.75)[..., None]
        Image.fromarray((g * (1 - al) + np.array([215, 38, 61]) * al).astype("uint8")).save(a.out / f"热-{Path(f).stem}.jpg", quality=92)
        print(f"{name} {f} 概率 {p:.2f} 最大下降 {d:.2f}")


if __name__ == "__main__":
    main()
