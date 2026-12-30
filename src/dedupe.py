"""找重复图：先用差分指纹粗筛（汉明距离 ≤ 45），再比 64×64 彩色缩略图（四个方向，只看非白底的像素），平均差 < 30 才算同一张。

只用指纹会误判：白底商品图的背景几乎一样，不同的车指纹差也能到 16–20；看图核对过，彩色差 30 是很清楚的分界。
同一张商品图只换车身颜色的，也算同一张。裁剪过的图、同一辆车换角度再拍的，这个办法找不出来。
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

NEAR, COLOR, N = 45, 30, 64


def signature(p: Path) -> tuple[np.ndarray, np.ndarray]:
    """→ 四个方向的 256 位指纹、64×64 彩色缩略图"""
    im = Image.open(p)
    im.draft("RGB", (300, 300))
    im = ImageOps.exif_transpose(im).convert("RGB")
    g, h = im.convert("L"), []
    for r in (0, 90, 180, 270):
        d = np.asarray(g.rotate(r, expand=True).resize((17, 16), Image.BILINEAR), np.float32)
        h.append((d[:, 1:] > d[:, :-1]).ravel())
    return np.array(h, np.float32), np.asarray(im.resize((N, N), Image.BOX), np.float32)


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a 的四个方向对 b 的正方向，取最小汉明距离。"""
    x, y = a.reshape(-1, 256), b[:, 0]
    return (x.sum(1)[:, None] + y.sum(1)[None] - 2 * x @ y.T).reshape(len(a), 4, -1).min(1)


def color_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """→ (最小平均差, a 逆时针转几个 90° 才和 b 对上)"""
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        m = np.minimum(r.min(-1), b.min(-1)) < 235
        out.append(np.abs(r - b)[m].mean() if m.sum() > 40 else 99.0)
    k = int(np.argmin(out))
    return float(out[k]), k


def same_pairs(paths: list[Path], workers: int = 8) -> list[tuple[int, int, int, float, int]]:
    """→ [(i, j, 指纹差, 彩色差, i 转几个 90°)]，i < j"""
    with ProcessPoolExecutor(workers) as ex:
        sig = list(ex.map(signature, paths, chunksize=16))
    H = np.array([s[0] for s in sig])
    D = distance(H, H)
    D = np.minimum(D, D.T)
    out = []
    for i, j in zip(*np.where(np.triu(D <= NEAR, 1))):
        c, k = color_diff(sig[i][1], sig[j][1])
        if c < COLOR:
            out.append((int(i), int(j), int(D[i, j]), round(c, 1), k))
    return out


def rotate_box(b, k: int):
    """归一化角点框跟着图片逆时针转 k 个 90°。"""
    for _ in range(k):
        b = (b[1], 1 - b[2], b[3], 1 - b[0])
    return b
