"""标注网页，只服务本机 127.0.0.1。两个页面：
  /       车框审阅：总览 data/own/ 里全部图片的车框，点开微调，保存直接写回 data/own/labels/（模型 A）
  /brand  品牌标注：给 data/own_brand/ 里的裁剪图定品牌、框品牌特征（模型 B），后端在 brand.py

用法（在作业根目录）：
  ~/.local/bin/uv run python src/label_tool/server.py      # 然后浏览器打开 http://127.0.0.1:8765
"""

import argparse
import os
import re
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from brand import router as brand_router

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "own"
STATIC = Path(__file__).resolve().parent / "static"
CACHE = ROOT / ".cache" / "审阅缩略图"
SIZES = {"thumb": 420, "view": 1600}
NAME = re.compile(r"^(ebike|extra)_\d{4}$")

ITEMS = {}
for split in ("train", "val"):
    for img in sorted((DATA / "images" / split).glob("*.jpg")):
        with Image.open(img) as im:
            ITEMS[img.stem] = dict(split=split, img=img, lab=DATA / "labels" / split / f"{img.stem}.txt",
                                   w=im.width, h=im.height, mtime=img.stat().st_mtime_ns)
ITEMS = dict(sorted(ITEMS.items()))

app = FastAPI()
app.include_router(brand_router)


class Labels(BaseModel):
    boxes: list[list[float]]


def get(name: str) -> dict:
    if not NAME.match(name) or name not in ITEMS:
        raise HTTPException(404, "没有这张图")
    return ITEMS[name]


def read_boxes(p: Path) -> list[list[float]]:
    return [list(map(float, ln.split()[1:5])) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def flags(boxes: list[list[float]], W: int, H: int) -> list[str]:
    """自动找可能有问题的标注，只是提示，不一定错。"""
    out = [] if boxes else ["一个框都没有"]
    xyxy = [(x - w / 2, y - h / 2, x + w / 2, y + h / 2) for x, y, w, h in boxes]
    for i, (b, (x1, y1, x2, y2)) in enumerate(zip(boxes, xyxy), 1):
        pw, ph = b[2] * W, b[3] * H
        if b[2] * b[3] < 0.002 or pw < 12 or ph < 12:
            out.append(f"框{i} 很小（{pw:.0f}×{ph:.0f} 像素），可能是误点")
        if (pw / ph > 3 or pw / ph < 0.2) and x1 > 0.02 and x2 < 0.98 and y1 > 0.02 and y2 < 0.98:
            out.append(f"框{i} 很细长，又不在画面边上")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = xyxy[i], xyxy[j]
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            ai, aj = boxes[i][2] * boxes[i][3], boxes[j][2] * boxes[j][3]
            if inter / (ai + aj - inter) > 0.6:
                out.append(f"框{i + 1} 和框{j + 1} 几乎重合，可能重复")
            elif inter / min(ai, aj) > 0.9 and max(ai, aj) / min(ai, aj) > 2.5:
                out.append(f"框{i + 1}/框{j + 1} 大框套小框，确认小框是不是另一辆车")
    return out


def summary(name: str) -> dict:
    it = ITEMS[name]
    boxes = read_boxes(it["lab"])
    return {"name": name, "kind": "补标" if name.startswith("extra") else "主数据", "split": it["split"],
            "boxes": boxes, "w": it["w"], "h": it["h"], "flags": flags(boxes, it["w"], it["h"])}


@app.get("/api/items")
def items():
    return [summary(n) for n in ITEMS]


@app.get("/api/items/{name}")
def item(name: str):
    get(name)
    return summary(name)


@app.put("/api/items/{name}/labels")
def save(name: str, body: Labels):
    it = get(name)
    lines = []
    for b in body.boxes:
        if len(b) != 4:
            raise HTTPException(400, "每个框要 4 个数")
        x, y, w, h = b  # 裁到画面内
        x1, y1, x2, y2 = max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)
        if x2 - x1 > 0 and y2 - y1 > 0:
            lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    tmp = it["lab"].with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, it["lab"])
    for c in (DATA / "labels").glob("*.cache"):  # Ultralytics 的标注缓存，标注变了就删掉让它重建
        c.unlink()
    return summary(name)


@app.get("/img/{name}.jpg")
def image(name: str, s: str = "view"):
    it = get(name)
    if s not in SIZES or max(it["w"], it["h"]) <= SIZES[s]:
        return FileResponse(it["img"])
    out = CACHE / f"{name}_{it['mtime']}_{s}.jpg"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with Image.open(it["img"]) as im:
            im.draft("RGB", (SIZES[s], SIZES[s]))
            im = im.convert("RGB")
            im.thumbnail((SIZES[s], SIZES[s]), Image.LANCZOS)
            tmp = out.with_suffix(".tmp.jpg")
            im.save(tmp, quality=85)
            tmp.replace(out)
    return FileResponse(out, headers={"Cache-Control": "max-age=86400"})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"{len(ITEMS)} 张。车框审阅：http://127.0.0.1:{args.port}　品牌标注：http://127.0.0.1:{args.port}/brand")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
