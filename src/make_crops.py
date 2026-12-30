"""把 data/own/ 里每个电瓶车框裁成单独的图，给品牌特征标注（模型 B）用。

输出到 data/own_brand/：
  crops/{train,val}/<原图名>_b<框序号>.jpg   每个框四周外扩 10% 再裁，长边超过 1280 的缩到 1280
  裁剪清单.csv                                每张裁剪图来自哪张原图、第几个框、在原图里的像素位置

裁剪图编号 = 原图名 + 框在 labels txt 里的行号（从 1 开始），沿用原图的 train/val 划分。
可以重复跑：位置没变的跳过；如果在 data/own/labels 里改过框，导致已经标过的裁剪图位置变了，
会报错并列出来，不会悄悄覆盖（加 --force 才覆盖）。

用法（在作业根目录）：
  ~/.local/bin/uv run python src/make_crops.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "own"
OUT = ROOT / "data/own_brand"
PAD = 0.10
MAX_SIDE = 1280
FIELDS = ["裁剪图", "划分", "原图", "框序号", "x1", "y1", "x2", "y2", "原图宽", "原图高", "裁剪宽", "裁剪高"]


def plan() -> list[dict]:
    rows = []
    for split in ("train", "val"):
        for img in sorted((DATA / "images" / split).glob("*.jpg")):
            lab = DATA / "labels" / split / f"{img.stem}.txt"
            if not lab.exists():
                continue
            with Image.open(img) as im:
                W, H = im.size
            lines = [ln for ln in lab.read_text().splitlines() if ln.strip()]
            for i, ln in enumerate(lines, 1):
                _, x, y, w, h = map(float, ln.split())
                bw, bh = w * W, h * H
                x1 = max(0, round((x - w / 2) * W - PAD * bw))
                y1 = max(0, round((y - h / 2) * H - PAD * bh))
                x2 = min(W, round((x + w / 2) * W + PAD * bw))
                y2 = min(H, round((y + h / 2) * H + PAD * bh))
                s = min(1.0, MAX_SIDE / max(x2 - x1, y2 - y1))
                rows.append({"裁剪图": f"{img.stem}_b{i}", "划分": split, "原图": f"{split}/{img.name}", "框序号": i,
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2, "原图宽": W, "原图高": H,
                             "裁剪宽": max(1, round((x2 - x1) * s)), "裁剪高": max(1, round((y2 - y1) * s))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="已标注的裁剪图位置变了也照样覆盖")
    args = ap.parse_args()

    rows = plan()
    old_csv = OUT / "裁剪清单.csv"
    old = {r["裁剪图"]: r for r in csv.DictReader(old_csv.open(encoding="utf-8-sig"))} if old_csv.exists() else {}
    ann_path = OUT / "标注.json"
    labeled = set()
    if ann_path.exists():
        crops = json.loads(ann_path.read_text())["crops"]
        labeled = {k for k, v in crops.items() if v.get("brand") or v.get("features")}

    key = lambda r: tuple(str(r[k]) for k in ("原图", "x1", "y1", "x2", "y2"))
    new = {r["裁剪图"]: r for r in rows}
    changed = [k for k in new if k in old and key(old[k]) != key(new[k])]
    gone = [k for k in old if k not in new]
    risky = [k for k in changed + gone if k in labeled]
    if risky and not args.force:
        print("这些裁剪图已经标过，但对应的车框在 data/own/labels 里变了或没了，先核对再决定（--force 覆盖）：")
        for k in risky:
            print("  ", k, "位置变了" if k in new else "框没了")
        sys.exit(1)

    made = 0
    for split in ("train", "val"):
        (OUT / "crops" / split).mkdir(parents=True, exist_ok=True)
    for r in rows:
        out = OUT / "crops" / r["划分"] / f"{r['裁剪图']}.jpg"
        if out.exists() and r["裁剪图"] in old and key(old[r["裁剪图"]]) == key(r):
            continue
        with Image.open(DATA / "images" / r["原图"]) as im:
            c = im.convert("RGB").crop((r["x1"], r["y1"], r["x2"], r["y2"]))
            if (c.width, c.height) != (r["裁剪宽"], r["裁剪高"]):
                c = c.resize((r["裁剪宽"], r["裁剪高"]), Image.LANCZOS)
            tmp = out.with_suffix(".tmp.jpg")
            c.save(tmp, quality=92)
            tmp.replace(out)
        made += 1
    for k in gone:
        for split in ("train", "val"):
            (OUT / "crops" / split / f"{k}.jpg").unlink(missing_ok=True)

    tmp = old_csv.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(old_csv)
    n = {s: sum(r["划分"] == s for r in rows) for s in ("train", "val")}
    print(f"裁剪图 {len(rows)} 张（train {n['train']} / val {n['val']}），本次新生成 {made} 张，删掉 {len(gone)} 张，"
          f"位置变了 {len(changed)} 张。输出 {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
