"""把品牌特征标注导出成 Ultralytics 能直接训练的 YOLO 数据集（模型 B）。

读 data/own_brand/特征表.json、标注.json、crops/，整个重写 data/own_brand/yolo/（这个目录随时可以重新生成，不要手改）：
  images/{train,val}/  labels/{train,val}/  data.yaml  类别表.json（类号 → 特征 ID、品牌、说明）

哪些裁剪图进训练集：品牌已定、在网页里记为「框完」的。没框完的不进，免得漏标的特征被当成背景。
Unknown 的车作为背景图导出（标注文件是空的）：最后判 Unknown 靠的是模型 B 一个特征都不报，
所以要让它见过这类车（20261208 定）。
哪些特征当类别：启用的，而且 train 里至少有 --min 个框的（默认 3，20261208 定）。按品牌顺序、再按 ID 排。
被跳过的特征的框不导出（会打印数量）；有品牌、但特征全被跳过的车整张不导出（它身上有品牌特征，不能当背景图）。

用法（在作业根目录）：
  ~/.local/bin/uv run python src/export_brand.py [--min 3]
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BD = ROOT / "data/own_brand"
OUT = BD / "yolo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=3, help="train 里的框少于这个数的特征不当类别")
    args = ap.parse_args()

    ft = json.loads((BD / "特征表.json").read_text())
    ann = json.loads((BD / "标注.json").read_text())["crops"]
    split_of = {p.stem: p.parent.name for p in (BD / "crops").glob("*/*.jpg")}

    use = {cid: a for cid, a in ann.items()
           if cid in split_of and a.get("done") and a.get("brand")}
    n_train = Counter(fb["f"] for cid, a in use.items() if split_of[cid] == "train" for fb in a["features"])
    order = {b: i for i, b in enumerate(ft["brands"])}
    classes = sorted((f for f in ft["features"] if f["active"] and n_train[f["id"]] >= args.min),
                     key=lambda f: (order[f["brand"]], f["id"]))
    idx = {f["id"]: i for i, f in enumerate(classes)}

    if OUT.exists():
        shutil.rmtree(OUT)
    skipped, dropped = Counter(), Counter()
    n_img, n_box, n_bg = Counter(), Counter(), Counter()
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    for cid, a in sorted(use.items()):
        split = split_of[cid]
        lines = []
        for fb in a["features"]:
            if fb["f"] not in idx:
                skipped[fb["f"]] += 1
                continue
            x, y, w, h = fb["b"]
            lines.append(f"{idx[fb['f']]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        if not lines and a["brand"] != "Unknown":
            dropped[a["brand"]] += 1
            continue
        shutil.copy2(BD / "crops" / split / f"{cid}.jpg", OUT / "images" / split / f"{cid}.jpg")
        (OUT / "labels" / split / f"{cid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img[split] += 1
        n_box[split] += len(lines)
        n_bg[split] += not lines

    names = [f["id"] for f in classes]
    (OUT / "data.yaml").write_text(
        "# 由 src/export_brand.py 生成，不要手改。类名 = 特征 ID，品牌 = 「_F」前面的部分\n"
        f"train: images/train\nval: images/val\nnc: {len(names)}\nnames: {json.dumps(names, ensure_ascii=False)}\n")
    (OUT / "类别表.json").write_text(json.dumps(
        [{"类号": i, "特征": f["id"], "品牌": f["brand"], "类型": f["kind"], "说明": f["desc"]} for i, f in enumerate(classes)],
        ensure_ascii=False, indent=1))

    print(f"导出到 {OUT.relative_to(ROOT)}/：{len(names)} 个类别；"
          f"train {n_img['train']} 张 / {n_box['train']} 框（其中背景图 {n_bg['train']}），"
          f"val {n_img['val']} 张 / {n_box['val']} 框（其中背景图 {n_bg['val']}）")
    if dropped:
        print("有品牌、但特征全被跳过，整张没导出的车：", dict(dropped))
    by_brand = Counter(f["brand"] for f in classes)
    print("每个品牌的类别数：", dict(by_brand) or "（无）")
    if skipped:
        print("跳过的特征（停用，或 train 框数不到 --min）：", dict(skipped))
    if not names:
        print("还没有够数的特征，先去网页里标。")


if __name__ == "__main__":
    main()
