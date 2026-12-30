"""把标注导出成 Pascal VOC xml（labelImg 格式），交作业用：每张图一个 xml，<name> 是这辆车的品牌。

车框来自 data/own/labels/{train,val}/（YOLO txt），品牌来自 data/own_brand/标注.json（裁剪图编号 = 原图名_b框序号）。
xml 格式和 src/predict.py 的输出一致（真值不写 <score>）。

用法（作业根目录）：
  ~/.local/bin/uv run python src/export_voc.py --out submit/标注xml
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import load_image  # noqa: E402
from predict import write_voc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ann = json.loads((ROOT / "data/own_brand" / "标注.json").read_text())["crops"]
    out = ROOT / args.out
    cnt, n_img = Counter(), 0
    for split in ("train", "val"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for img in sorted((ROOT / "data" / "own" / "images" / split).glob("*.jpg")):
            H, W = load_image(img).shape[:2]
            objs = []
            lines = [ln for ln in (ROOT / "data" / "own" / "labels" / split / f"{img.stem}.txt").read_text().splitlines() if ln.strip()]
            for i, ln in enumerate(lines, 1):
                _, x, y, w, h = map(float, ln.split())
                brand = ann[f"{img.stem}_b{i}"]["brand"]
                objs.append({"brand": brand, "box": [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]})
                cnt[brand] += 1
            write_voc(out / split / f"{img.stem}.xml", Path("images") / split / img.name, W, H, objs)
            n_img += 1
    print(f"{n_img} 个 xml → {out.relative_to(ROOT)}/；各品牌车数：{dict(cnt.most_common())}")


if __name__ == "__main__":
    main()
