"""找车模型的五折成绩：只看框，留出图用原标注。python src/eval_det_cv.py <结果目录>/det-*.json …（同一组的几折一起给）"""

import json
import sys
from pathlib import Path

import numpy as np

from eval_txt import corners, score

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    lab = {p.stem: p for p in (ROOT / "data_merged/detect/labels").glob("*/*.txt")}
    groups: dict[str, dict] = {}
    for f in sys.argv[1:]:
        p = Path(f)
        groups.setdefault(f"{p.parent.name}/{p.stem.rsplit('-f', 1)[0]}", {}).update(json.loads(p.read_text()))
    same = set.intersection(*map(set, groups.values()))
    gt = [(im, 0, corners(r.split()[1:5])) for im in sorted(same) for r in lab[im].read_text().splitlines() if r.strip()]
    print(f"共同的图 {len(same)}，车 {len(gt)}")
    for n, g in groups.items():
        a = score([(im, 0, b[4], tuple(b[:4])) for im in same for b in g[im]], gt)[0]
        print(f"{n:32s} AP50 {a[0]:.4f}  AP75 {a[5]:.4f}  AP50-95 {np.mean(a):.4f}")


if __name__ == "__main__":
    main()
