"""把一个目录的预测写成课程评测页要的 txt：每行一个框，空格分隔 7 个字段。

  python3 src/predict_txt.py -dir <测试集目录> -model <模型目录> -out <结果.txt> [-classes classes.txt] [-conf 0.05]

每行：图片名（去掉扩展名） 类别号 置信度 cx cy w h（中心点和宽高，按图片宽高归一化到 0–1）。
<测试集目录> 可以是图片目录，也可以是里面有 images/ 和 classes.txt 的目录。
类别号按 classes.txt 的行序从 0 开始，每次都从文件读，不写死（它的顺序和标注网页、报告里的品牌顺序不同）。
坐标以按 EXIF 转正后的图片为准，和标注工具、Ultralytics 训练时看到的一致。
-conf 默认 0.05，比 predict.py 的 0.25 低：mAP 按整条 PR 曲线算，低分框也要交。

默认每辆车只交投票选出的一个品牌，和 predict.py 的判断一致。加 -multi 时每辆车交多行，每个候选品牌一行
（和普通多类检测器的多标签输出一样），排序更细，适合按 mAP 打分：
  某品牌的分数 = 框置信度 × 该品牌最强特征的置信度（低于 0.05 的不交）
  Unknown 的分数 = 框置信度 ×（1 - 所有特征里最强的置信度）
上面是方法一。模型目录里有 cls* 时走方法二（看整车），每个品牌的分数 = 框置信度 × 品牌模型给的概率（低于 0.01 的不交）。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_vote import UNKNOWN, brand_of  # noqa: E402
from pipeline import IMG_EXTS, Pipeline, crop_vehicle, load_image  # noqa: E402
from pipeline_whole import WholePipeline, open_pipeline  # noqa: E402

MULTI_MIN = 0.05
WHOLE_MIN = 0.01


ALIASES = {"Unknow": "Unknown"}   # 课程发的 classes.txt 里少写了一个 n


def read_classes(path: Path) -> dict[str, int]:
    names = [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    names = [ALIASES.get(n, n) for n in names]
    if len(set(names)) != len(names):
        sys.exit(f"{path} 里有重复的类别")
    return {n: i for i, n in enumerate(names)}


def to_line(stem: str, cls: int, score: float, box, w: int, h: int) -> str | None:
    """像素框 → 一行文本。框先裁到图内；裁完没有面积的返回 None。"""
    x1, x2 = (min(max(v, 0.0), w) / w for v in (box[0], box[2]))
    y1, y2 = (min(max(v, 0.0), h) / h for v in (box[1], box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return f"{stem} {cls} {score:.6f} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def predict_multi(pipe: Pipeline, img, det_conf: float) -> list[dict]:
    if isinstance(pipe, WholePipeline):
        return [{"box": o["box"], "brand": k, "score": o["det_conf"] * p}
                for o in pipe(img, det_conf=det_conf) for k, p in o["brand_scores"].items() if p >= WHOLE_MIN]
    boxes, confs = pipe.detect(img, det_conf)
    cars = [(b, c) for b, c in zip(boxes, confs) if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
    out = []
    for (b, c), feats in zip(cars, pipe.features([crop_vehicle(img, b) for b, _ in cars], conf=MULTI_MIN)):
        best: dict[str, float] = {}
        for x in feats:
            k = brand_of(x["f"])
            best[k] = max(best.get(k, 0.0), x["conf"])
        best[UNKNOWN] = 1 - max(best.values(), default=0.0)
        out += [{"box": b, "brand": k, "score": c * s} for k, s in best.items()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="校园电瓶车检测与品牌识别：输出评测页要的 txt")
    ap.add_argument("-dir", required=True, help="图片目录，或含 images/ 的测试集目录")
    ap.add_argument("-model", required=True, help="模型目录（同 predict.py）")
    ap.add_argument("-out", required=True, help="输出的 txt 文件")
    ap.add_argument("-classes", default=None, help="类别表，默认用测试集目录里的 classes.txt")
    ap.add_argument("-conf", type=float, default=0.05, help="模型 A 的框置信度阈值")
    ap.add_argument("-device", default=None, help="cpu / 0 / mps，默认自动")
    ap.add_argument("-backend", default="auto", choices=["auto", "openvino", "onnx", "pt"])
    ap.add_argument("-multi", action="store_true", help="每辆车交所有候选品牌，不只交投票结果")
    ap.add_argument("-full-read", action="store_true", dest="full_read", help="方法二：大 JPEG 也读满原图，不按需解码（慢一些）")
    args = ap.parse_args()

    root, out = Path(args.dir), Path(args.out)
    src = root / "images" if (root / "images").is_dir() else root
    cls_file = Path(args.classes) if args.classes else root / "classes.txt"
    if not cls_file.is_file():
        sys.exit(f"找不到类别表 {cls_file}，用 -classes 指定")
    if out.exists():
        sys.exit(f"{out} 已存在（旧结果不覆盖）")
    cls = read_classes(cls_file)
    imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        sys.exit(f"{src} 里没有图片")
    bad = [p.name for p in imgs if len(p.stem.split()) != 1]
    if bad:
        print(f"注意：{len(bad)} 个图片名里有空格，评测页能不能认要看它怎么切分：{bad[:5]}")

    pipe = open_pipeline(args.model, device=args.device, backend=args.backend)
    # 模型可能输出的品牌必须都在类别表里，否则跑到一半才发现
    if isinstance(pipe, WholePipeline):
        brands = pipe.brand_names
    else:
        brands = {brand_of(n) for m in pipe.brands for n in m.names.values()} | {UNKNOWN}
    if brands - cls.keys():
        sys.exit(f"{cls_file} 里没有这些品牌：{sorted(brands - cls.keys())}")

    if args.full_read and isinstance(pipe, WholePipeline):
        pipe.read_side = 0
    run = predict_multi if args.multi else (lambda pp, im, c: pp(im, det_conf=c))
    t0, lines, empty = time.perf_counter(), [], []
    for p in imgs:
        img = p if isinstance(pipe, WholePipeline) else load_image(p)      # 方法二自己读图（大图按需解码）
        objs = run(pipe, img, args.conf)
        w, h = pipe.last_size if isinstance(pipe, WholePipeline) else img.shape[1::-1]
        rows = [to_line(p.stem, cls[o["brand"]], o["score"], o["box"], w, h) for o in sorted(objs, key=lambda o: -o["score"])]
        rows = [r for r in rows if r]
        lines += rows
        if not rows:
            empty.append(p.name)
    dt = time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(imgs)} 张图，{len(lines)} 个框，用时 {dt:.1f} 秒 → {out}")
    if empty:
        print(f"没有检出车的图片 {len(empty)} 张：{empty}")


if __name__ == "__main__":
    main()
