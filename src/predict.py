"""课程要求的接口：对一个目录里的图片框出电瓶车并给出品牌，每张图输出一个 Pascal VOC xml（labelImg 格式）。

  python3 src/predict.py -dir <图片目录> -model <模型目录> -out <输出目录> [-conf 0.25] [-device cpu] [-backend auto]

<模型目录> 里放两个模型：detect（模型 A，框车），加上 brand（方法一，找车标）或 cls（方法二，看整车），
每个可以是 OpenVINO 目录（detect_openvino_model/）、ONNX（detect.onnx）或 PyTorch（detect.pt），按这个顺序优先；
也可以是多个种子的集成（detect-s0_openvino_model/、detect-s1_openvino_model/……），见 src/pipeline.py。
xml 里 <name> 是品牌（YADEA、AIMA、TAILG、NineBot、Luyuan、NIU、XDAO、SUNRA、JINJIAN、LIMA、Other、Unknown），
另外多写一个 <score>（labelImg 会忽略它，算 mAP 时可以用）。
"""

import argparse
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import IMG_EXTS, load_image  # noqa: E402
from pipeline_whole import WholePipeline, open_pipeline  # noqa: E402


def run_file(pipe, path: Path, conf: float) -> tuple[list[dict], int, int]:
    """识别一个图片文件，返回 (车, 原图宽, 原图高)。"""
    if isinstance(pipe, WholePipeline):
        return pipe(path, det_conf=conf), *pipe.last_size
    img = load_image(path)
    return pipe(img, det_conf=conf), img.shape[1], img.shape[0]


def write_voc(path: Path, img_path: Path, w: int, h: int, objs: list[dict]) -> None:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = img_path.parent.name
    ET.SubElement(root, "filename").text = img_path.name
    ET.SubElement(root, "path").text = str(img_path)
    ET.SubElement(ET.SubElement(root, "source"), "database").text = "Unknown"
    size = ET.SubElement(root, "size")
    for k, v in (("width", w), ("height", h), ("depth", 3)):
        ET.SubElement(size, k).text = str(v)
    ET.SubElement(root, "segmented").text = "0"
    for o in objs:
        ob = ET.SubElement(root, "object")
        ET.SubElement(ob, "name").text = o["brand"]
        ET.SubElement(ob, "pose").text = "Unspecified"
        ET.SubElement(ob, "truncated").text = "0"
        ET.SubElement(ob, "difficult").text = "0"
        if "score" in o:  # 真值（src/export_voc.py）没有分数
            ET.SubElement(ob, "score").text = f"{o['score']:.4f}"
        bb = ET.SubElement(ob, "bndbox")
        x1, y1, x2, y2 = o["box"]
        for k, v in (("xmin", x1), ("ymin", y1), ("xmax", x2), ("ymax", y2)):
            ET.SubElement(bb, k).text = str(int(round(v)))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="校园电瓶车检测与品牌识别：输出 VOC xml")
    ap.add_argument("-dir", required=True, help="图片目录")
    ap.add_argument("-model", required=True, help="模型目录（里面有 detect 和 brand / cls 两个模型）")
    ap.add_argument("-out", required=True, help="输出 xml 的目录")
    ap.add_argument("-conf", type=float, default=0.25, help="模型 A 的框置信度阈值")
    ap.add_argument("-device", default=None, help="cpu / 0 / mps，默认自动")
    ap.add_argument("-backend", default="auto", choices=["auto", "openvino", "onnx", "pt"],
                    help="模型格式，默认按 OpenVINO > ONNX > PyTorch 自动选")
    args = ap.parse_args()

    src, out = Path(args.dir), Path(args.out)
    imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        sys.exit(f"{src} 里没有图片")
    out.mkdir(parents=True, exist_ok=True)
    pipe = open_pipeline(args.model, device=args.device, backend=args.backend)

    t0, n_obj = time.perf_counter(), 0
    for p in imgs:
        objs, w, h = run_file(pipe, p, args.conf)
        write_voc(out / f"{p.stem}.xml", p, w, h, objs)
        n_obj += len(objs)
    dt = time.perf_counter() - t0
    print(f"{len(imgs)} 张图，{n_obj} 辆车，用时 {dt:.1f} 秒（每张 {dt / len(imgs) * 1000:.0f} 毫秒，含读图和写 xml）→ {out}")


if __name__ == "__main__":
    main()
