"""把 distill.py 存的学生权重（.pth）转成 Ultralytics 的 cls.pt，之后和普通的品牌模型一样用、一样导出 OpenVINO。

  python student_to_pt.py <任一 12 类的 cls.pt，只借结构> <学生.pth> <输出 cls-s0.pt>
"""

import sys

import torch
from ultralytics import YOLO

from foundation_probe import CLASSES


def main() -> None:
    arch, src, dst = sys.argv[1:4]
    m = YOLO(arch)
    assert [m.names[i] for i in range(12)] == sorted(CLASSES), f"类别顺序不同：{m.names}"
    sd = {k[4:]: v.float() if v.is_floating_point() else v for k, v in torch.load(src, map_location="cpu").items() if k.startswith("net.")}
    m.model.float().load_state_dict(sd, strict=True)
    m.model.half()
    ck = {k: v for k, v in m.ckpt.items() if k in ("version", "license", "docs")} if m.ckpt else {}
    args = {k: v for k, v in (m.ckpt or {}).get("train_args", {}).items() if k in ("task", "imgsz")}
    torch.save({**ck, "model": m.model, "ema": None, "optimizer": None, "epoch": -1, "train_args": args}, dst)
    print(dst, "已写入")


if __name__ == "__main__":
    main()
