"""训练「看整车判断品牌」的分类模型（两段式的第二段，替代检测品牌特征的模型 B）。

  python src/train_brand_cls.py --data <数据目录> --name <名字> [--model yolo26n-cls.pt] [--seed 0]

数据目录：train/<品牌>/*.jpg、val/<品牌>/*.jpg，图片是车框外扩 10% 后补成正方形的裁剪图。
补成正方形是因为 Ultralytics 分类推理会做中心裁剪，长方形的车会被切掉车头或车尾（车标常在那里）。
val 只用来选最好的一轮。
"""

import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--project", default="runs")
    a = ap.parse_args()
    YOLO(a.model).train(data=a.data, name=a.name, project=a.project, seed=a.seed, epochs=a.epochs, imgsz=a.imgsz,
                        patience=20, batch=64, workers=6, device=0, scale=0.4, fliplr=0.5, dropout=0.2,
                        optimizer="AdamW", lr0=0.001, plots=False, verbose=False)
