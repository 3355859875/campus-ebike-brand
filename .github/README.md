# campus-ebike-brand

校园电瓶车检测与品牌识别：在照片里框出每一辆电瓶车，并给出品牌（YADEA、AIMA、TAILG、NineBot、Luyuan、NIU、XDAO、SUNRA、JINJIAN、LIMA、Other、Unknown）。

本仓库只包含代码和训练配置。数据集、模型权重、实验结果和报告不在仓库里。

## 方法：两段式

```mermaid
flowchart LR
    I[整张照片] --> A[模型 A<br/>YOLO26n 单类<br/>框出每辆车]
    A --> C[按车框裁剪<br/>四周外扩 10%]
    C --> B[模型 B<br/>YOLO26n<br/>检测品牌特征]
    B --> V[按品牌投票]
    V --> O[车框 + 品牌 + 置信度<br/>Pascal VOC xml]
```

不直接训练一个多品牌检测器，原因有两个：同一品牌的不同车型外观差别很大，真正能区分品牌的只有车标、车身字样这类局部；而且很多车根本看不到品牌标志。所以拆成两段：

1. **模型 A**：在整张图上检测电瓶车，只有一个类别。
2. **模型 B**：在裁剪出的单辆车图上检测「品牌特征」，类名形如 `YADEA_F01`。每个特征属于一个品牌。
3. **投票**（`src/brand_vote.py`）：
   - 置信度低于 0.25 的特征不计；
   - 同一个特征只算一次，取它的最高置信度；
   - 按品牌把各特征的分数加总，分数最高的品牌就是结果；
   - 一个特征都没有，就输出 `Unknown`。
   - 输出置信度 = 模型 A 的框置信度 × 最高品牌分数占所有品牌分数之和的比例。

## 标注工具

`src/label_tool/` 是一个本地标注网页（FastAPI + 原生 HTML/JS），包含两个页面：

- `/`：车框审阅。总览全部图片，自动标出可疑的框（过小、重复、大框套小框、细长框），点开后可以微调。
- `/brand`：品牌特征标注，分三个视图。
  - **卡片墙**：用一个按键给每辆车定品牌，支持批量操作和撤销。
  - **框特征**：只能从这辆车所属品牌的特征里选，避免标错品牌。
  - **特征表**：管理所有特征。特征 ID 永久不变；新建时必须写说明；网页从已标的框里自动截取样例小图；特征可以合并、停用。标注按特征 ID 保存，导出训练集时才分配类号。

## 目录

```
src/
  predict.py          接口：-dir 图片目录 -model 模型目录 -out 输出目录 → 每张图一个 VOC xml
  pipeline.py         两段式流水线（模型目录里优先加载 OpenVINO，其次 ONNX，最后 .pt）
  brand_vote.py       投票规则（带自测：python src/brand_vote.py）
  eval_pipeline.py    在 val 上评估整条流水线：按品牌算 P、R、mAP50、mAP50-95，统计混淆和速度
  train.py            训练（Ultralytics），记录机器环境，结束后用 best.pt 重新评估
  plot_training.py    训练曲线和训练记录
  augment.yaml        模型 A 的训练 / 增强参数
  augment_brand_v1.yaml  模型 B 的训练 / 增强参数
  make_crops.py       车框 → 单辆车裁剪图
  export_brand.py     品牌特征标注 → YOLO 训练集
  export_voc.py       标注 → Pascal VOC xml
  report_figures.py   评估结果作图
  label_tool/         标注网页
```

## 数据组织（需自备）

```
data/                      模型 A 的数据集（YOLO 格式，单类 E-bike）
  data.yaml
  images/{train,val}/*.jpg
  labels/{train,val}/*.txt
data_brand/                由 make_crops.py 和标注网页生成
  crops/{train,val}/       单辆车裁剪图，命名为 <原图名>_b<框序号>.jpg
  裁剪清单.csv
  特征表.json              品牌列表和特征定义
  标注.json                每辆车的品牌和特征框
  yolo/                    export_brand.py 导出的模型 B 训练集
```

## 使用

需要 Python 3.12+，依赖用 [uv](https://github.com/astral-sh/uv) 管理：

```bash
uv sync

# 1. 标注
uv run python src/make_crops.py                     # 按车框生成裁剪图
uv run python src/label_tool/server.py              # 打开 http://127.0.0.1:8765 和 /brand
uv run python src/export_brand.py                   # 导出模型 B 的训练集

# 2. 训练（预训练权重放在 weights/，例如 weights/yolo26n.pt）
uv run python src/train.py --name det --data data/data.yaml --cfg src/augment.yaml --model weights/yolo26n.pt
uv run python src/train.py --name brand --data data_brand/yolo/data.yaml --cfg src/augment_brand_v1.yaml \
    --model weights/yolo26n.pt --epochs 200 --patience 40 --seed 42

# 3. 把两个 best.pt 分别复制成 <模型目录>/detect.pt 和 <模型目录>/brand.pt，然后：
uv run python src/predict.py -dir <图片目录> -model <模型目录> -out <输出目录>
uv run python src/eval_pipeline.py --model <模型目录> --out <评估输出目录>
```

输出的 xml 采用 labelImg 的 Pascal VOC 格式：`<name>` 是品牌，另外附一个 `<score>`（置信度）。

## 许可

[MIT](../LICENSE)
