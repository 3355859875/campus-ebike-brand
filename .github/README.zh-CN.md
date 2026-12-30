# campus-ebike-brand

[English](README.md) | 简体中文

校园电瓶车检测与品牌识别：在照片里框出每一辆电瓶车，并给出品牌（YADEA、AIMA、TAILG、NineBot、Luyuan、NIU、XDAO、SUNRA、JINJIAN、LIMA、Other、Unknown）。

本仓库只包含代码和训练配置。数据集、模型权重、实验结果和报告不在仓库里。

## 方法二（v3.0，当前方案）：看整车

先用 YOLO26n 框出每辆车，把整辆车裁成 512 的正方形，再由 3 个 YOLO26s 分类模型（不同随机种子，概率取平均）直接判断 12 类品牌。训练时只给品牌答案，不标车标位置，所以只带品牌标签的数据也能用。v3.0 起先自动清洗标注，训练时再由微调过的 DINOv3 当教师，使用时不需要教师，速度不变。实现见 `src/pipeline_whole.py`，`predict.py` 按模型目录里有没有 `cls*` 自动选方法。

同一份 531 张 / 678 辆的照片（没有用于训练和选模型；后来发现有 1 张和训练图相同）：

| 方案 | 训练车数 | 品牌判对 | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| 方法一（v1.0，找车标） | 978 | 51.0% | 0.300 | 0.193 |
| 看整车，数据不变 | 978 | 40.5% | 0.203 | 0.130 |
| 方法二 v2.0（合并数据，OpenVINO INT8） | 3178 | 66.1% | 0.569 | 0.407 |
| **方法二 v3.0（清洗标注 + 教师，OpenVINO INT8）** | 3540 | **68.7%** | **0.641** | **0.458** |

提升主要来自数据，不是做法本身。遮挡实验（`occlusion_heatmap.py`、`logo_cover_test.py`）显示，模型自己学会了看车标：盖住车标后，原本判对的车只剩 34.5% 还能判对，盖住同样大小的别处则有 98.6%。

速度：i5-14600KF 上提交的 INT8 版每张 72 ms，v1.0 为 155 ms；从 PyTorch 基本写法的 232 ms 开始逐步优化，拆分见 `src/bench_steps.py`。

以下是方法一的说明。

## 方法一：两段式找车标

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

## 多种子集成

小验证集上单个随机种子的结果波动很大（本项目同一组参数换种子，按品牌 mAP50 在 0.41–0.51 之间）。`pipeline.py` 支持把多个种子的模型合起来用：模型目录里放 `detect-*`、`brand-*` 多个模型即可。

- 模型 A：各模型的框按 IoU ≥ 0.55 聚类，坐标按置信度加权平均，置信度 = 各模型之和 ÷ 模型数（没检出按 0 算）。
- 模型 B：每个特征在每个模型里取最高置信度，再对模型求平均，然后照常投票。

## 部署：OpenVINO

`export_openvino.py` 把模型导出成 OpenVINO（FP32，或用 NNCF 做 INT8 训练后量化，校准只用训练集）。流水线会优先加载 OpenVINO 模型。`bench.py` 在 CPU 上逐张计时并和参考输出比对；`make_bench_kit.py` 打一个可以拷到其他电脑（Windows / Linux）一键测速的包，依赖由 `uv.lock` 钉死，Linux 上 PyTorch 用 CPU 版。

## 结果（v1.0）

验证集 66 张图 / 129 辆车，没有单独的测试集。最终采用**单模型 OpenVINO INT8**：

| 方案 | 品牌 mAP50 | 品牌 mAP50-95 | 品牌判对 | i5-14600KF | Apple M4 |
| --- | --- | --- | --- | --- | --- |
| 单模型 · PyTorch | 0.427 | 0.359 | 98 / 129 | 268 ms | 160 ms |
| 单模型 · OpenVINO FP32 | 0.471 | 0.382 | 100 / 129 | 199 ms | 127 ms |
| **单模型 · OpenVINO INT8（采用）** | **0.509** | **0.407** | **99 / 129** | **159 ms** | 144 ms |
| 4 + 4 集成 · OpenVINO INT8 | 0.494 | 0.428 | 99 / 129 | 254 ms | 373 ms |

耗时是每张图的端到端时间（读图 + 两个模型 + 投票）。几点观察：

- 4 个随机种子下，找车很稳（mAP50-95 0.788 ± 0.012），品牌 mAP50 波动较大（0.457 ± 0.044）。不同方案之间的精度差别在这个波动范围内。
- INT8 在 Intel / AMD 上加速；在 Apple M4 上 OpenVINO 仍用浮点算卷积，反而更慢。
- 在 RTX 4090 服务器（主机 CPU 为鲲鹏 920）上，端到端每张 391 ms：一次前向 GPU 只算 2.45 ms，但主机 CPU 要发射约 420 个 kernel，耗时约 19 ms，见 `gpu_micro.py`。

## 展示 Demo

`src/demo/`：FastAPI 后端 + 原生网页。上传一张照片，可以逐步查看模型 A 的框、裁剪范围、模型 B 检出的品牌特征和投票过程，切换单模型 / 集成、OpenVINO / PyTorch，调整两个阈值。

```bash
uv run python src/demo/server.py      # http://127.0.0.1:8770
```

## 目录

每个脚本的作用和用法见 [`src/README.md`](../src/README.md)。按流程分为：

- **数据与标注**：`label_tool/`、`make_crops.py`、`export_brand.py`、`export_voc.py`
- **训练**：`train.py`、`plot_training.py`、`augment*.yaml`
- **推理**：`pipeline.py`、`brand_vote.py`、`predict.py`（课程接口）
- **部署与测速**：`export_openvino.py`、`bench.py`（CPU / GPU）、`bench_compare.py`、`gpu_micro.py`、`sysinfo.py`、`make_bench_kit.py`、`bench_kit/`
- **评估、报告与展示**：`eval_pipeline.py`、`eval_seeds.py`、`report_data.py`、`report_figures.py`、`demo/`

## 数据组织（需自备）

```
data/own/                  模型 A 的数据集（YOLO 格式，单类 E-bike）
  data.yaml
  images/{train,val}/*.jpg
  labels/{train,val}/*.txt
data/own_brand/            由 make_crops.py 和标注网页生成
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
uv run python src/train.py --name det --data data/own/data.yaml --cfg src/augment.yaml --model weights/yolo26n.pt
uv run python src/train.py --name brand --data data/own_brand/yolo/data.yaml --cfg src/augment_brand_v1.yaml \
    --model weights/yolo26n.pt --epochs 200 --patience 40 --seed 42

# 3. 把两个 best.pt 分别复制成 <模型目录>/detect.pt 和 <模型目录>/brand.pt，然后：
uv run python src/export_openvino.py <模型目录>              # 可选：导出 OpenVINO，之后自动优先使用
uv run python src/predict.py -dir <图片目录> -model <模型目录> -out <输出目录>
uv run python src/eval_pipeline.py --model <模型目录> --out <评估输出目录>
```

输出的 xml 采用 labelImg 的 Pascal VOC 格式：`<name>` 是品牌，另外附一个 `<score>`（置信度）。

## 许可

[MIT](../LICENSE)
