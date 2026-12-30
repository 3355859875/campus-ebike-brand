# 代码说明

按流程分五块。命令都在项目根目录运行，依赖用 uv 管理（`uv sync`）。数据、权重、结果目录的约定见上一级的 README。

## 1. 数据与标注

| 文件 | 作用 |
| --- | --- |
| `label_tool/` | 本地标注网页（FastAPI + 原生 HTML/JS）。`/` 车框审阅，`/brand` 品牌特征标注 |
| `make_crops.py` | 按车框裁出单辆车（外扩 10%，长边 ≤ 1280），生成 `data/own_brand/crops/` 和裁剪清单 |
| `export_brand.py` | 品牌特征标注 → 模型 B 的 YOLO 训练集（Unknown 当背景图，少于 3 框的特征不作为类别） |
| `export_voc.py` | 标注 → Pascal VOC xml（交作业用的标注格式） |

```bash
uv run python src/label_tool/server.py      # http://127.0.0.1:8765 和 /brand
uv run python src/make_crops.py
uv run python src/export_brand.py
```

## 2. 训练

| 文件 | 作用 |
| --- | --- |
| `train.py` | 单卡训练（Ultralytics），记录机器环境，结束后用 best.pt 在 val 上重新评估，写 `summary.json` |
| `plot_training.py` | 训练曲线和 `训练记录.md` |
| `augment.yaml` | 模型 A 的训练 / 增强参数 |
| `augment_brand_v1.yaml` | 模型 B 的训练 / 增强参数（采用） |
| `build_merged.py` | 合并老师训练集和自己的标注：去重、剔除和考卷同图的，输出 `data/merged/`（找车 + 品牌两套） |
| `eda.py` | 数据体检：坏文件、框异常、重复图、同一张图的标注是否一致、类别分布 → `体检.json`、`重复图.csv` |
| `inventory.py` | 数据总清单：每张原图一行（来源、车数、品牌、用途、清洗、md5）→ `data/清单.csv` |
| `dedupe.py` | 重复图判定：指纹粗筛 + 彩色缩略图确认（只用指纹会把白底商品图误判成同一张） |
| `cv_labels.py` | 五折交叉验证（GPU）：每张图由没见过它的模型预测，用来找可疑标注、比较清洗前后 |
| `clean_labels.py` | 按交叉验证、重复图、文件名自动清洗标注 → `清洗清单.csv`、`补框.json`；`build_merged.py --clean` 套用 |
| `train_brand_cls.py` | 方法二的品牌模型：整车图 → 12 类 |
| `foundation_probe.py` | 冻结 DINOv3 / DINOv2 + 线性分类，先看大模型的特征够不够用 |
| `train_foundation.py` | 微调 DINOv3 认品牌（老师模型），五折和 `cv_labels.py` 相同 |
| `distill.py` | 用微调好的 DINOv3 教 YOLO26s（学生模型）；`--alpha 0` 是不用老师的对照 |
| `bench_steps.py` | 逐步叠加各项推理优化，各版本轮流计时；测速包会自动跑 |
| `student_to_pt.py` | 把 `distill.py` 的权重转成 Ultralytics 的 `cls-*.pt` |
| `eval_brand_swap.py` | 找车模型不变、只换品牌模型时，比较新旧两版并给出 95% 区间 |
| `eval_det_cv.py` | 找车模型的五折成绩（只看框） |
| `augment_brand.yaml` | 模型 B 的旧参数（对照组用过，留作复现） |

```bash
uv run python src/train.py --name det_s0 --seed 0      # 模型 A（默认数据和参数就是模型 A 的）
uv run python src/train.py --name brand_s0 --model weights/yolo26n.pt --data data/own_brand/yolo/data.yaml \
    --cfg src/augment_brand_v1.yaml --epochs 200 --patience 40 --seed 0
uv run python src/plot_training.py <训练结果目录>
```

## 3. 推理

| 文件 | 作用 |
| --- | --- |
| `pipeline.py` | 方法一流水线（找车部分两种方法共用）：读图转正 → 模型 A → 裁剪 → 模型 B → 投票。模型目录里按 OpenVINO > ONNX > PyTorch 找模型（`backend` 可强制指定）；放多个 `detect-*` / `brand-*` 时自动做多种子集成 |
| `pipeline_whole.py` | **方法二流水线（最终方案）**：按需解码读图 → 模型 A → 整车裁剪 → 品牌模型。模型目录里有 `cls*` 时 `predict.py`、`predict_txt.py` 自动用它 |
| `occlusion_heatmap.py` | 遮挡热力图：挡住哪里概率掉得多，就说明品牌模型依赖哪里 |
| `logo_cover_test.py` | 挡住人工标的车标 / 同样大小的别处，比较还能不能判对 |
| `brand_vote.py` | 投票规则（同一特征只算一次，按品牌求和取最大，没有特征 → Unknown），带自测 |
| `predict.py` | **课程接口**：`-dir -model -out`，每张图一个 VOC xml |
| `predict_txt.py` | 评测页要的 txt（`图片名 类别号 置信度 cx cy w h`），类别号按 `classes.txt`；`-multi` 每辆车交所有候选品牌 |
| `eval_txt.py` | 按评测页的规则（Pascal VOC 匹配）在本地给上面的 txt 打分 |

```bash
uv run python src/predict.py -dir <图片目录> -model weights/v3.0_int8 -out <输出目录> [-backend openvino]
```

模型目录的约定：

```
weights/final/          detect.pt、brand.pt，以及导出的 detect_openvino_model/、brand_openvino_model/
weights/final_int8/     INT8 量化的 OpenVINO 模型
weights/whole/          方法二：detect.pt、cls-s<种子>.pt × 3，以及 OpenVINO 模型
weights/v3.0_int8/      方法二 v3.0 的 INT8 版本（现在交的）
weights/whole_int8/     方法二 v2.0 的 INT8 版本
weights/ensemble/       detect-s<种子>.pt × 4、brand-s<种子>.pt × 4，以及各自的 OpenVINO 模型
weights/ensemble_int8/  集成的 INT8 版本
```

## 4. 部署与测速

| 文件 | 作用 |
| --- | --- |
| `export_openvino.py` | 模型目录里的 .pt → OpenVINO。默认 FP32（放回同一目录）；`--int8` 用 NNCF 训练后量化（校准只用训练集），放到 `<目录>_int8/` |
| `bench.py` | 测速：多个「模型方案:后端」逐张计时（分段 + 网络推理 + 接口口径），并和参考输出逐张比对；`--device cuda:0` 在 GPU 上测（只有 PyTorch） |
| `bench_compare.py` | 几台机器的测速结果放在一起：汇总表 + 报告的「速度对比」图 |
| `gpu_micro.py` | GPU 上只测模型 A 的前向（batch 1 / 8 × FP32 / FP16、GPU 实际计算时间、kernel 发射数），判断瓶颈在 GPU 还是主机 CPU |
| `sysinfo.py` | CPU 型号、核数、内存、库版本（Windows / Linux / macOS） |
| `make_bench_kit.py` | 打独立测速包 `dist/ebike_bench/`（代码 + 模型 + 图片 + 参考输出 + 钉死的依赖 + 一键脚本） |
| `bench_kit/` | 测速包的模板：`pyproject.toml`（Linux 走 PyTorch CPU 索引）、`run_bench.bat/.sh`、`run_predict.bat/.sh`、README |

```bash
uv run python src/export_openvino.py weights/whole
uv run --with "nncf>=2.14" python src/export_openvino.py weights/whole --int8
uv run python src/bench.py --limit 20                  # 本机测速
uv run python src/make_bench_kit.py                    # → dist/ebike_bench.zip
uv run python src/bench_compare.py --run "设备名|CPU|<bench 结果 json>" ... --out 结果/测速/测速对比_<日期>
```

## 5. 评估、报告与展示

| 文件 | 作用 |
| --- | --- |
| `eval_pipeline.py` | 在 val 上评估整条流水线：按品牌的 P、R、mAP50、mAP50-95（匹配和 AP 用 Ultralytics 的函数），混淆和速度 |
| `eval_seeds.py` | 多随机种子：逐个种子评估、按序号配对跑流水线、集成评估，并生成 `weights/ensemble/` |
| `report_data.py` | 为报告补算曲线和逐车数据（各模型的 PR / F1 曲线、每类 AP、逐车结果、逐张耗时） |
| `report_figures.py` | 旧报告（方法一）的图 |
| `report_data_whole.py` | 现报告（方法二）的分析数据：混淆、错误构成、按大小和概率分组、重复抽样区间 |
| `report_figures_whole.py` | 现报告的统计图（矢量 PDF） |
| `report_photos_whole.py` | 现报告的流程图（SVG，中英文）和照片类的图，用 Chrome 转 PDF |
| `demo/` | 展示 Demo：`server.py`（FastAPI，`/api/predict` 返回每一步的中间结果）+ `static/`（原生网页） |

```bash
uv run python src/eval_pipeline.py --model weights/final --out 结果/方法一/流水线评估_<日期> [--backend openvino]
uv run python src/eval_seeds.py --out 结果/训练/多种子评估_<日期>
uv run python src/demo/server.py                      # http://127.0.0.1:8770
```
