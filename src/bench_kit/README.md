# 电瓶车品牌识别 · CPU 测速包

在一台新电脑（例如 Intel i5-14600KF）上测整条流水线的速度，并确认换了 CPU 之后识别结果没变。不需要显卡，也不需要事先装 Python。

## 一、准备（只做一次）

需要能上网，第一次会下载 Python 3.12 和依赖（约 300–400 MB，主要是 PyTorch CPU 版和 OpenVINO）。

**Windows**：打开 PowerShell，运行下面这行装 uv（Python 环境管理工具），装完**关掉 PowerShell 重新打开**：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux**：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 二、测速

把整个 `ebike_bench` 文件夹解压到一个**路径里没有中文和空格**的地方（例如 `D:\ebike_bench`），然后：

- **Windows**：双击 `run_bench.bat`（或在命令行里运行它）。
- **Linux**：`bash run_bench.sh`

第一次会先装依赖，之后依次测 5 个方案，每个方案 66 张图，全部跑完大约几分钟。结束后终端会打印一张表，同时保存到 `results\bench_<CPU 型号>_<时间>.md` 和 `.json`。**把这两个文件发给我**就行。

测之前建议：插上电源、关掉其他占 CPU 的程序（浏览器视频、游戏、下载），Windows 电源模式选「最佳性能」。

### 5 个方案

| 方案 | 说明 |
| --- | --- |
| `final:pt` | 单模型，PyTorch（对照用） |
| `final:openvino` | 单模型，OpenVINO FP32 |
| `final_int8:openvino` | 单模型，OpenVINO INT8 量化（模型小 3 倍；在支持 VNNI 指令的 Intel CPU 上通常更快） |
| `ensemble:openvino` | 4 个随机种子集成，OpenVINO FP32（精度更稳，慢约 3 倍） |
| `ensemble_int8:openvino` | 4 个随机种子集成，INT8 |

### 表里的列

- **每张均值 / 中位数 / P90**：逐张计时（读图 + 模型 A + 裁剪 + 模型 B + 投票），单位毫秒。
- **读图 / 模型 A / 裁剪+模型 B**：分段均值。模型 B 对每辆车跑一次，所以车多的图更慢。
- **接口口径**：像课程接口那样整体跑一遍（读图、推理、写 xml）的平均每张耗时，最接近老师测速的方式。
- **与参考一致**：和打包机器（Apple M4）上的输出逐张比对，车框 IoU ≥ 0.9 且品牌相同算一致。OpenVINO 在不同 CPU 上数值有极小差别，个别处于阈值边缘的框可能不一致，属正常；如果大面积不一致，说明环境有问题。

### 可选参数

```
run_bench.bat --limit 20                                 只用前 20 张，快速试一下
run_bench.bat --configs final:openvino final_int8:openvino   只测指定方案
run_bench.bat --threads 6                                只用 6 个线程（14600KF 有 6 个性能核 + 8 个能效核，可以对比一下）
```

## 三、试一下课程接口（可选）

- **Windows**：`run_predict.bat`（默认单模型 `final`），或 `run_predict.bat final_int8`
- **Linux**：`bash run_predict.sh final_int8`

对 `images\` 里的 66 张图识别，每张输出一个 VOC xml 到 `output\<方案>\`，`<name>` 是品牌，`<score>` 是置信度。直接调用的写法：

```
uv run python src/predict.py -dir <图片目录> -model models/final -out <输出目录> -device cpu
```

## 目录

```
src/          pipeline.py（两段式流水线）、brand_vote.py（投票）、predict.py（课程接口）、bench.py（测速）、sysinfo.py
models/       final、final_int8、ensemble、ensemble_int8（OpenVINO 模型；final 里另有 PyTorch 的 .pt）
images/       验证集 66 张原图（只用于测速，不要外传）
reference/    打包机器上每个方案的输出，用来比对
results_参考机/  打包机器（Apple M4）自己的测速结果，可以对照
```

## 常见问题

- **`uv sync` 很慢或失败**：多半是网络问题。依赖版本在 `uv.lock` 里钉死了，要能访问 PyPI（Linux 还要能访问 download.pytorch.org）。慢的话多等一会儿，或者换个网络 / 开代理后重试。
- **`run_bench.bat` 一闪而过**：在命令行窗口里运行它，看报错信息。
- **想重新测**：直接再运行一次，每次的结果文件名带时间，不会覆盖。
