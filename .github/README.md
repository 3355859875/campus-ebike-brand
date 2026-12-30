# campus-ebike-brand

English | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](../pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](../LICENSE)

Find every electric bike in a campus photo and name its brand. The output is one Pascal VOC XML file per photo, with a box, a brand and a score for each bike.

There are 12 classes: ten brands (YADEA, AIMA, TAILG, NineBot, Luyuan, NIU, XDAO, SUNRA, JINJIAN, LIMA), `Other` for any other brand, and `Unknown` when the brand cannot be told.

This repository holds code and training configuration only. Photos, labels, model weights and experiment outputs are not included.

## How it works

```mermaid
flowchart LR
    I[Photo] --> A[YOLO26n<br/>finds each bike]
    A --> C[Whole-bike crop<br/>+10% margin, padded square]
    C --> B[3 × YOLO26s-cls<br/>averaged probabilities]
    B --> O[Box + brand + score<br/>Pascal VOC XML]
```

1. **Find the bikes.** A single-class YOLO26n detector runs on the photo. Large JPEGs are decoded at reduced size to save time.
2. **Crop.** Each box is enlarged by 10% and padded to a square, so the front and rear of the bike are never cut off.
3. **Name the brand.** Three classifiers trained with different seeds look at the whole bike, and their probabilities are averaged. The final score is box confidence × brand probability.

The classifiers are trained with brand names only. Nobody marks where the logo is. During training they also learn from a much larger teacher, a DINOv3 ViT-B/16 fine-tuned on the same data. The teacher is not needed at inference time, so it adds no cost.

An earlier version (v1.0) detected hand-labelled logos and voted. It is still supported: `predict.py` picks the method from the files in the model directory.

## Results

All rows use the same 531 photos (678 bikes), which were not used for training or for choosing models. One photo was later found to duplicate a training photo; removing it changes the scores by at most 0.001.

| Version | Training bikes | Brand correct | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| v1.0, logo detection + voting | 978 | 51.0% | 0.300 | 0.193 |
| Whole bike, same data as v1.0 | 978 | 40.5% | 0.203 | 0.130 |
| v2.0, whole bike, merged data (OpenVINO INT8) | 3,178 | 66.1% | 0.569 | 0.407 |
| **v3.0, cleaned labels + teacher (OpenVINO INT8)** | 3,540 | **68.7%** | **0.641** | **0.458** |

- Most of the gain comes from more data. With the same 978 bikes, looking at the whole bike was worse than looking for logos.
- v3.0 uses the same network size as v2.0. In cross-validation on two folds (1,446 bikes, single model), brand accuracy went from 62.9% to 66.9% with the new training recipe and cleaned labels, and to 68.5% with the teacher added. The teacher itself reaches 73.6%.
- The classifiers learned to look at logos by themselves. When the logo was covered, 34.5% of the previously correct bikes stayed correct; when an equally large area elsewhere was covered, 98.6% did.
- On an Intel i5-14600KF the submitted INT8 version takes 72 ms per photo, against 155 ms for v1.0. Starting from plain PyTorch code (232 ms), OpenVINO saves 63 ms, reduced-size JPEG decoding 47 ms, shared preprocessing 9 ms, running the three classifiers concurrently 14 ms and INT8 27 ms. `src/bench_steps.py` reproduces this breakdown.
- INT8 does not help on an Apple M4 (107 ms, against 90 ms for FP32), because OpenVINO still runs the convolutions in floating point there.
- One of the 531 photos was later found to duplicate a training photo that the first duplicate check had missed.

## Quick start

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/3355859875/campus-ebike-brand.git
cd campus-ebike-brand
uv sync
```

Put your trained models in one directory:

```
weights/whole/
  detect.pt                      # bike detector
  cls-s0.pt  cls-s1.pt  cls-s2.pt  # brand classifiers, one or more
```

Then run:

```bash
# optional: export to OpenVINO; it is used automatically when present
uv run python src/export_openvino.py weights/whole
uv run python src/predict.py -dir photos/ -model weights/whole -out output/
```

The web demo shows the boxes, the probability of each brand, and a heat map of where the classifier is looking:

```bash
uv run python src/demo/server.py    # http://127.0.0.1:8770
```

## Train on your own data

| Step | Script |
| --- | --- |
| Audit the data: broken files, bad boxes, duplicates, conflicting labels | `src/eda.py` |
| Merge sources, remove duplicates, build crops | `src/build_merged.py` |
| Find suspicious labels with five-fold cross-validation | `src/cv_labels.py`, `src/clean_labels.py` |
| Train the detector | `src/train.py` |
| Train plain brand classifiers | `src/train_brand_cls.py` |
| Fine-tune the DINOv3 teacher | `src/train_foundation.py` |
| Train the final classifiers with the teacher, convert to `cls-*.pt` | `src/distill.py`, `src/student_to_pt.py` |
| Score predictions (mAP50, mAP50-95, brand accuracy) | `src/predict_txt.py`, `src/eval_txt.py` |
| Heat maps and the logo-covering test | `src/occlusion_heatmap.py`, `src/logo_cover_test.py` |
| CPU benchmark and a portable benchmark kit | `src/bench.py`, `src/make_bench_kit.py` |

[`src/README.md`](../src/README.md) describes every script (in Chinese). The data-building scripts expect the folder names used in this project; adjust the paths at the top of each file for your own data.

## Versions

See [CHANGELOG.md](../CHANGELOG.md). Each release has a git tag, so `git switch --detach v2.0` returns to v2.0.

## Limitations

- Brands with few training photos (SUNRA, JINJIAN, LIMA) are recognised poorly.
- `Other` and `Unknown` are often confused, and people disagree on them too.
- When the logo is hidden, about two thirds of the bikes that were correct are no longer recognised. v3.0 depends on logos more than v2.0 did.

## License

The code is released under the [MIT License](../LICENSE). It depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0; check its terms before redistributing a combined work or offering it as a service. Training the teacher needs DINOv3 weights, which are not included here and come under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
