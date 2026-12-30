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

The classifiers are trained with brand names only. Nobody marks where the logo is.

An earlier version (v1.0) detected hand-labelled logos and voted. It is still supported: `predict.py` picks the method from the files in the model directory.

## Results

All rows use the same 531 photos (678 bikes) that were held out from training.

| Version | Training bikes | Brand correct | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| v1.0, logo detection + voting | 978 | 51.0% | 0.300 | 0.193 |
| Whole bike, same data as v1.0 | 978 | 40.5% | 0.203 | 0.130 |
| **v2.0, whole bike, merged data (OpenVINO INT8)** | 3,178 | **66.1%** | **0.569** | **0.407** |

- Most of the gain comes from more data. With the same 978 bikes, looking at the whole bike was worse than looking for logos.
- The classifiers learned to look at logos by themselves. When the logo was covered, 54.7% of the previously correct bikes stayed correct; when an equally large area elsewhere was covered, 99.2% did.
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
| Train the brand classifiers | `src/train_brand_cls.py` |
| Score predictions (mAP50, mAP50-95, brand accuracy) | `src/predict_txt.py`, `src/eval_txt.py` |
| Heat maps and the logo-covering test | `src/occlusion_heatmap.py`, `src/logo_cover_test.py` |
| CPU benchmark and a portable benchmark kit | `src/bench.py`, `src/make_bench_kit.py` |

[`src/README.md`](../src/README.md) describes every script (in Chinese). The data-building scripts expect the folder names used in this project; adjust the paths at the top of each file for your own data.

## Versions

See [CHANGELOG.md](../CHANGELOG.md). Each release has a git tag, so `git switch --detach v2.0` returns to that version.

## Limitations

- Brands with few training photos (SUNRA, JINJIAN, LIMA) are recognised poorly.
- `Other` and `Unknown` are often confused, and people disagree on them too.
- Probabilities between 0.90 and 0.97 are over-confident: about 69% of those bikes are correct.

## License

The code is released under the [MIT License](../LICENSE). It depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0; check its terms before redistributing a combined work or offering it as a service.
