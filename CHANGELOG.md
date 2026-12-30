# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `bench_steps.py`: interleaved timing of each inference optimization, plus per-layer kernel types. The benchmark kit runs it automatically.
- Moved all datasets under `data/` (`own`, `own_brand`, `teacher_train`, `teacher_val`, `test`, `merged`); script defaults follow. `src/inventory.py` lists every image in one CSV.

## [3.0] - 2026-12-30

On the 531 held-out photos, brand accuracy went from 66.4% to 69.2% and mAP50 from 0.576 to 0.643 (PyTorch, same detector and same network size as 2.0).

### Added
- `train_foundation.py`, `distill.py`, `student_to_pt.py`: fine-tune DINOv3 as a teacher and train the YOLO26s brand classifiers with it.
- `eda.py`: dataset audit covering broken files, box problems, duplicates and label conflicts.
- `dedupe.py`: duplicate detection that confirms fingerprint matches with a colour comparison. The old fingerprint-only rule merged different product photos on white backgrounds.
- `cv_labels.py`, `clean_labels.py`: five-fold cross-validation to find and fix unreliable labels without manual review.
- `foundation_probe.py`, `eval_det_cv.py`, `eval_brand_swap.py`: evaluation tools.
- `predict_txt.py -full-read`: decode photos at full size.
- English README.

### Changed
- Brand models run through OpenVINO directly. Predictions are identical on the 66 validation photos, and time per photo drops from 123 ms to 89 ms on an Apple M4 (INT8, same model before and after).
- The brand classifiers use label smoothing and weight averaging, and train on all 3,540 merged bikes. Their probabilities are better calibrated.
- The benchmark kit installs its own environment and records the machine configuration.

## [2.0] - 2026-12-30

### Added
- Whole-bike brand classification with three averaged YOLO26s classifiers, now the default method.
- Merged training data builder, text-format prediction and scoring, occlusion heat maps and the logo-covering test.
- Reduced-size JPEG decoding for large photos.
- Method switch and heat maps in the web demo.

## [1.0] - 2026-12-08

### Added
- Two-stage pipeline: bike detection, logo detection and brand voting.
- Labelling web tool, OpenVINO export, CPU and GPU benchmarks, web demo.
