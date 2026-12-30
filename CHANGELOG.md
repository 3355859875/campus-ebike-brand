# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `eda.py`: dataset audit covering broken files, box problems, duplicates and label conflicts.
- `dedupe.py`: duplicate detection that confirms fingerprint matches with a colour comparison. The old fingerprint-only rule merged different product photos on white backgrounds.
- `cv_labels.py`, `clean_labels.py`: five-fold cross-validation to find and fix unreliable labels without manual review.
- `foundation_probe.py`, `train_foundation.py`: tests of large pretrained vision models as brand classifiers.
- English README.

### Changed
- Brand models run through OpenVINO directly. Predictions are identical on the 66 validation photos, and time per photo drops from 123 ms to 89 ms on an Apple M4 (INT8).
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
