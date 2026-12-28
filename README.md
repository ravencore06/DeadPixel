# DeadPixel

A reproducible benchmark framework for evaluating **cross-split data leakage detection** in computer vision datasets under controlled image transformations.

## Overview

Data leakage between `train` and `test`/`val` splits artificially inflates computer vision evaluation metrics, and simple deduplication checks fail when leaked images undergo common transformations such as resizing, JPEG re-encoding, or cropping. **DeadPixel** provides:

- **Dataset scanning & manifest generation** (`deadpixel.core.dataset`): Validates image readability, extracts metadata (`width`, `height`, `format`, `mode`), computes file SHA-256 digests, and assigns stable split-scoped `image_id`s.
- **Controlled contamination injection** (`deadpixel.contamination`): Injects exact and transformed duplicates (`exact`, `crop`, `resize`, `rotate`, `brightness`, `jpeg_compression`) from `train` into `test` while tracking full pair-level ground truth.
- **Leakage detectors** (`deadpixel.detection`):
  - **SHA-256**: Exact byte-level duplicate detection.
  - **pHash**: 64-bit perceptual hashing via `ImageHash` using Hamming distance.
  - **ResNet-18**: 512-D deep feature embeddings via pretrained `torchvision` ResNet-18 (`ResNet18_Weights.DEFAULT`) and cosine similarity (runs on CPU).
- **Full-pair evaluation & sensitivity analysis** (`deadpixel.evaluation`, `scripts/`): Evaluates all cross-split pairs with precision, recall, specificity, accuracy, F1-score, per-transformation recall, and threshold sensitivity curves.

---

# Workflow:
[![Architecture diagram of ravencore06/deadpixel](https://gitdiagram.com/ravencore06/deadpixel/diagram.png)](https://gitdiagram.com/ravencore06/deadpixel?utm_source=readme&utm_medium=picture)
<img width="5708" height="5100" alt="ravencore06-DeadPixel-diagram" src="https://github.com/user-attachments/assets/1392b89d-a190-4571-9675-d808b971f038" />


[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/ravencore06/deadpixel?utm_source=readme&utm_medium=badge)
## Project Structure

```text
deadpixel/
├── deadpixel/
│   ├── cli.py                  # CLI entry point for dataset manifest generation
│   ├── inspect_predictions.py  # Quick inspection script for ResNet-18 similarities
│   ├── core/                   # Dataset scanning and manifest dataclasses
│   ├── contamination/          # Controlled image transformations & ground truth I/O
│   ├── detection/              # SHA-256, pHash, ResNet-18 embeddings & cosine similarity
│   └── evaluation/             # Cross-split pair labeling and binary classification metrics
├── scripts/
│   ├── download_cifar10.py     # Downloads CIFAR-10 via torchvision
│   ├── prepare_cifar10.py      # Builds 1,200-image balanced subset (100 train, 20 test/class)
│   ├── run_cifar10_experiment.py # Injects 40 controlled leakages across 4 transformations
│   ├── run_benchmark.py        # Benchmarks SHA-256, pHash, and ResNet-18 on CPU
│   ├── analyze_transformations.py # Summarizes per-transformation detection counts
│   ├── threshold_sensitivity.py   # Sweeps pHash and ResNet-18 thresholds
│   └── generate_plots.py       # Generates comparison and sensitivity plots
├── docs/
│   ├── figures/                # Generated PNG benchmark & sensitivity charts
│   └── research_report.md      # Full experimental report, findings, and limitations
├── tests/                      # Pytest unit test suite
└── pyproject.toml
```

---

## Installation (Windows & CPU)

DeadPixel runs cleanly on Windows using CPU-only PyTorch (`torch` + `torchvision`).

```powershell
# 1. Create and activate an isolated environment (Python >= 3.11)
conda create -n deadpixel-cv python=3.12 -y
conda activate deadpixel-cv

# 2. Install CPU PyTorch & torchvision (or standard pip wheels on CPU systems)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install DeadPixel in editable mode (with pytest for development)
pip install -e ".[dev]"
```

> [!NOTE]
> The first ResNet-18 run downloads pretrained `ResNet18_Weights.DEFAULT` weights via `torchvision` if they are not already cached locally.

---

## Usage

### 1. Scan a Dataset via CLI

```powershell
deadpixel path\to\dataset --output results\manifest.json
```

The dataset directory should follow a split-based layout (`train/`, `test/`, and/or `val/` with optional class subdirectories).

### 2. Reproduce the CIFAR-10 Benchmark

```powershell
# Download CIFAR-10 and create the 1,200-image subset (100 train + 20 test per class)
python scripts/download_cifar10.py
python scripts/prepare_cifar10.py

# Inject 40 controlled leakages (10 classes x 4 transformations)
python scripts/run_cifar10_experiment.py

# Run SHA-256, pHash, and ResNet-18 benchmark on CPU
python scripts/run_benchmark.py

# Analyze detection breakdown by transformation
python scripts/analyze_transformations.py

# Run threshold sensitivity sweep for pHash and ResNet-18
python scripts/threshold_sensitivity.py

# Generate comparison charts into docs/figures/
python -m scripts.generate_plots
```

### 3. Run Unit Tests

```powershell
pytest -q
```

---

## Methodology

1. **Dataset Construction**: A balanced 10-class CIFAR-10 subset (`1,000` training images, `200` original test images; `32×32` PNG) is seeded (`SEED = 42`).
2. **Controlled Contamination**: One training image per class is sampled and injected into `test/<class>/` under four transformations (`exact`, `crop` at 80% center, `resize` to 75%, `jpeg_compression` at quality 70), yielding `40` ground-truth leakage pairs (`1,240` total images).
3. **Exhaustive Cross-Split Evaluation**: All `1,000 × 240 = 240,000` cross-split pairs are evaluated (same-split pairs are excluded) against `40` positive leakage pairs and `239,960` negative pairs.

---

## Benchmark Results (CIFAR-10, Windows CPU)

### Overall Performance (`240,000` Cross-Split Pairs)

| Method | Threshold | Runtime (CPU) | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SHA-256** | `exact` | 0.153 s | 10 | 0 | 30 | 1.0000 | 0.2500 | 0.4000 |
| **pHash** | `<= 8` (Hamming) | 1.063 s | 30 | 0 | 10 | 1.0000 | 0.7500 | **0.8571** |
| **ResNet-18** | `>= 0.95` (Cosine) | 32.109 s | 13 | 1 | 27 | 0.9286 | 0.3250 | 0.4815 |
| **ResNet-18 (tuned)** | `>= 0.92` (Cosine) | ~32.27 s | 29 | 5 | 11 | 0.8529 | 0.7250 | 0.7838 |

### Detection Rate by Transformation (`10` Pairs Each)

| Transformation | SHA-256 (`exact`) | pHash (`t=8`) | ResNet-18 (`t=0.95`) | ResNet-18 (`t=0.92`) |
| :--- | :---: | :---: | :---: | :---: |
| `exact` | **10/10** | **10/10** | **10/10** | **10/10** |
| `resize` (75%) | 0/10 | **10/10** | 3/10 | 9/10 |
| `jpeg_compression` (Q=70) | 0/10 | **10/10** | 0/10 | 5/10 |
| `crop` (80% center) | 0/10 | 0/10 | 0/10 | **5/10** |

### Visual Comparisons

![Method Comparison](docs/figures/method_comparison.png)

![Transformation Breakdown](docs/figures/transformation_breakdown.png)

![Threshold Sensitivity](docs/figures/threshold_sensitivity.png)

For full experimental analysis, failure-mode investigation, threshold distributions, limitations, and future work, see [docs/research_report.md](docs/research_report.md).
