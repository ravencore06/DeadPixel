# DeadPixel Research Report: Evaluating Cross-Split Data Leakage Detection Under Image Transformations

## 1. Research Question

> *How effectively can existing computer vision methods detect data leakage across dataset splits under different image transformations, and how does undetected leakage influence model evaluation?*

This report documents the controlled experiments completed in **DeadPixel** to evaluate the first part of this question—leakage detection effectiveness and threshold sensitivity across cryptographic hashing, perceptual hashing, and deep embedding similarity—and outlines the remaining work needed to quantify downstream model evaluation inflation.

---

## 2. Experimental Setup

### 2.1 Dataset & Controlled Contamination (`cifar10_experiment_001`)

- **Base Dataset**: Balanced subset of CIFAR-10 (`32×32` RGB PNGs) across all 10 classes (`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`), generated deterministically with `SEED = 42` via `scripts/prepare_cifar10.py`.
  - **Training split**: `100` images per class (`1,000` total).
  - **Original test split**: `20` images per class (`200` total).
- **Leakage Injection** (`scripts/run_cifar10_experiment.py`): One training image per class (`10` source images) was sampled (`SEED = 42`) and injected into the corresponding `test/<class>/` directory under four transformations:
  1. `exact`: Byte-for-byte copy (`shutil.copy2`).
  2. `crop`: 80% center crop (`left/top = 10%`, `right/bottom = 90%`, yielding `25×25` or `26×26` output on `32×32` inputs).
  3. `resize`: Downscaled to `75%` width and height (`24×24`) using `Image.Resampling.LANCZOS`.
  4. `jpeg_compression`: Re-encoded as JPEG with `quality=70`.
- **Total Evaluation Scope**: `1,240` images (`1,000` train × `240` test) = **`240,000` cross-split pairs**, containing **`40` positive leakage pairs** and **`239,960` negative pairs**. Same-split pairs are excluded from evaluation.

### 2.2 Evaluated Detection Methods

All experiments were executed on **Windows CPU** (`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, `ImageHash 5.0.3`):

1. **SHA-256 (`detect_hash_matches(..., method="sha256")`)**: Compares cryptographic SHA-256 file digests.
2. **pHash (`detect_hash_matches(..., method="phash")`)**: Computes 64-bit DCT perceptual hashes via `imagehash.phash` and flags pairs with Hamming distance `<= threshold` (benchmark default `8`).
3. **ResNet-18 (`detect_embedding_matches(..., threshold=0.95)`)**: Extracts 512-dimensional features from ImageNet-pretrained `ResNet18_Weights.DEFAULT` (classification head replaced with `nn.Identity()`) and flags pairs with cosine similarity `>= threshold`.

---

## 3. Primary Benchmark Findings

### 3.1 Overall Metrics at Default Operating Points

| Method | Threshold | Runtime (CPU) | TP | FP | TN | FN | Precision | Recall | Specificity | Accuracy | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SHA-256** | `exact` | 0.153 s | 10 | 0 | 239,960 | 30 | 1.0000 | 0.2500 | 1.0000 | 0.9999 | 0.4000 |
| **pHash** | `<= 8` | 1.063 s | 30 | 0 | 239,960 | 10 | 1.0000 | 0.7500 | 1.0000 | 1.0000 | **0.8571** |
| **ResNet-18** | `>= 0.95` | 32.109 s | 13 | 1 | 239,959 | 27 | 0.9286 | 0.3250 | 1.0000 | 0.9999 | 0.4815 |

![Method Comparison](figures/method_comparison.png)

### 3.2 Transformation-Level Breakdown

| Transformation | SHA-256 (`exact`) | pHash (`t=8`) | ResNet-18 (`t=0.95`) |
| :--- | :---: | :---: | :---: |
| `exact` | 10 / 10 | 10 / 10 | 10 / 10 |
| `resize` (75%) | 0 / 10 | 10 / 10 | 3 / 10 |
| `jpeg_compression` (Q=70) | 0 / 10 | 10 / 10 | 0 / 10 |
| `crop` (80% center) | 0 / 10 | 0 / 10 | 0 / 10 |

![Transformation Breakdown](figures/transformation_breakdown.png)

**Key Observations**:
1. **SHA-256 is completely brittle to any pixel/container change**: Re-encoding as JPEG or resizing breaks byte equality immediately (`0/30` non-exact leaks detected, `0.25` overall recall).
2. **pHash dominates default non-geometric transformations at `1.06 s` CPU runtime**: At `threshold=8`, pHash catches `100%` of `exact`, `resize`, and `jpeg_compression` leaks with **zero false positives**, achieving the highest default F1 (`0.8571`) while running **30× faster** than ResNet-18 on CPU.
3. **Default ResNet-18 (`threshold=0.95`) is overly conservative yet still produces a false positive**: It misses all `10/10` JPEG and `10/10` crop pairs and `7/10` resize pairs, while flagging one unrelated pair (`test/airplane/airplane_07616.png` vs `train/airplane/airplane_37931.png`, cosine similarity `0.9814`).

---

## 4. Threshold Sensitivity Analysis

To verify whether default thresholds masked detector capability, `scripts/threshold_sensitivity.py` evaluated `12` Hamming distance thresholds for pHash and `10` cosine similarity thresholds for ResNet-18 on the full `240,000`-pair matrix.

![Threshold Sensitivity](figures/threshold_sensitivity.png)

### 4.1 pHash Sensitivity (`hash_compute_seconds = 1.232 s`)

| Threshold (`<=`) | TP | FP | FN | Precision | Recall | F1-Score | `exact` | `resize` | `jpeg` | `crop` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | 27 | 0 | 13 | 1.0000 | 0.6750 | 0.8060 | 10/10 | 9/10 | 8/10 | 0/10 |
| `2`–`8` | 30 | 0 | 10 | 1.0000 | 0.7500 | **0.8571** | 10/10 | 10/10 | 10/10 | 0/10 |
| `10` | 30 | 1 | 10 | 0.9677 | 0.7500 | 0.8451 | 10/10 | 10/10 | 10/10 | 0/10 |
| `12` | 30 | 3 | 10 | 0.9091 | 0.7500 | 0.8219 | 10/10 | 10/10 | 10/10 | 0/10 |
| `14` | 30 | 17 | 10 | 0.6383 | 0.7500 | 0.6897 | 10/10 | 10/10 | 10/10 | 0/10 |
| `16` | 32 | 86 | 8 | 0.2712 | 0.8000 | 0.4051 | 10/10 | 10/10 | 10/10 | 2/10 |
| `18` | 34 | 395 | 6 | 0.0793 | 0.8500 | 0.1450 | 10/10 | 10/10 | 10/10 | 4/10 |
| `20` | 36 | 1,604 | 4 | 0.0220 | 0.9000 | 0.0429 | 10/10 | 10/10 | 10/10 | 6/10 |
| `24` | 39 | 15,192 | 1 | 0.0026 | 0.9750 | 0.0051 | 10/10 | 10/10 | 10/10 | 9/10 |

**Hamming distance distribution across true leakage pairs**:
- `exact`: min `0`, median `0`, max `0`
- `resize`: min `0`, median `0`, max `2`
- `jpeg_compression`: min `0`, median `0`, max `2`
- `crop`: min `16`, median `20`, max `26`

**Insight**: pHash exhibits a clean, wide separation plateau (`threshold = 2` to `8`) where `exact`, `resize`, and `jpeg_compression` sit at distance `0–2` while negative pairs remain `>= 10`. Because cropping alters spatial alignment and global DCT frequency coefficients, `crop` pairs shift to distances `16–26`—deep inside the negative background distribution where relaxing the threshold causes catastrophic false-positive growth (`15,192` FPs at `t=24`).

### 4.2 ResNet-18 Sensitivity (`embed_compute_seconds = 32.270 s` on CPU)

| Threshold (`>=`) | TP | FP | FN | Precision | Recall | F1-Score | `exact` | `resize` | `jpeg` | `crop` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.99` | 10 | 0 | 30 | 1.0000 | 0.2500 | 0.4000 | 10/10 | 0/10 | 0/10 | 0/10 |
| `0.98` | 10 | 1 | 30 | 0.9091 | 0.2500 | 0.3922 | 10/10 | 0/10 | 0/10 | 0/10 |
| `0.95` | 13 | 1 | 27 | 0.9286 | 0.3250 | 0.4815 | 10/10 | 3/10 | 0/10 | 0/10 |
| `0.92` | 29 | 5 | 11 | 0.8529 | 0.7250 | **0.7838** | 10/10 | 9/10 | 5/10 | 5/10 |
| `0.90` | 34 | 22 | 6 | 0.6071 | 0.8500 | 0.7083 | 10/10 | 9/10 | 8/10 | 7/10 |
| `0.88` | 38 | 127 | 2 | 0.2303 | 0.9500 | 0.3707 | 10/10 | 10/10 | 10/10 | 8/10 |
| `0.85` | 40 | 956 | 0 | 0.0402 | 1.0000 | 0.0772 | 10/10 | 10/10 | 10/10 | 10/10 |
| `0.80` | 40 | 9,479 | 0 | 0.0042 | 1.0000 | 0.0084 | 10/10 | 10/10 | 10/10 | 10/10 |
| `0.75` | 40 | 40,660 | 0 | 0.0010 | 1.0000 | 0.0020 | 10/10 | 10/10 | 10/10 | 10/10 |
| `0.70` | 40 | 102,092 | 0 | 0.0004 | 1.0000 | 0.0008 | 10/10 | 10/10 | 10/10 | 10/10 |

**Cosine similarity distribution across true leakage pairs**:
- `exact`: min `1.0000`, median `1.0000`, max `1.0000`
- `resize`: min `0.8940`, median `0.9485`, max `0.9612`
- `jpeg_compression`: min `0.8877`, median `0.9204`, max `0.9371`
- `crop`: min `0.8704`, median `0.9196`, max `0.9335`

**Insight**:
- Tuning the cosine similarity threshold from `0.95` to **`0.92`** raises ResNet-18 F1 from `0.4815` to **`0.7838`** (+`0.3023`) and recovers half of the `crop` leakages (`5/10`) that pHash misses completely (`0/10` at `t=8`).
- Unlike pHash, ResNet-18 compresses all non-exact transformations into a tight similarity band (`0.8704`–`0.9612`) that overlaps with high-similarity same-class negatives (e.g., `0.9814` for distinct airplane images). Lowering the threshold to `0.85` achieves `100%` recall (`40/40`) at the cost of `956` false positives (`precision = 0.0402`), and by `0.70` flags `102,132` pairs (`42.6%` of all cross-split pairs).

---

## 5. Failure Mode Summary

1. **Spatial Cropping vs. Global Perceptual Hashes**: Because `imagehash.phash` computes a global 2D DCT over the full image frame, removing `10%` from each border shifts phase/frequency energy enough to push distances into `[16, 26]`.
2. **Low-Resolution Domain Mismatch in ImageNet ResNet-18**: CIFAR-10 images are `32×32`, which `ResNet18_Weights.DEFAULT` upscales to `224×224`. Upscaling already-blurry `32×32` images after `75%` resizing (`24×24`), `quality=70` JPEG artifacts, or `25×25` cropping amplifies interpolation differences while making visually distinct same-class images (such as two sky-background airplanes) look overly similar in semantic feature space (`0.9814`).
3. **Class Imbalance in Pairwise Evaluation**: With `40` positives out of `240,000` pairs (`0.0167%` prevalence), even a `99.95%` specificity detector (`0.88` ResNet-18) yields `127` false positives (`precision = 0.2303`). Reporting **Precision**, **Recall**, and **F1-Score** rather than Accuracy (`> 99.9%` everywhere above `t=0.85`) is essential.

---

## 6. Limitations

- **Single Low-Resolution Dataset**: Experiments were conducted on a `1,240`-image CIFAR-10 subset (`32×32`); higher-resolution datasets (e.g., ImageNet-scale or domain-specific medical/satellite imagery) may yield different ResNet-18 separation margins.
- **Subset of Implemented Transformations Benchmarked**: `deadpixel.contamination.transformations` also implements `rotate` (`10°` with `expand=True`) and `brightness` (`1.4×`), which have not yet been included in `scripts/run_cifar10_experiment.py`.
- **Pairwise $O(N_{\text{train}} \times N_{\text{test}})$ Complexity**: Exhaustive cross-split pair iteration works well at `240,000` pairs (`~1 s` for pHash, `~32 s` for ResNet-18 on CPU) but will require approximate nearest-neighbor indexing (e.g., FAISS) or hash bucketing for large datasets.
- **Downstream Model Impact Not Yet Measured**: The second half of the research question—quantifying test accuracy / loss inflation when training a classifier on leaked vs. clean splits—remains unimplemented.

---

## 7. Future Work

1. **Downstream Model Evaluation Study**: Train baseline image classifiers on clean vs. contaminated CIFAR-10 splits (varying leakage rate and transformation type) to measure exact test-accuracy inflation and evaluate post-deduplication recovery.
2. **Benchmark `rotate` and `brightness` Transformations**: Extend `scripts/run_cifar10_experiment.py` to include all `6` supported transformations and evaluate geometric/photometric invariance.
3. **Multi-Stage / Hybrid Detection Pipeline**: Combine fast exact (`SHA-256`) and perceptual (`pHash`, `t=8`) filtering with targeted deep embeddings (`ResNet-18` or `CLIP`/`DINOv2` or multi-crop / SIFT local features) specifically for crop/rotation resilience.
4. **High-Resolution & Scalable Indexing**: Benchmark on higher-resolution datasets (`>= 224×224`) and integrate hash-table / ANN vector search for sub-quadratic scaling.
