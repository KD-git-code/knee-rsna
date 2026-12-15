# RSNA Knee Abnormality Detection — v2 Architecture & Execution Plan

This document captures the full v2 redesign plan after auditing the v1 notebook (`archive/RSNA_Knee_Abnormality.ipynb`, best val macro AUC **0.7554**) and [work_till_now.md](./work_till_now.md).

---

## 1. Core Problems Being Fixed in v2

| # | v1 Bottleneck / Bug | v2 Fix |
|---|---------------------|--------|
| 1 | **Lexicographical DICOM sorting** (`sorted(glob("*.dcm"))`) scrambled slice order & corrupted 2.5D neighbors | Sort every series geometrically using `ImagePositionPatient` projected onto slice normal (`np.cross(row_cos, col_cos)`), falling back to `InstanceNumber` |
| 2 | **37 min/epoch I/O bottleneck** (~395k raw DICOM decodes per epoch) | Pre-extract resized **1-channel `uint8`** slice stacks once in `01_prep_and_cache.ipynb` and save as a Kaggle Dataset (~6–12 GB) |
| 3 | **Severe volumetric subsampling** (`K=5` with `linspace(0, N-1, 5)` wasted 2 slices on empty edges) | Trim outer edges (e.g., 10%–90% of sorted series) and increase to **`K=12` (or `16`)** slices per slot |
| 4 | **Permutation-invariant pooling + single-vector bottleneck** (no slice pos encoding, no slot IDs, 1 pooled vector for all 12 labels) | Add **slice positional embeddings** + **learned 6-slot embeddings** + **per-label query cross-attention** (12 learned label queries attending over all slot/slice tokens) |
| 5 | **Distribution-shifted 2.5D diff channels** on frozen ViT `patch_embed` | Switch to standard RSNA 2.5D triplets **`[prev, center, next]`** (ablate against diff channels if desired) |
| 6 | **Batch=4 breaks InfoNCE & decorrelation penalty** | Drop noisy B=4 decorrelation penalty; make contrastive loss optional (only enable with a memory queue / larger effective batch + proper multilingual embeddings like `BGE-M3` or `Qwen3-Embedding`) |
| 7 | **Gold vs. weak `pos_weight` mismatch** (Fracture 31% gold vs 5.2% train) | Compute `pos_weight` from the actual supervised training distribution (and tune sampler vs. `pos_weight` cleanly) |
| 8 | **11–12 study gold validation fold is too noisy** (95% CI width ~0.18 AUC) | Track **two** validation metrics every epoch: (a) **5-fold gold CV** (final truth) + (b) a **held-out stratified weak-val split (~400 studies)** for low-variance ablation signal |

---

## 2. Three-Stage Pipeline Architecture

### Stage 1 — Data Prep & Caching (`notebooks/01_prep_and_cache.ipynb`)
**Runs once on Kaggle**, outputs a permanent Kaggle Dataset (`rsna-knee-cache-v2`):
1. **Anatomical routing table (`series_routing_v2.parquet`):**
   - For every study/series: geometrically sorted slice list, `Anatomical_Plane`, `Fluid_Sensitive`, `pixel_spacing`, `n_slices`, and corrupt-slice check.
2. **Pre-extracted `uint8` volume cache:**
   - Per study, for each of the 6 canonical slots (`Sagittal/Coronal/Axial` × `std/fs`), sample `K_CACHE` slices (e.g., `K=16` evenly across the central 10%–90% of the sorted volume, plus immediate neighbors or dense sampling so 2.5D triplets `[i-1, i, i+1]` are always exact).
   - Apply `RescaleSlope/Intercept` → 1st–99th percentile clip → physical-FOV resize (`180 mm → 224 px`) → store as `uint8` (`0–255`) in compressed `.npz` or `.npy` shards.
   - Save `slot_mask` right alongside each study.
3. **Unified label table (`unified_labels_v2.parquet`):**
   - Built from gold labels + `weak_labels_raw.jsonl` (with optional prompt-refined / calibrated soft targets after inspecting Qwen3 false positives on the 58 gold studies).
   - Creates fixed, reproducible splits:
     - **5-fold MultilabelStratifiedKFold** on the 58 gold studies.
     - **Stratified Weak-Val split** (~400 non-gold studies, stratified by language + positive findings) held out from training during ablations.

### Stage 2 — Fast Training & Ablations (`notebooks/02_train_and_eval.ipynb`)
Attaches `rsna-knee-code` + `rsna-knee-cache-v2`:
1. **Fast baseline first:**
   - Frozen `DINOv3-B/16` (or `DINOv3-S/16` for speed) + LoRA + slice/slot embeddings + **12-query Per-Label Attention** + clean masked BCE.
   - Expected speed: **~1–3 min/epoch** instead of 37 min/epoch.
2. **Controlled ablations (1 change at a time, logged to W&B):**
   - `K=8` vs `K=12` vs `K=16` slices.
   - `WEAK_LABEL_BASE_WEIGHT` (0.1 / 0.2 / 0.3) + label smoothing / soft targets for weak positives (countering Qwen3 over-calling).
   - `DINOv3-S/16` vs `DINOv3-B/16` vs `ConvNeXt-Small` (for ensembling diversity).
   - Optional: improved multilingual report embeddings (`BGE-M3` / `Qwen3-Embedding`) with a **MoCo-style embedding queue** so InfoNCE has 256+ negatives even at small batch sizes.
3. **Full 5-fold CV + Ensembling:**
   - Train 5 folds on gold + weak, rank-average predictions across folds (+ horizontal flip TTA).

### Stage 3 — Offline Late-Submission Inference (`notebooks/03_offline_submit.ipynb`)
- **Internet OFF**, attaches `rsna-knee-code`, offline `timm` backbone weights, and trained checkpoints.
- Runs identical anatomical DICOM sorting + physical-FOV preprocessing on `test_series/`.
- Validates `submission.csv` (shape, columns, no NaNs, `[0, 1]` range) against `sample_submission.csv`.

---

## 3. Division of Labor (You vs. Agent)

| Step | Owner | Details |
|------|-------|---------|
| Design & write `src/` modules (`preprocess.py`, `model.py`, `train.py`, etc.) | **Agent** | Well-documented code with clear docstrings and inline comments explaining *why* each decision is made |
| Push code to GitHub & Kaggle Dataset (`sync_kaggle_code.ps1`) | **You** (or Agent on request) | Keeps credentials/pushes under your control |
| Run GPU notebooks on Kaggle (`01_prep_and_cache`, `02_train_and_eval`, `03_offline_submit`) | **You** | Attach datasets, hit "Save & Run All", share W&B / output metrics |
| Decide key design trade-offs & review ablations | **Together** | We pause before major changes (e.g., `K` slices, weak-label calibration, backbone choice) so you stay in full control |

---

## 4. Open Decisions Needed From You Before Coding `src/preprocess.py`

1. **Slice budget (`K`) for the cached dataset:**
   - Recommended: cache **`K=16` slices per slot** (stored as `uint8`, ~10–14 GB compressed, allowing us to train with any `K ≤ 16` without re-caching).
   - Alternative: **`K=12`** (~7–10 GB, even faster to build and load).
2. **Weak labels (`weak_labels_raw.jsonl`):**
   - Keep existing `weak_labels_raw.jsonl` for the first clean v2 baseline (fast, lets us isolate the vision/caching/architecture gains first), and calibrate/re-extract later if weak-label noise is still the ceiling? *(Recommended)*
3. **Text embeddings / Contrastive loss:**
   - Start v2 **vision-only + weak labels** first to establish a rock-solid clean baseline (like the 0.809 public notebook), and add improved contrastive alignment (`BGE-M3` + queue) as an explicit ablation afterward? *(Recommended)*
