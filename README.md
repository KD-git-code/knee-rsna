# RSNA 2026 Knee Abnormality Detection (v4.2)

Modular research codebase (`KD-git-code/knee-rsna`) for late-submission iteration on the **RSNA 2026 Knee Abnormality Detection** challenge (**12 binary knee-MRI findings**, evaluated by **Macro AUC-ROC**).

## Current Milestone (Fold-0 3-Family Calibrated Ensemble)

| Model / Ensemble (Fold 0, Dual-Scale `180mm + 110mm`) | `weak_val` AUC | `gold_val` AUC | Public LB | Private LB |
| :--- | :---: | :---: | :---: | :---: |
| `02` DINOv3-Small (v2 baseline) | `0.7999` | `0.7578` | `0.819` | `0.791` |
| `05` DINOv3-Small + BGE-M3 Contrastive | `0.8111` | `0.7519` | `0.827` | `0.790` |
| `v4.1` DINOv3-Small (`slot_concat` + `gray3`) | `0.8157` | `0.8211` | — | — |
| `v4.1` ResNet50d (`slot_concat` + `gray3` + MixUp + 6× gold) | `0.8497` | `0.8838` | — | — |
| `v4.1` ConvNeXt-Small (`slot_concat` + `gray3` + MixUp + 6× gold) | `0.8581` | `0.8885` | — | — |
| **`v4.2` Calibrated 3-Family Ensemble + 4-View TTA (`08`)** | **`0.8663` *(nested CV)* / `0.8738`** | **`0.8930`** | **`0.906`** | **`0.884`** |

## Repository Layout

```text
RSNA/
├── README.md                         # Project overview, benchmark table & VICTUS workflow
├── AGENTS.md                         # Non-negotiable engineering invariants
├── .mlbridge.toml                    # Kaggle code-sync & output-pull config (krishnealdutta/rsna-knee-code)
├── .pre-commit-config.yaml           # prek hooks (ruff, nbstripout, large-file guard)
├── ruff.toml                         # ML-tuned Ruff linter rules
├── src/                              # Modular Python package (single source of truth)
│   ├── config.py                     # Central config & local/Kaggle path auto-detection
│   ├── preprocess.py                 # Geometric DICOM sorting -> uint8 slice cache
│   ├── labels.py                     # Unified gold + calibrated weak labels & 5-fold splits
│   ├── dataset.py                    # uint8 GPU-norm Dataset, stratified z-sampling, 6x gold oversample
│   ├── model.py                      # ViT+LoRA / CNN + SlotMaxAttnPool + SlotConcatClassifier
│   ├── losses.py                     # Masked BCE, Focal-Tversky, ASL, QueuedInfoNCE
│   ├── text_embeds.py                # BAAI/bge-m3 multilingual report embeddings
│   ├── train.py                      # CUDAPrefetcher, 3D MixUp, 3-tier LLRD, EMA (weights+BN), W&B
│   ├── eval.py                       # Dual gold/weak evaluation, bootstrap CIs, slot-gate heatmaps
│   ├── ensemble.py                   # Per-class temperature scaling & 5-fold nested-CV blending
│   └── infer.py                      # Internet-OFF shared-IO 4-View TTA inference & validation
├── notebooks/                        # Thin Kaggle runner notebooks (01..08_*.ipynb)
│   ├── 01_prep_and_cache.ipynb       # 180mm global uint8 cache
│   ├── 01b_prep_roi110_cache.ipynb   # 110mm zoomed joint ROI uint8 cache
│   ├── 02_train_and_eval.ipynb       # v2 baseline trainer
│   ├── 03_offline_submit.ipynb       # Single-model offline submission
│   ├── 04_text_embeddings.ipynb      # BGE-M3 report embeddings
│   ├── 05_train_contrastive.ipynb    # Contrastive alignment ablation
│   ├── 06_train_roi_contrastive.ipynb # Retired ROI ablation
│   ├── 07_train_backbone.ipynb       # Multi-backbone v4.1 trainer (ResNet50d/ConvNeXt/DINOv3)
│   └── 08_ensemble_submit.ipynb      # Internet-OFF calibrated ensemble + 4-View TTA submission
├── data/
│   └── weak_labels_raw.jsonl         # Qwen3-8B extractions (4,349 non-gold studies)
├── docs/                             # work_till_now.md, architecture_plan.md
├── scripts/                          # Legacy sync_kaggle_code.ps1 (superseded by mlbridge)
└── archive/                          # Read-only v1 notebook (0.7554 val macro AUC)
```

## Standardized VICTUS Workflow (`uv` + `ruff` + `gsw` + `mlbridge` + `devctl`)

Follow the `kaggle-ml-loop` skill for every iteration:

1. **Pre-push local gate:**
   ```powershell
   ruff check src          # Static check (configured via ruff.toml)
   gsw status              # Verify personal identity (KD-git-code)
   ```
2. **Sync `src/` & `notebooks/` to Kaggle via `mlbridge`** (replaces `scripts/sync_kaggle_code.ps1`):
   ```powershell
   mlbridge push --dry-run
   mlbridge push -m "Concise summary of change"
   ```
3. **Pull finished Kaggle outputs into `models/`** (never into `Downloads/`):
   ```powershell
   mlbridge pull <kaggle-user>/<kernel-slug> --tag <experiment-tag>
   mlbridge history
   ```
4. **Commit cleanly (`prek` + `nbstripout`):**
   ```powershell
   git add src/ notebooks/
   git commit -m "describe change"
   git push -u origin main
   ```
5. **Project & environment health (`devctl`):**
   ```powershell
   devctl doctor
   devctl list
   ```
