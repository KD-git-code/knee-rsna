# AGENTS.md — RSNA 2026 Knee Abnormality Detection (v2)

Modular research codebase (`KD-git-code/knee-rsna`) for the RSNA 2026 Knee Abnormality Detection challenge: **12 binary knee-MRI findings**, evaluated by **macro AUC-ROC**.

## Architecture & Layout

```text
RSNA/
├── src/                # Modular Python package (single source of truth)
│   ├── config.py       # Central config & local/Kaggle path auto-detection
│   ├── preprocess.py   # Geometric DICOM sorting -> uint8 slice cache
│   ├── labels.py       # Unified gold + calibrated weak labels
│   ├── dataset.py      # Cached uint8 Dataset & 2.5D triplets
│   ├── model.py        # DINOv3 + LoRA + pos/slot embeds + 12-query attention
│   ├── losses.py       # Masked BCE + calibrated pos_weight (+ optional contrastive)
│   ├── text_embeds.py  # Multilingual report embeddings
│   ├── train.py        # Training loop, AMP, checkpointing, W&B logging
│   ├── eval.py         # 5-fold gold CV, weak-val split, diagnostics
│   ├── infer.py        # Offline test_series inference -> submission.csv
│   └── ensemble.py     # Multi-fold / multi-backbone rank averaging & TTA
├── notebooks/          # Thin Kaggle runners (01..08_*.ipynb)
│   ├── 01_prep_and_cache.ipynb         # Build uint8 cache + routing table
│   ├── 01b_prep_roi110_cache.ipynb     # ROI-110mm cache variant
│   ├── 02_train_and_eval.ipynb         # Fast training & ablations
│   ├── 03_offline_submit.ipynb         # Internet-OFF single-model submission
│   ├── 04_text_embeddings.ipynb        # Report embedding extraction
│   ├── 05_train_contrastive.ipynb      # Contrastive alignment ablation
│   ├── 06_train_roi_contrastive.ipynb  # ROI contrastive ablation
│   ├── 07_train_backbone.ipynb         # Backbone comparison training
│   └── 08_ensemble_submit.ipynb        # Internet-OFF ensemble submission
├── data/               # weak_labels_raw.jsonl (Qwen3-8B, 4,349 non-gold studies)
├── docs/               # work_till_now.md, architecture_plan.md
├── scripts/            # Legacy sync_kaggle_code.ps1 (superseded by mlbridge)
└── archive/            # Read-only v1 notebook (0.7554 val macro AUC)
```

## Non-Negotiable Invariants

- **Geometric DICOM sorting only:** Never use lexicographical `sorted(glob("*.dcm"))`. Sort every series by `ImagePositionPatient` projected onto slice normal (`np.cross(row_cos, col_cos)`), falling back to `InstanceNumber`.
- **2.5D triplets:** Use `[prev, center, next]` adjacent slices from the sorted volume, not raw diff channels on frozen ViT `patch_embed`.
- **Pre-cached `uint8` stacks:** Avoid decoding raw DICOMs per epoch (v1 took 37 min/epoch). Train from cached resized stacks (`RescaleSlope/Intercept` → 1st–99th pct clip → physical-FOV resize → `uint8`).
- **Dual validation signal:** Always track both **5-fold MultilabelStratifiedKFold gold CV** (58 gold studies, final truth) and the **stratified weak-val split (~400 studies)** (low-variance ablation signal).
- **Calibrated `pos_weight`:** Compute `pos_weight` from the actual supervised training distribution (gold vs. weak prevalence differs substantially, e.g., Fracture).
- **Offline submission requirement:** `notebooks/03_offline_submit.ipynb` and `notebooks/08_ensemble_submit.ipynb` must run with **Internet OFF**, using attached offline weights, checkpoints, and `rsna-knee-code`. Validate `submission.csv` shape, columns, no NaNs, and `[0, 1]` range.
- **No logic drift:** Keep reusable code in `src/*.py`; keep `notebooks/01..08_*.ipynb` as thin orchestration wrappers. Treat `archive/` as read-only.

## Environment & Tooling

- **Python:** Use the shared dev environment `C:\Users\Hp\dev\.venv` via `uv run` (never bare `python` or global `pip`).
- **Hygiene:** Run `ruff` on modified `src/*.py` files and ensure `nbstripout` strips large outputs before committing notebooks.
- **Hardware:** Local GPU is **RTX 4050 Laptop (6 GB VRAM)**; heavy training/caching runs on Kaggle.

## Kaggle Sync Workflow (`mlbridge`)

Use **`mlbridge`** (configured via `.mlbridge.toml` → `krishnealdutta/rsna-knee-code`), replacing the manual `scripts/sync_kaggle_code.ps1` script:

```powershell
mlbridge push   # Sync src/ and notebooks/ to Kaggle (krishnealdutta/rsna-knee-code)
mlbridge pull   # Pull finished Kaggle outputs back into local models/ / results/
```

On Kaggle notebooks, import directly from the attached dataset:
```python
import sys
sys.path.insert(0, "/kaggle/input/rsna-knee-code")
from src.config import CFG
```

## Repo Safety

- Never commit `.pt`/`.ckpt` weights, DICOMs, large caches, credentials, or unstripped notebook outputs.
