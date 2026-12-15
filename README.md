# RSNA 2026 Knee Abnormality Detection (v2)

Clean, modular research codebase for late-submission iteration on the **RSNA 2026 Knee Abnormality Detection** challenge (12 binary knee-MRI findings, macro AUC-ROC).

## Repository Layout

```text
RSNA/
├── README.md                         # Project overview & daily sync workflow
├── .gitignore
├── scripts/
│   └── sync_kaggle_code.ps1          # One-command sync of src/ -> Kaggle Dataset (rsna-knee-code)
├── src/                              # Modular Python package imported on Kaggle
│   ├── __init__.py
│   ├── config.py                     # Central configuration & path auto-detection
│   ├── preprocess.py                 # [Next] Anatomically sorted DICOM -> uint8 slice cache
│   ├── labels.py                     # [Next] Unified gold + calibrated weak labels
│   ├── dataset.py                    # [Next] Fast Dataset reading cached uint8 + 2.5D triplets
│   ├── model.py                      # [Next] DINOv3 + LoRA + pos/slot embeds + per-label attention
│   ├── losses.py                     # [Next] Masked BCE + calibrated pos_weight (+ optional contrastive)
│   ├── train.py                      # [Next] Training loop, AMP, checkpointing, W&B logging
│   ├── eval.py                       # [Next] 5-fold gold CV, weak-val split, diagnostic plots
│   └── infer.py                      # [Next] Offline test_series inference -> submission.csv
├── notebooks/                        # Thin Kaggle runner notebooks (5-10 cells each)
│   ├── 01_prep_and_cache.ipynb       # [Next] Runs once -> saves preprocessed cache as Kaggle Dataset
│   ├── 02_train_and_eval.ipynb       # [Next] Fast training & ablations using cached dataset
│   └── 03_offline_submit.ipynb       # [Next] Internet-OFF inference -> submission.csv
├── data/
│   └── weak_labels_raw.jsonl         # Local Qwen3-8B extractions (4,349 non-gold studies)
├── docs/
│   ├── work_till_now.md              # Historical knowledge base (EDA, Runs A-C, papers)
│   └── architecture_plan.md          # Master v2 technical plan & design decisions
└── archive/
    └── RSNA_Knee_Abnormality.ipynb   # Original EDA & Run A-C notebook (read-only archive)
```

## Single-Source-of-Truth Workflow

- **GitHub (`KD-git-code/knee-rsna`)** tracks all code, docs, and notebook versions.
- **Kaggle Dataset (`krishnealdutta/rsna-knee-code`)** delivers `src/` into Kaggle notebooks (works with **Internet ON or OFF**).

### Daily Loop
1. Edit/review `.py` modules locally in `src/`.
2. Commit & push to GitHub:
   ```powershell
   git add .
   git commit -m "describe change"
   git push -u origin main
   ```
3. Push `src/` to your Kaggle code dataset:
   ```powershell
   .\scripts\sync_kaggle_code.ps1 -Message "describe change"
   ```
4. In Kaggle (`rsna-knee-01-prep-cache` or training/submission notebooks), attach `rsna-knee-code` and import cleanly:
   ```python
   import sys
   sys.path.insert(0, "/kaggle/input/rsna-knee-code")
   from src.config import CFG
   ```
