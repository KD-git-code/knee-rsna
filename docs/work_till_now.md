# RSNA 2026 Knee Abnormality Detection: Project Knowledge Base

Distilled from the full project chat: research, data audit, EDA, preprocessing, modelling, experiments, debugging lessons, planned work and submission requirements.

**Legend:** ✅ done · 🔶 planned / optional · ⏸ parked · ❌ rejected / abandoned

**Caveat on papers:** details for papers marked "not yet read in full" come from abstracts and search snippets only. Verify them against the full text before relying on them.

---

## 0. Executive Summary

| Item               | Status                                                                                                                                                |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task               | Predict 12 binary knee-MRI findings per study. Metric is macro-averaged AUC-ROC.                                                                      |
| Competition type   | Code competition. The inference notebook runs on hidden test data with internet off.                                                                  |
| Core approach      | Frozen DINOv3 ViT-B/16 + custom LoRA adapters + two-level attention-MIL + 12 independent label heads.                                                 |
| Text usage         | Training-time only: LLM-extracted weak labels + contrastive image-report alignment. No text at inference.                                             |
| Best result so far | Val macro AUC **0.7554** (epoch 14 of 15) on an 11–12 study gold validation fold.                                                                     |
| Val reliability    | Poor. A bootstrap 95% CI on a previous run spanned about 0.66–0.84.                                                                                   |
| External anchors   | Public notebook at **0.809** public LB (DINOv2 + LLM weak labels + attention pooling). The top-10 leaderboard (~0.94–0.95) is likely probing/overfit. |
| Main open problem  | Small gold set (58 studies), noisy weak labels (~82% agreement with gold), 37 min/epoch training cost.                                                |
| Next step          | Error analysis on the best checkpoint of the new architecture, then ablations via the cached-feature fast loop, then HPT.                             |

---

## 1. Competition Facts

**Task.** Per study (a set of MRI series from one session), predict probabilities for 12 findings:
ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture.

**Metric.** Macro-averaged AUC-ROC across the 12 labels. AUC is threshold-free, so calibration and thresholds do not matter for the score.

**Data.**

- `train.csv`: `StudyInstanceUID`, `Report` (free text, multilingual) and 12 labels. Only a small subset is labeled.
- `train_series.csv`: per-series `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane`.
- `train_series/<Study>/<Series>/<SOP>.dcm`.
- Test: about 1,300 studies, replaced at scoring. `test.csv` contains only `StudyInstanceUID`. **There is no Report at test time.**
- DICOMs are stripped to an allowlist of 86 tags. The docs list several transfer syntaxes (uncompressed Explicit/Implicit VR LE, JPEG Lossless, JPEG 2000).
- Prevalence is not guaranteed to match across train, public and private splits.

**Efficiency Prize (second track).** Scores both runtime and performance. A submission must beat the `sample_submission` benchmark on the private LB. The exact formula was elided in the pasted description.

**Facts found via research (verify on official pages):**

- Code competition. One team's notes say runtime ≤ 9h, internet off, final submission 2026-10-22.
- Gold labels come from **two MSK radiologists plus an adjudicator**, with severity thresholds. "On the fence" cases are graded negative.
- Report-derived labels agree with gold only **~82%**. This is the ceiling for weak-label quality.
- Rule 4.b (Data Security) _plausibly_ forbids sending report text to hosted LLM APIs, and the host had not ruled. All our LLM work used a **local** Qwen3-8B (see §6). No report text went to a hosted API.
- Prior art on public Kaggle: `JunhaoLiXD` baseline 0.613 → 0.664 (DINOv2-small, attention pooling, weak labels). `pilkwang/rsna-knee-baseline-v1` reaches **0.809**.
- The observed top-10 leaderboard was 0.943–0.952. Several of those teams had 57–70 submissions, and the scores cluster within 0.01. This is consistent with leaderboard probing or overfitting, so do not treat it as a bar. The private LB decides the result.

---

## 2. Research Notes

### 2.1 Direct architectural precedent

| Source                                                                                                         | Key facts                                                                                                                                                                                                                                                                                                                                                  | Read?                |
| -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| **MRNet** (Bien et al., 2018, PLOS Med)                                                                        | Knee MRI. Per-slice AlexNet features, max-pool over slices, logistic regression fusing sagittal/coronal/axial predictions. AUC 0.937 abnormal, 0.965 ACL, 0.847 meniscus. Meniscus is the hardest label.                                                                                                                                                   | ✅ read              |
| **"Revisiting 2D Foundation Models for Scalable 3D Medical Image Classification"** (AnyMC3D, arXiv 2512.12887) | Frozen 2D foundation backbone (DINOv3 benchmarked) + task-specific LoRA adapters in patch-embed/attention projections (~1M params per task). Decouples in-plane feature extraction from through-plane reasoning. **+0.11 AUC** over naive average/median pooling on the same DINOv3 backbone. Appendix E summarises the winning RSNA volumetric solutions. | ✅ read              |
| **ConVIRT** (Zhang et al., 2020, arXiv 2010.00747)                                                             | Bidirectional contrastive learning between paired images and report text. The text encoder is discarded after pretraining.                                                                                                                                                                                                                                 | ✅ read              |
| **"CLIP in Medical Imaging: A Survey"** (arXiv 2312.07353)                                                     | Survey of ConVIRT, GLoRIA, BioViL, CheXzero, MedCLIP and others.                                                                                                                                                                                                                                                                                           | ✅ read              |
| RSNA 2022 Cervical Spine 1st place (Qishen Ha)                                                                 | 2.5D CNN→LSTM. About 15 slices along z, multi-channel 2D input, EfficientNetV2-S/ConvNeXt backbone.                                                                                                                                                                                                                                                        | not yet read in full |
| RSNA 2023 Abdominal Trauma 1st place (Nischaydnk, GitHub `Nischaydnk/RSNA-2023-1st-place-solution`)            | Triplet-slice 2.5D input, 2D CNN → GRU, auxiliary segmentation heads, max-pool over slice logits.                                                                                                                                                                                                                                                          | not yet read in full |
| RSNA 2024 Lumbar Spine 1st place (writeups page)                                                               | Localize-then-classify, multiview crops, BiLSTM + attention-MIL across slices and views. Also a multi-institution, five-continent MRI dataset.                                                                                                                                                                                                             | not yet read in full |
| RATIC dataset paper (arXiv 2405.19595)                                                                         | Abdominal trauma CT dataset paper, surfaced in searches.                                                                                                                                                                                                                                                                                                   | not yet read         |

**Cross-competition pattern.** Nobody wins with a 3D CNN trained from scratch. Winners use 2D/2.5D pretrained backbones with sequence or attention aggregation across slices and views. They often add auxiliary supervision and ensemble several models.

### 2.2 Vision-language and weak-label literature

| Source                                                                                                                       | Key facts                                                                                                                                                                 | Read?                              |
| ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| **GLoRIA** (Huang et al., ICCV 2021)                                                                                         | Adds local patch-to-word alignment on top of global contrastive learning.                                                                                                 | not yet read                       |
| **CheXzero** (Tiu et al.)                                                                                                    | CLIP-style training on image-report pairs. Zero-shot pathology detection.                                                                                                 | not yet read                       |
| **KAD** (Nature Communications, s41467-023-40260-7)                                                                          | Benchmarks ConVIRT, GLoRIA, BioViL and CheXzero against each other.                                                                                                       | not yet read                       |
| **GreenRFM** (arXiv 2603.06467)                                                                                              | LLM structured extraction of per-finding present/absent/**uncertain** labels from reports, with validation and auto-retry on malformed output. Blueprint for our labeler. | not yet read in full               |
| **"Enhancing disease detection in radiology reports through fine-tuning lightweight LLM on weak labels"** (arXiv 2409.16563) | A small fine-tuned LLM can exceed its noisy teacher labels. Relevant for a cheaper local labeler.                                                                         | not yet read                       |
| **Attention-based Deep MIL** (Ilse, Tomczak, Welling, ICML 2018, arXiv 1802.04712)                                           | Gated attention pooling over a bag of instances. The mechanism behind our slice and slot aggregation.                                                                     | not yet read in full (implemented) |

### 2.3 Conceptual distinctions to keep straight

1. **Contrastive alignment** shapes the image embedding space using report text. The text branch is discarded afterward. It improves representation quality.
2. **Cross-modal distillation** uses soft targets from a teacher that sees the report. It is a separate technique and is not implemented.
3. **Symbolic weak-label extraction** turns each report into hard present/absent/uncertain labels. It increases label **quantity**.
4. **RAG is the wrong tool** here. It is a generation-time technique and our output is a calibrated probability. The test set also has no reports.

---

## 3. Environment and Library Notes

**Hardware.** Kaggle T4 (14.56 GiB, no bf16, so use fp16 + GradScaler), ~31 GB RAM, 20 GB `/kaggle/working`.

**In use:** `torch`, `timm` (DINOv3 weights), `pydicom`, `numpy`, `pandas`, `opencv`, `scikit-learn`, `iterative-stratification`, `wandb`, `huggingface_hub` (file download only), `llama-cpp-python` (prebuilt cu124 wheel), `langdetect` (EDA only).

**Deliberately avoided: `transformers` and `peft`.** The Kaggle environment hit repeated internal import failures:

- `StrictDataclassDefinitionError` (`Qwen3Config`)
- `cannot import name 'download_url'`
- `cannot import name 'is_torch_distributed_available'`

These occurred on `transformers` 5.0.0, 4.57.1 and 5.15.0, with `peft` 0.19.1/0.20.0 and `torch` 2.10.0+cu128. Resolutions:

- Qwen3 runs through GGUF via `llama-cpp-python`.
- DINOv3 loads through `timm` (`vit_base_patch16_dinov3.lvd1689m`).
- LoRA is hand-written (`LoRALinear` + `inject_lora`).

**Other environment lessons:**

- `torch.load(..., weights_only=False)` is needed for our own checkpoints on torch ≥ 2.6.
- `os.system("pip ...")` hides errors. Prefer `!pip` so failures are visible.
- Kernel restart or `gc.collect` does not free `llama.cpp` C++ memory reliably.
- Deleted-but-open files keep disk pinned. We fixed this by closing leaked file descriptors found in `/proc/self/fd`.
- A 20 GB text-embedding file filled the disk (see §6.4).

---

## 4. Data Audit (Stage 1)

**Structure.** 4,407 training studies, 24,371 series, and 100% CSV↔folder alignment. Decoding succeeded on every file we tried (a full header sweep, and a pixel-decode sweep of first/middle/last slice per series). One corrupt file (byte-count mismatch) still surfaced mid-training, so the loader is made resilient (§7).

**Labels.**

- Only **58 studies (1.3%) have gold labels** across all 12 columns. The other 4,349 have `NaN` labels and a report only.
- Gold prevalence: Effusion 60.3%, Synovitis 46.6%, Medial Meniscus 44.8%, ACL 41.4%, Lateral Meniscus 39.7%, PF OA 36.2%, Contusion 32.8%, Fracture 31.0%, Medial OA 25.9%, Baker's 20.7%, Lateral OA 19.0%, MCL 15.5%.
- These prevalences are implausibly high for a general population (fracture ~31%). The gold set was likely **curated to cover every finding**, so do not treat it as the population base rate.
- Gold studies match non-gold studies on series count (5.79 vs 5.53) and plane mix (25/35/40%), so they are representative on acquisition protocol.
- Every gold study has at least 1 positive. There is no fully-normal case, which is why a hard normal/abnormal gate was rejected (§8.6).
- `PatientSex` is not in `train.csv`. It exists in DICOM headers (M 11,472 / F 10,245 / O 1,448 / None 1,206 series).

**Series structure.**

- 3–14 series per study (mean 5.53).
- Planes: Sagittal 9,864 / Coronal 8,609 / Axial 5,898.
- `Fluid_Sensitive` ≡ `Fat_Suppression` on every row. Only (0,0) and (1,1) exist.
- That gives **6 canonical slots** (3 planes × 2 sequence types).
- Slot coverage on a 100-study sample: Sagittal std/fs 98%, Coronal fs 96%, Coronal std 79%, Axial fs 100%, **Axial std 19%**. Axial std is rarely acquired, which is clinically plausible.

**Slices per series.** Min 11, median 30, p95 45, p99 160, **max 320**. This is a heavy tail, probably true 3D isotropic acquisitions mixed with 2D series.

**DICOM headers.**

- Transfer syntax across train is 100% uncompressed Explicit VR LE (`1.2.840.10008.1.2.1`). The **test set may still contain compressed syntaxes**, so keep `pylibjpeg`/`gdcm` support in the inference environment.
- Matrix sizes range from 256 to 1024 (512, 384, 640 most common).
- Pixel spacing spans ~0.14–0.70 mm.
- FOV: median 160 mm (std ~16), with a tail to 320–361 mm mostly in sagittal.
- Vendors are multi-site, with string variants to normalise (Siemens ×3 spellings, Philips ×3, GE, Toshiba/Canon, Fujifilm, Hitachi).
- `Laterality` tag present on ~50% of series. SeriesDescription holds laterality hints (`RT.`, `LT_` prefixes) and anonymised placeholders (`DummySeriesDesc!`). Laterality is not reliably recoverable, so we rely on flip augmentation.

**Plane field verified.** `Anatomical_Plane` was compared against geometry from `ImageOrientationPatient` on 300 series. Agreement was 100%, with a perfect-diagonal cross-tab. An earlier visual suspicion of mislabeled coronal series was wrong, and the plane field is trusted directly.

**Reports (text).**

- 4,407 non-empty reports.
- Detected languages: en 1,736 · es 682 · tr 546 · hr 406 · el 321 · de 262 · bg 220 · nl 153 · fr 81.
- Script check matches exactly (Greek 321, Cyrillic 220, Latin 3,866). The "12 languages" in public docs are probably rare or absent in train.
- Length: mean 147 words, median 129, max 690. English reports run longest.
- **9 placeholder/synthetic reports** (e.g. "Test report", `DummySeriesDesc`-style) were found by pattern and excluded from training. None are gold.

---

## 5. EDA Findings (Stage 2)

- **Intensity.** MRI has no fixed scale. p99 intensity varies widely (std-weighted series brighter than fat-sat, with outliers to ~7,500). Use per-slice percentile normalisation.
- **Six-slot visuals** confirm each slot shows what its name implies.
- **Label correlation (gold, n=58).** Two loose clinical clusters:
  - Acute: ACL ↔ Contusion (+0.38), ACL ↔ Fracture (+0.27).
  - Chronic degenerative: Medial OA, Lateral OA, PF OA, Baker's, Medial Meniscus (+0.28 to +0.48).
  - ACL is negatively correlated with the OA labels (about −0.26/−0.27).
  - Estimates are noisy at n=58.
- **Cardinality.** Mean 4.14 positives per study (min 1, max 9), so this is a genuine multi-label problem.
- **Keyword labeler baseline** (gold n=58): ACL P 0.33/R 0.29, Fracture 0.50/0.44, Effusion 0.55/0.60. This is mostly negation failures ("no ACL tear"). Rule-based multilingual labeling is not viable.

---

## 6. Weak-Label Pipeline (Report → Training Signal)

### 6.1 Extractor

- **Model:** Qwen3-8B GGUF (Q4_K_M) via `llama-cpp-python`, **local only**. A hosted API was never used, because of billing and the rule 4.b concern.
- **Prompt:** 12 label definitions, status ∈ {present, absent, uncertain}, plus a float `confidence`, JSON-only output, `/no_think`.
- **Key fix:** every extraction initially failed because Qwen3's thinking mode consumed the token budget. Adding `/no_think` and a robust parser (strip `<think>…</think>`, regex fallback) fixed it. The prompt includes a retry on malformed JSON.

### 6.2 Pilot on 58 gold studies (before the confidence field)

| Label            | P    | R    | F1   | uncertain |
| ---------------- | ---- | ---- | ---- | --------- |
| ACL              | .750 | 1.0  | .857 | 1         |
| MCL              | .562 | 1.0  | .720 | 5         |
| Medial Meniscus  | .857 | .960 | .906 | 5         |
| Lateral Meniscus | .760 | .864 | .809 | 6         |
| Medial OA        | .722 | .929 | .813 | 16        |
| Lateral OA       | .600 | .900 | .720 | 17        |
| PF OA            | .700 | .778 | .737 | 15        |
| Effusion         | .686 | 1.0  | .814 | 0         |
| Synovitis        | .739 | .810 | .773 | 26        |
| Baker's          | .647 | 1.0  | .786 | 20        |
| Contusion        | .545 | .947 | .692 | 5         |
| Fracture         | .706 | .800 | .750 | 9         |

**Macro F1 = 0.781**, versus ~0.31–0.58 for keyword matching. Recall is near-perfect and precision is lower, so the model over-calls "present". This is directional false-positive bias, not symmetric noise.

### 6.3 Full run (4,349 reports)

- 0 failures. 3 entries had string-typed confidences. `clean_llm_weak_df` coerces and clips them and defaults malformed status to `uncertain`.
- Status distribution (present / absent / uncertain, mean confidence):

| Label            | present | absent | uncertain | mean conf |
| ---------------- | ------- | ------ | --------- | --------- |
| ACL              | .187    | .777   | .036      | .977      |
| MCL              | .109    | .825   | .066      | .961      |
| Medial Meniscus  | .425    | .476   | .099      | .943      |
| Lateral Meniscus | .204    | .739   | .057      | .962      |
| Medial OA        | .312    | .436   | .252      | .864      |
| Lateral OA       | .190    | .568   | .242      | .866      |
| PF OA            | .366    | .435   | .199      | .888      |
| Effusion         | .615    | .346   | .039      | .967      |
| Synovitis        | .183    | .159   | **.658**  | .663      |
| Baker's          | .315    | .465   | .220      | .881      |
| Contusion        | .268    | .633   | .100      | .938      |
| Fracture         | .052    | .912   | .036      | .976      |

- Synovitis uncertain rate rose from 45% (pilot) to 66%. A full-text keyword scan shows only **2.4%** of those "uncertain" reports mention synovitis, so the model is right. The gold set over-represents synovitis.
- Extraction is resumable: JSONL append + `fsync`, with `already_done` skipping.

### 6.4 Text embeddings (for contrastive alignment)

- Source: Qwen3-8B GGUF in embedding mode. `create_embedding` returns **per-token** vectors, so we **mean-pool** to one **4096-dim** vector per report (`CONFIRMED_TEXT_EMBED_DIM = 4096`).
- One `.npy` per study in `/kaggle/working/text_embeddings/`, resumable via `precompute_text_embeddings` and `check_text_embedding_cache`.
- Incidents, each now guarded by an explicit shape check:
  - An unpooled run produced a 20 GB file, filled the disk and crashed the save.
  - `TEXT_EMBED_DIM` was clobbered to 2 by a stale diagnostic cell, so everything was silently zero-filled.
  - The training NaN guard uses `norm > 1e-6`.

---

## 7. Preprocessing and Dataset (Stage 3)

### Implemented ✅

- **Routing table:** (study, slot) → series, using `Anatomical_Plane` + `Fluid_Sensitive`. If a slot has duplicates, pick the series with more slices. Cached as parquet.
- **Normalisation:** rescale slope/intercept → per-slice 1st–99th percentile clip → [0,1].
- **Physical-scale resize:** resample so the target FOV is 180 mm at 224 px, then center crop/pad. Handles the FOV tail without altering anatomy otherwise.
- **Adaptive slice sampling:** K=5 slices per slot via even `linspace` over the series length. Short series pad by repeating the last slice.
- **Engineered 2.5D channels:** `[center, clip((center−prev)·2+0.5), clip((center−next)·2+0.5)]`, then ImageNet mean/std. The difference channels highlight local signal change at tears and edema. Caveat: this is a distribution shift for a backbone pretrained on RGB, so treat it as an experiment.
- **Slot mask:** `(B, 6)`. Missing slots are zero-filled and masked out of attention.
- **Augmentation:** horizontal flip only (p=0.5), applied identically across all slots and slices of a study. No colour jitter and no heavy crops, since MRI is homogeneous grayscale.
- **Resilient loading:** `safe_load_slice_with_fallback` tries neighbouring slices (±3) and finally zeros. Failures are logged to `corrupt_dicom_log.jsonl`.
- **Label table** (`unified_labels_df`): per label we keep `target`, `mask`, `weight`.
  - Gold: mask 1, weight 1.0.
  - Weak present/absent: mask 1, weight `0.3 × confidence` (`WEAK_LABEL_BASE_WEIGHT = 0.3`).
  - Weak uncertain or missing: mask 0.
- **Sampler:** `WeightedRandomSampler`, ×4 weight for studies with a known-positive ACL, Fracture or Contusion (counters collapse onto the chronic/OA cluster).
- **Split:** `MultilabelStratifiedKFold(5)` on gold only, using fold 0. Validation is 11–12 gold studies. Training is the remaining gold plus all weak-labeled studies, minus the 9 placeholders.

### Rejected / parked

- ❌ Automatic joint-centered cropping (declined to keep images unaltered; last-ditch option).
- ❌ Laterality mirroring (insufficient reliable signal, so flip augmentation instead).
- ⏸ Auxiliary segmentation heads (no segmentation labels).
- ⏸ MedicalNet true-3D backbone (no RSNA winner used true 3D).

---

## 8. Model Architecture (Stage 4)

### 8.1 Current architecture ✅

```
images (B, 6 slots, K=5, 3, 224, 224)
  → DINOv3 ViT-B/16 (timm, frozen) + hand-written LoRA (r=16, α=32, dropout 0.1)
      on qkv / proj / fc1 / fc2 in all 12 blocks, gradient checkpointing on
  → per-image embedding (B, 6, 5, 768)
  → slice-level gated AttentionMIL (per slot)  → slot embeddings (B, 6, 768)
  → slot-level gated AttentionMIL with slot_mask (+ slot dropout p=0.15 in training)
  → study embedding (B, 768)
        ├─ PerLabelHead: shared trunk (LN → Linear 768→384 → GELU)
        │                + 12 independent heads (384→64→1, dropout 0.3)  → 12 logits
        ├─ aux "any abnormal" head → 1 logit
        └─ text_proj(4096 → 768) for the contrastive loss vs. Qwen3 report embeddings
```

- ~3% of parameters trainable (LoRA + heads), measured at 3.05M / 88.7M on an earlier head design.
- A single `build_model(device, text_embed_dim)` is the only allowed construction path. It asserts that LoRA wrapped layers and that LoRA params are trainable.

### 8.2 Loss ✅

```
loss = masked_weighted_BCE(pos_weight)
     + 0.05 · decorrelation_penalty(sigmoid(logits))      # off-diagonal covariance²
     + 0.20 · aux_any_abnormal BCE
     + 0.10 · bidirectional InfoNCE(study_embed, text_proj(report_emb), T=0.1)  # valid rows only
```

- `pos_weight = ((1−p)/p)` clipped to [0.5, 5], with p from gold prevalence.
- BCE normalises by Σ(mask·weight), so gold, down-weighted weak and masked-uncertain labels mix cleanly.

### 8.3 Optimisation ✅

- AdamW with two parameter groups: LoRA LR 1e-4, heads LR 1e-3, weight decay 0.01.
- Linear warmup (200 steps) then cosine decay, written by hand (no `transformers` utilities).
- Grad-clip 1.0, fp16 autocast + GradScaler, batch size 4, 15 epochs.
- Mid-epoch checkpoint every 300 steps and best-by-val-AUC checkpoint.
- Checkpoint resume cannot restore mid-epoch DataLoader position, so a resume re-runs the interrupted epoch.

### 8.4 Evaluation / logging ✅

- Per-label val AUC, Brier, F1@0.5 and mean confidence (|p−0.5|·2).
- Per-label train loss breakdown.
- Weak-label calibration diagnostic: correlation between LLM-derived weight and model correctness on weak data.
- All logged to W&B (project `rsna-knee-abnormality`), including per-component losses and data-load vs GPU step time.

### 8.5 Cached-feature fast path ✅ (separate tool)

- `precompute_backbone_features` caches frozen (LoRA-off) DINOv3 features, plus `slot_mask`, to `/kaggle/working/cached_backbone_features.pt`. It has an existence check and is single-definition.
- `train_and_eval_fold` trains only AttentionMIL + PerLabelHead on cached tensors, with 5-fold CV over the 58 gold studies, in seconds per fold.
- **It cannot speed up the LoRA run.** LoRA changes the backbone every step, so pre-LoRA cached features would go stale immediately.
- Use it for multi-fold AUC estimates, cheap ablations of heads, losses and dropout, and as an Efficiency Prize candidate.
- Its AUC is a **relative** signal. Absolute numbers will sit below the full LoRA + contrastive model.

### 8.6 Design decisions and rejections

- ❌ **Hard normal→abnormal gating.** There are no normal exemplars in gold, and an early error caps recall for every label. It also formalises the representation collapse we diagnosed. Replaced by independent heads plus a soft auxiliary "any abnormal" head.
- ❌ **RAG / text at inference.** The test set has no reports and RAG is a generation technique.
- ❌ **AlexNet.** Legacy backbone from MRNet. DINOv3 is strictly better.
- ❌ **`peft`.** Dependency failures, so we use custom LoRA.
- ⏸ **GLoRIA-style local alignment.** Only global ConVIRT-style alignment is implemented.

---

## 9. Experiment History

| Run | Setup                                                                                                                                      | Val macro AUC                                                                                                       | Notes                                                                                                                                                         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A   | Accidentally **no LoRA** (backbone frozen, heads only), original single-head design                                                        | .6816, .6795, .6758 (3 epochs)                                                                                      | The checkpoint lacked LoRA keys. The bug was an out-of-order cell rebuilding a plain backbone. Led to the `build_model` asserts.                              |
| B   | LoRA proper, original architecture (shared linear head, no contrastive, no sampler)                                                        | .7015, .7590, .7610, .7543, **.7615**, .7419, .7483, .7355, .7519 (stopped after epoch 11)                          | Peak at epoch 5, then decline while train loss fell (.78→.31). Bootstrap 95% CI [0.662, 0.845], median 0.770, so epoch-to-epoch differences are mostly noise. |
| C   | New bundle: per-label heads, decorrelation, aux head, slot dropout, contrastive text alignment, engineered diff channels, weighted sampler | .6679, .7004, .7056, .6858, .7083, .6951, .7079, .6968, .7216, .7522, .7535, .7463, .7451, **.7554 (ep 14)**, .7497 | Train loss .96→.24. No clear overfit decline. Noisy plateau ~0.745–0.755 over epochs 10–15. ~37 min/epoch, ~9.5 h total, and the session ended afterward.     |

### Error analysis of Run B (diagnostic battery)

- Confidence on gold-val vs weak-train: mean extremeness 0.777 vs 0.811. The weak-label memorisation hypothesis is only weakly supported.
- **Representation collapse:** mean |r| between predicted label logits was **0.366**, versus **0.197** in the true gold correlations. The model sprayed one "abnormal" direction across the OA/effusion/synovitis/meniscus heads.
- Per-label confusion (n=12): ACL, Fracture and Lateral Meniscus had **0 true positives**. The correlated cluster had many false positives.
- Slot attention ignored the "std" sequences (Sagittal_std/Coronal_std ≈ 0.05). It leaned on Axial_fs (~0.40) and Coronal_fs (~0.27). This is a plausible cause of the ACL/meniscus failures, since those are read on non-fat-sat PD/T1 images.
- Synovitis F1 sat flat at 0.62 for several epochs. A direct check ruled out prediction collapse (probabilities [0.03, 0.999, 0.001, 0.992]), so it was a fixed-threshold artefact on a tiny val set.
- Run C's architecture changes were designed against this diagnosis. **Run C has not yet been error-analysed.**

---

## 10. Engineering Lessons (notebook hygiene)

1. **One model-construction path** (`build_model`), and never instantiate `KneeMRIModel` directly. Stale-backbone bugs came from four parallel paths.
2. **Rebuild `sampler` whenever `train_ids` changes** (the `IndexError: index 4392 out of bounds` bug). Assert `len(sample_weights) == len(train_ds.study_ids)`.
3. **Set `TEXT_EMBED_DIM` before building the model.** `text_proj.in_features` cannot be resized after construction.
4. **A silent `except` must not catch systematic bugs.** The zero-filled embeddings problem came from a broad `except` hiding a shape error.
5. **Pandas reductions are all-or-nothing.** A few string confidences broke a 4.7k-row aggregation, so coerce dtypes first.
6. **Slow epochs were caused by inconsistent `num_workers`, stale rebuilds and RAM pressure, not the model.** `num_workers=2` is the stable setting. At 0 workers an epoch took ~6.5 s/it, which is not viable.
7. **Disk and memory:** per-file `.npy` caches plus resumable loops. Check `df -h` and `free -h` when training behaves oddly.
8. **Notebook issues found in the last review (apply if not yet done):**
   - Delete the dead "Model Sanity" cell. It references `train_ds` (deleted earlier), `masked_weighted_bce` (never defined) and a 3-value unpack of a 4-value `forward`.
   - Cell calling `weak_failures` and `uncertain_synovitis` need their defining lines restored.
   - Remove the duplicate `pos_weight` definition.
   - Keep a single `precompute_backbone_features` definition and a single cache path.
   - Remove the backbone-cache function from the text-embedding section. The two caches are unrelated (text: Qwen3 vectors per report; backbone: DINOv3 features per study).
9. **Run long jobs as Kaggle commits ("Save & Run All").** A 9.5 h interactive run hit session limits.

---

## 11. Post-Processing and Tuning Plan

### 11.1 Immediate (error analysis on Run C best checkpoint)

Load `best_model.pt` through `build_model` and `load_state_dict`, then rerun the diagnostic battery:

1. Predicted vs true correlation heatmap. **Is mean |r| now near 0.197?** This is the key test of the per-label heads + decorrelation penalty.
2. Per-label AUC and confusion table. Are ACL, Fracture and Lateral Meniscus off zero?
3. Slot-attention distribution. Are the std slots now used?
4. Gold vs weak confidence histogram.
5. Worst-study inspection.
6. Bootstrap CI on val AUC.

### 11.2 Evaluation reliability 🔶

- A single 11-study fold is too noisy. Use the cached-feature 5-fold loop for relative comparisons.
- For the full model, consider repeated seeds or fewer folds if compute allows.
- Never pick hyperparameters off single-epoch AUC deltas.

### 11.3 Hyperparameter tuning (W&B sweeps) 🔶

Run cheap sweeps on the cached-feature loop first (heads and losses). Reserve a small number of real LoRA runs. Use short runs (3–5 epochs) or Hyperband early termination.

| Group               | Parameters                                                                         |
| ------------------- | ---------------------------------------------------------------------------------- |
| Weak-label handling | `WEAK_LABEL_BASE_WEIGHT` (0.1–0.5), confidence weighting on/off, `pos_weight` clip |
| Regularisation      | weight decay, head dropout, slot dropout p, LoRA dropout                           |
| Capacity            | LoRA rank/alpha (r=8/16/32), `head_hidden`, which layers get LoRA                  |
| Optimiser           | LoRA LR, head LR, warmup, epochs, cosine floor                                     |
| Auxiliary losses    | decorrelation weight, contrastive weight and temperature, aux weight               |
| Data                | K_SLICES (3/5/7), sampler boost factor, input size, target FOV                     |

### 11.4 Candidate improvements, in rough priority 🔶

1. **Lower `WEAK_LABEL_BASE_WEIGHT`.** It directly targets overconfidence and weak-label noise (floor of ~82% agreement).
2. **Query-based label attention** (ML-Decoder / C-Tran style): one learned query per label cross-attending to slice or slot features, so ACL can read different evidence than Baker's.
3. **`vit_small` backbone** (≈21M params). AnyMC3D suggests adapter strategy matters more than size. Also an Efficiency Prize candidate.
4. **LoRA variants:** rank sweep, LoRA on fewer layers, attention-only.
5. **Reduce `K_SLICES`** (5→3) for speed.
6. **Self-training / pseudo-labeling** from the model's confident predictions (gold-anchored).
7. **Improve the labeler:** re-prompt specific labels, fine-tune a small LLM on weak labels (2409.16563), or use two-pass or self-consistency voting.
8. **Better contrastive:** GLoRIA-style local alignment, tuned temperature, queue or larger effective batch (batch=4 gives a weak InfoNCE signal).
9. **Cross-modal distillation** from a report-aware teacher.
10. **Ensembling** across seeds, folds and backbones with rank averaging (AUC is rank-based), plus horizontal-flip TTA.
11. **EMA/SWA** of weights to reduce epoch-to-epoch noise.
12. **Centered joint cropping**, only as a last-ditch option.

### 11.5 Efficiency Prize ideas 🔶 (unverified until measured)

- `vit_small`, lower K, fp16 inference, LoRA weights merged into the base layers for inference, `torch.compile`.
- Frozen-backbone + small-head variant (the cached-feature model).
- Distillation from the `vit_base` LoRA model into a smaller student.
- Quantization helps **inference** cost. It does not fix training OOMs, which are activation-bound. Gradient checkpointing, fp16 and batch size are the right levers there. Validate any quantization against AUC.

---

## 12. Submission Plan

**Constraints (code competition):**

- Inference notebook, internet **off**, runtime limit per the rules (one team's notes say ≤ 9 h). Verify on the Rules page.
- ~1,300 test studies. The real test replaces the placeholder 3-study example.
- **No Report column at test time.** Image-only inference.

**Packaging 🔶**

- Bundle everything as Kaggle Datasets: DINOv3 timm weights (no `hf_hub_download` at inference), the LoRA + head checkpoint, and the code for the dataset, model and preprocessing.
- The inference model only needs the vision path: backbone + LoRA, slice/slot MIL, and `PerLabelHead` logits. Drop `text_proj`, the aux head and all losses.
- Re-use the exact training preprocessing: percentile clip, physical-aware resize (180 mm / 224 px), K=5 linspace sampling, diff-channels, ImageNet normalisation, 6-slot routing, slot mask.
- Keep resilient DICOM loading and codec support (`pylibjpeg`, `gdcm`). Test transfer syntaxes may differ from train.
- Read per-series metadata from `test_series.csv` and handle missing slots through the mask. Plane routing is the same as training.

**Output.** CSV with header `StudyInstanceUID, ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture`, one row per test study, probabilities in [0,1], no NaN. Validate against `sample_submission.csv`.

**Pre-submit checks 🔶**

- Time the inference on a few hundred training studies and extrapolate to 1,300. We have not measured inference speed.
- Verify the 3-study example run end to end with internet disabled.
- Compare predictions from the checkpoint loaded in the inference notebook against training-time evaluation, to catch preprocessing drift.
- Optional flip TTA (a cheap AUC gain, double the runtime).

**Selection strategy.**

- Do not tune to public LB movements, since the top of the board looks probed.
- Select final submissions using CV (cached-feature folds plus bootstrap), not single-epoch val AUC.
- Pick two final submissions: one accuracy-oriented, such as an ensemble, and one efficiency-oriented, such as `vit_small` or frozen-head.
- Log final artifacts (parquet caches, weak-label JSONL, best checkpoint) to W&B so nothing depends on session lifetime.

---

## 13. Open Questions / Risks

- **Validation noise.** n=11–12 val studies. Real gains of 0.02–0.03 AUC are hard to see.
- **Weak-label ceiling.** ~82% agreement with gold, plus directional over-calling of "present".
- **Distribution shift.** Prevalence and site mix may differ at test time. Gold prevalence is curated, not natural.
- **Diff-channel experiment.** Engineered channels are a shift from RGB pretraining. Whether they help is not isolated, since Run C changed many things at once. A clean ablation is needed.
- **Contrastive weight.** Batch size 4 makes InfoNCE weak. Its benefit is unmeasured.
- **Compliance.** Rule 4.b and the hosted-LLM question are unresolved by the host. Keep all LLM work local.
- **Training cost.** 37 min/epoch limits how many full runs are possible, so use the cached-feature loop for most decisions.
- **Unverified claims.** The "many teams ≥ 0.9" claim has no confirming source. The 0.809 public notebook is the only well-documented strong baseline.

---

## 14. Workflow Status (Original 11-Stage Plan)

| Stage                                                     | Status                                            |
| --------------------------------------------------------- | ------------------------------------------------- |
| 1. Data loading & audit                                   | ✅                                                |
| 2. Thorough EDA (images, labels, text) + weak-label pilot | ✅                                                |
| 3. Dataset / augmentation                                 | ✅                                                |
| 4. Model architecture                                     | ✅ (v2 with per-label heads, contrastive, aux)    |
| 5. Training loop                                          | ✅ (W&B logged, checkpointed)                     |
| 6. Training evaluation                                    | ✅ for Runs A–C. Error analysis of Run C is next. |
| 7. HPT and re-train                                       | 🔶 planned (§11.3)                                |
| 8. HPT-model evaluation                                   | 🔶                                                |
| 9. Error and submission analysis                          | 🔶                                                |
| 10. Iteration loop                                        | in progress                                       |
| 11. Finalisation / submission                             | 🔶 (§12)                                          |

## 15. Papers and References

**Read status:**

- ✅ = read by you (MRNet, AnyMC3D, ConVIRT, CLIP-in-Medical-Imaging survey).
- 📄 = not yet read in full. Whatever we know about it came from search snippets or abstracts.
- 🔶 = not read at all. We only mentioned it or planned to use it.

I only include a link where it appeared in the project's searches. Check each link before citing it.

### 15.1 Core papers, ordered by how much the project relies on them

| #   | Reference                                                                                                                                                            | Link                                                                             | Status | What we took from it                                                                                                                                          | Used in    |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| 1   | **MRNet.** Bien et al., 2018, _PLOS Medicine_. Deep-learning-assisted diagnosis for knee MRI.                                                                        | https://journals.plos.org/plosmedicine/article?id=10.1371%2Fjournal.pmed.1002699 | ✅     | Direct ancestor of the task. Per-slice CNN, max-pool over slices, logistic regression fusing the three planes. AUC 0.937 abnormal, 0.965 ACL, 0.847 meniscus. | §2.1, §8   |
| 2   | **"Revisiting 2D Foundation Models for Scalable 3D Medical Image Classification"** (AnyMC3D), arXiv 2512.12887.                                                      | https://arxiv.org/abs/2512.12887                                                 | ✅     | Frozen DINOv3 backbone plus LoRA adapters (~1M trainable params). +0.11 AUC over naive pooling. Appendix E summarises the winning RSNA solutions.             | §2.1, §8.1 |
| 3   | **ConVIRT.** Zhang et al., 2020. _Contrastive Learning of Medical Visual Representations from Paired Images and Text_, arXiv 2010.00747.                             | https://arxiv.org/abs/2010.00747                                                 | ✅     | Bidirectional image-report InfoNCE. The text branch is discarded afterward. We implemented the global version.                                                | §2.2, §8.2 |
| 4   | **"CLIP in Medical Imaging: A Survey"**, arXiv 2312.07353.                                                                                                           | https://arxiv.org/pdf/2312.07353                                                 | ✅     | Overview of ConVIRT, GLoRIA, BioViL, CheXzero and MedCLIP. Used to choose a method instead of reading each paper.                                             | §2.2       |
| 5   | **Attention-based Deep Multiple Instance Learning.** Ilse, Tomczak, Welling, ICML 2018, arXiv 1802.04712.                                                            | https://arxiv.org/abs/1802.04712                                                 | 📄     | Gated attention pooling over a bag of instances. Implemented as `AttentionMIL` at both the slice and slot levels.                                             | §2.2, §8.1 |
| 6   | **GreenRFM**, arXiv 2603.06467.                                                                                                                                      | https://arxiv.org/pdf/2603.06467                                                 | 📄     | LLM structured extraction with present/absent/uncertain labels and validate-and-retry. Blueprint for our weak-label extractor.                                | §2.2, §6   |
| 7   | **"Enhancing disease detection in radiology reports through fine-tuning lightweight LLM on weak labels"**, arXiv 2409.16563.                                         | https://arxiv.org/abs/2409.16563                                                 | 📄     | A small fine-tuned LLM can beat its noisy teacher labels. Candidate for a cheaper local labeler.                                                              | §11.4      |
| 8   | **GLoRIA.** Huang et al., ICCV 2021.                                                                                                                                 | not captured                                                                     | 📄     | Adds local patch-to-word alignment on top of global contrastive learning. Parked.                                                                             | §2.2, §8.6 |
| 9   | **CheXzero.** Tiu et al., _Nature Biomedical Engineering_. "Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning." | not captured                                                                     | 📄     | CLIP-style training on image-report pairs, zero-shot detection. Background for the contrastive branch.                                                        | §2.2       |
| 10  | **KAD.** _Knowledge-enhanced Visual-Language Pre-training on Chest Radiology Images_, _Nature Communications_.                                                       | https://www.nature.com/articles/s41467-023-40260-7                               | 📄     | Benchmarks ConVIRT, GLoRIA, BioViL and CheXzero against each other, for relative-performance intuition.                                                       | §2.2       |

### 15.2 RSNA precedent: winning solutions and datasets

| Reference                                                                                      | Link                                                                                              | Status | What we took from it                                                                                                                            |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| RSNA 2022 Cervical Spine Fracture, 1st place (Qishen Ha), Kaggle discussion                    | https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection/discussion/362787 | 📄     | 2.5D input, 2D backbone, LSTM across slices.                                                                                                    |
| RSNA 2022 Cervical Spine, performance of winning algorithms (_Radiology: AI_)                  | https://pubs.rsna.org/doi/full/10.1148/ryai.230256 (PMC: PMC10831508)                             | 📄     | Surfaced in early searches. Check the link.                                                                                                     |
| RSNA 2022 Cervical Spine, 5th place (pascal-pfeiffer), GitHub                                  | https://github.com/pascal-pfeiffer/kaggle-rsna-2022-5th-place                                     | 📄     | Surfaced in early searches as another 2.5D solution.                                                                                            |
| RSNA 2023 Abdominal Trauma, 1st place (Nischaydnk et al.), GitHub                              | https://github.com/Nischaydnk/RSNA-2023-1st-place-solution                                        | 📄     | Triplet-slice 2.5D input, CNN→GRU, auxiliary segmentation heads.                                                                                |
| RSNA 2023 Abdominal Trauma, 1st place, Kaggle discussion                                       | https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection/discussion/447449        | 📄     | Write-up for the same solution.                                                                                                                 |
| RSNA 2024 Lumbar Spine Degenerative Classification, writeups page (1st place, "Avengers Team") | https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups   | 📄     | Localize-then-classify, multiview crops, attention-MIL across slices and views. We did not find a direct link to the 1st-place write-up itself. |
| **RATIC dataset paper**, arXiv 2405.19595 (RSNA Abdominal Traumatic Injury CT)                 | https://arxiv.org/pdf/2405.19595                                                                  | 🔶     | Surfaced in searches. Not read.                                                                                                                 |

### 15.3 Models, weights and tooling

| Resource                                                                                               | Link or ID                                                                                                                                       | Used for                                                                                          |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| **DINOv3** (Meta AI, Aug 2025). General-purpose self-supervised ViT family, trained on natural images. | HF: `facebook/dinov3-vitb16-pretrain-lvd1689m`. timm weights: `timm/vit_base_patch16_dinov3.lvd1689m` (also `vit_small_patch16_dinov3.lvd1689m`) | Frozen backbone, loaded through `timm`. We did not read the paper itself.                         |
| **LoRA.** Hu et al., 2021, arXiv 2106.09685                                                            | Cited from memory, not from a project search.                                                                                                    | Basis for our hand-written `LoRALinear`. We did not read it.                                      |
| **Qwen3-8B** (and its GGUF build)                                                                      | `Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-GGUF` (file `Qwen3-8B-Q4_K_M.gguf`)                                                                              | Local weak-label extractor and text-embedding generator (via `llama-cpp-python`).                 |
| DINOv2 baselines in radiology                                                                          | Search snippet citing Baharoon et al., 2023                                                                                                      | 🔶 Suggested that DINOv2 transfers to radiology without medical-specific pretraining. Unverified. |

### 15.4 Competition and community sources

| Source                                                | Link                                                                                                                                                                                                                | Note                                                                                                                     |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Kaggle competition page                               | https://www.kaggle.com/competitions/rsna-knee-abnormality-detection                                                                                                                                                 | Check Rules, Data and Evaluation tabs.                                                                                   |
| Kaggle leaderboard                                    | https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/leaderboard                                                                                                                                     | We saw top-10 scores of 0.943–0.952, which look probed or overfit.                                                       |
| RSNA challenge pages                                  | https://www.rsna.org/artificial-intelligence/ai-image-challenge/knee-mri-ai-challenge and https://www.rsna.org/news/2026/august/ai-challenge-knee-mri                                                               | Source of the dataset and annotation description.                                                                        |
| AuntMinnie and RuntimeWire coverage                   | https://www.auntminnie.com/imaging-informatics/artificial-intelligence/news/15831808/rsna-launches-2026-knee-abnormality-detection-ai-challenge and https://runtimewire.com/article/rsna-knee-mri-ai-challenge-2026 | Launch coverage.                                                                                                         |
| Public notebook `pilkwang/rsna-knee-baseline-v1`      | https://www.kaggle.com/code/pilkwang/rsna-knee-baseline-v1                                                                                                                                                          | **0.809** public LB. Our strongest transparent external benchmark.                                                       |
| `JunhaoLiXD/RSNA_Knee_Abnormality_Detection` (GitHub) | https://github.com/JunhaoLiXD/RSNA_Knee_Abnormality_Detection                                                                                                                                                       | DINOv2-small + attention pooling + weak labels. 0.613 → 0.664 public LB. Reported that only 58 studies have gold labels. |
| `debugendless` baseline notebook                      | https://www.kaggle.com/code/debugendless/rsna-knee-abnormality-detection-baseline                                                                                                                                   | Public baseline.                                                                                                         |
| `romantamrazov` "DINOsaur V2" notebook                | https://www.kaggle.com/code/romantamrazov/rsna-knee-dinosaur-v2                                                                                                                                                     | Public DINO-based notebook.                                                                                              |
| `xiaoleilian` EDA notebook                            | https://www.kaggle.com/code/xiaoleilian/rsna26-knee-eda                                                                                                                                                             | Public EDA.                                                                                                              |
| `homeshwarnelakurthi` GitHub project                  | https://github.com/homeshwarnelakurthi/RSNA-Knee-Abnormality-Detection                                                                                                                                              | Surfaced in searches. Not examined.                                                                                      |

We did not open most of these notebooks. We saw titles and snippets only. The Kaggle notes about a ≤9h runtime, internet-off rule and a 2026-10-22 deadline came from one team's planning notes, not from an official page.

### 15.5 Techniques mentioned or planned, with no paper consulted

| Technique                                                     | Where it comes up                                                                   | Status                                                             |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| **BioViL, MedCLIP**                                           | Named in the CLIP survey as alternatives to ConVIRT/GLoRIA.                         | 🔶 not looked at                                                   |
| **ML-Decoder (Ridnik et al.) and C-Tran (Lanchantin et al.)** | Proposed for query-based label attention, with one learned query per label (§11.4). | 🔶 not looked at. Look up the original papers before implementing. |
| **CheXpert labeler** (Irvin et al.)                           | Our reasoning for why a rule-based labeler fails on multilingual text.              | 🔶 not read                                                        |
| **InfoNCE / CPC** (van den Oord et al.)                       | Underlies the contrastive loss we implemented.                                      | 🔶 not read                                                        |
| **Hyperband-style early termination**                         | Planned for W&B sweeps (§11.3).                                                     | 🔶 not read                                                        |
| **EMA / SWA weight averaging**                                | Planned to reduce epoch-to-epoch noise (§11.4).                                     | 🔶 not read                                                        |
| **Cross-modal knowledge distillation (radiology)**            | Suggested as a search topic for using a report-aware teacher (§2.3).                | 🔶 no specific paper identified                                    |

### 15.6 Suggested reading order for the unread items

1. **Ilse et al. (attention-MIL).** We already use it in two places.
2. **GreenRFM**, then **2409.16563.** They directly affect label quality, which is our main noise source.
3. **The three RSNA winning write-ups** (cervical spine, abdominal trauma, lumbar spine). They hold the most transferable engineering details: slice sampling, auxiliary losses and ensembling.
4. **GLoRIA, then KAD.** Read these only if we revisit the contrastive branch.
5. **ML-Decoder and C-Tran.** Read these before building the query-based label head.
