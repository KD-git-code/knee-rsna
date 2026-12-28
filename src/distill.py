"""Round-2 Soft-Label Self-Distillation (Noisy Student / Confident Learning).

Why this breaks the ~82% Qwen3 weak-label ceiling:
1. Runs our calibrated multi-family Teacher ensemble (e.g. 0.906 Public / 0.884 Private
   ConvNeXt-Small + ResNet50d + DINOv3-Small + Swin-Small) with **4-View TTA** directly
   over the cached `.npz` training volumes (~15-20 min on 1xT4, zero raw DICOM decoding!).
2. Keeps all **58 radiologist gold studies 100% untouched** (`target in {0.0, 1.0}`, `weight = 1.0`).
3. For non-gold studies, produces denoised continuous soft targets:
   - Standard blend: `y_distill = alpha * p_teacher + (1 - alpha) * y_qwen_smooth`
   - **Confident-Learning disagreement override:** when the Teacher ensemble strongly
     disagrees with Qwen3 (`|p_teacher - y_qwen| >= disagree_thresh`), shifts trust toward
     the Teacher (`0.85 * p_teacher + 0.15 * y_qwen_smooth`) so hard LLM hallucinations
     stop corrupting Student gradients.
   - **Uncertain-label recovery:** where Qwen3 abstained (`mask == 0`), recovers high-
     confidence Teacher predictions (`p >= recover_pos` or `p <= recover_neg`) as soft
     pseudo-labels (`weight = recover_weight`).
4. Marks distilled rows with `is_distilled = True` so `CachedKneeMRIDataset` preserves their
   continuous probabilities verbatim without re-applying `WEAK_POS_SMOOTH / WEAK_NEG_SMOOTH`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import CFG
from src.dataset import CachedKneeMRIDataset
from src.ensemble import apply_ensemble_config
from src.infer import _forward_tta_probs, load_inference_model


@torch.no_grad()
def generate_teacher_soft_labels(
    named_ckpt_paths: dict[str, Path | str],
    ensemble_cfg: dict[str, Any],
    study_ids: list[str],
    unified_labels_df: pd.DataFrame,
    volumes_dir: Path,
    device: torch.device | str,
    roi110_volumes_dir: Path | None = None,
    use_tta: bool = True,
    use_z_tta: bool = True,
    use_ema: bool = True,
    use_amp: bool = True,
    batch_size: int = 4,
    num_workers: int = 2,
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Run calibrated Teacher ensemble with 4-View TTA over cached `.npz` volumes (zero DICOM I/O).

    Returns `(ordered_study_ids, blended_soft_probs_(N, 12), raw_probs_by_model)`.
    """
    assert len(named_ckpt_paths) > 0, "Provide at least one Teacher checkpoint"
    amp_enabled = use_amp and torch.cuda.is_available() and str(device).startswith("cuda")

    loaded: list[tuple[str, torch.nn.Module, CFG]] = []
    for name, ckpt_path in named_ckpt_paths.items():
        model, m_cfg = load_inference_model(ckpt_path, device=device, use_ema=use_ema)
        loaded.append((name, model, m_cfg))

    # Build a single shared cached DataLoader returning full K_CACHE=12 slices for 4-View TTA
    rep_cfg = loaded[0][2]
    loader_cfg = CFG(
        K_CACHE=rep_cfg.K_CACHE,
        K_SLICES=rep_cfg.K_CACHE,  # keep all 12 cached slices so _forward_tta_probs runs even+odd z-TTA
        INPUT_SIZE=rep_cfg.INPUT_SIZE,
        USE_DUAL_SCALE=rep_cfg.USE_DUAL_SCALE,
        INPUT_CHANNEL_MODE=getattr(rep_cfg, "INPUT_CHANNEL_MODE", "gray3"),
        NORM_MODE=getattr(rep_cfg, "NORM_MODE", "slice"),
        PREPROC_25D_MODE=getattr(rep_cfg, "PREPROC_25D_MODE", "single"),
        RETURN_UINT8_IMAGES=True,
        USE_STRATIFIED_SLICE_SAMPLING=False,
        USE_CONTRASTIVE=False,
    )
    ds = CachedKneeMRIDataset(
        study_ids=study_ids,
        unified_labels_df=unified_labels_df,
        volumes_dir=volumes_dir,
        cfg=loader_cfg,
        mode="val",
        roi110_volumes_dir=roi110_volumes_dir,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    ordered_sids: list[str] = []
    accum: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in loaded}

    for batch in tqdm(loader, desc=f"Teacher 4-View TTA ({len(loaded)} models)"):
        images = batch["images"].to(device, non_blocking=True)
        slot_mask = batch["slot_mask"].to(device, non_blocking=True)
        slice_pos = (
            batch["slice_pos"].to(device, non_blocking=True) if "slice_pos" in batch else None
        )
        ordered_sids.extend(batch["study_id"])

        for name, model, m_cfg in loaded:
            probs = _forward_tta_probs(
                model=model,
                images=images,
                slot_mask=slot_mask,
                slice_pos=slice_pos,
                use_tta=use_tta,
                use_z_tta=use_z_tta,
                k_slices=m_cfg.K_SLICES,
                amp_enabled=amp_enabled,
            )
            accum[name].append(probs.cpu().numpy())

    raw_probs_by_model = {name: np.concatenate(parts, axis=0) for name, parts in accum.items()}
    blended = apply_ensemble_config(raw_probs_by_model, ensemble_cfg)

    for _, model, _ in loaded:
        del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ordered_sids, blended, raw_probs_by_model


def build_distilled_label_table(
    unified_labels_df: pd.DataFrame,
    teacher_sids: list[str],
    teacher_probs: np.ndarray,
    cfg: CFG,
    teacher_alpha: float = 0.65,
    disagree_thresh: float = 0.65,
    disagree_teacher_alpha: float = 0.85,
    recover_uncertain: bool = True,
    recover_pos_thresh: float = 0.80,
    recover_neg_thresh: float = 0.10,
    recover_weight: float = 0.30,
    distilled_weight_scale: float = 1.25,
    save_path: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build `distilled_labels_v2.parquet` combining Teacher soft labels with Qwen3 weak labels.

    Invariants:
      - Gold studies (`is_gold == True`) are NEVER modified (`is_distilled = False`).
      - Placeholder studies (`is_placeholder == True`) remain masked out (`mask = 0.0`).
      - Non-gold supervised labels are blended smoothly; strong Teacher-vs-Qwen3 disagreements
        shift weight toward the Teacher; high-confidence uncertain entries can be recovered.
    """
    df = unified_labels_df.copy().reset_index(drop=True)
    df["is_distilled"] = False

    teacher_map = {str(sid): i for i, sid in enumerate(teacher_sids)}
    n_distilled_studies = 0
    n_disagreements = 0
    n_recovered_uncertain = 0
    abs_diffs: list[float] = []

    for row_idx in range(len(df)):
        sid = str(df.at[row_idx, "StudyInstanceUID"])
        is_gold = bool(df.at[row_idx, "is_gold"])
        is_placeholder = bool(df.at[row_idx, "is_placeholder"])
        if is_gold or is_placeholder or sid not in teacher_map:
            continue

        p_vec = teacher_probs[teacher_map[sid]]
        df.at[row_idx, "is_distilled"] = True
        n_distilled_studies += 1

        for j, lbl in enumerate(cfg.LABEL_COLS):
            p_t = float(np.clip(p_vec[j], 0.01, 0.99))
            orig_t = float(df.at[row_idx, f"{lbl}__target"])
            orig_m = float(df.at[row_idx, f"{lbl}__mask"])
            orig_w = float(df.at[row_idx, f"{lbl}__weight"])

            if orig_m > 0.5:
                y_qwen_smooth = cfg.WEAK_POS_SMOOTH if orig_t >= 0.5 else cfg.WEAK_NEG_SMOOTH
                diff = abs(p_t - orig_t)
                abs_diffs.append(diff)
                if diff >= disagree_thresh:
                    # Confident-Learning damping: strong Teacher disagreement -> trust Teacher more
                    n_disagreements += 1
                    new_t = (
                        disagree_teacher_alpha * p_t
                        + (1.0 - disagree_teacher_alpha) * y_qwen_smooth
                    )
                    new_w = orig_w * 0.85
                else:
                    new_t = teacher_alpha * p_t + (1.0 - teacher_alpha) * y_qwen_smooth
                    new_w = min(0.60, orig_w * distilled_weight_scale)
                df.at[row_idx, f"{lbl}__target"] = float(np.clip(new_t, 0.01, 0.99))
                df.at[row_idx, f"{lbl}__weight"] = float(new_w)
            elif recover_uncertain and (p_t >= recover_pos_thresh or p_t <= recover_neg_thresh):
                n_recovered_uncertain += 1
                df.at[row_idx, f"{lbl}__target"] = p_t
                df.at[row_idx, f"{lbl}__mask"] = 1.0
                df.at[row_idx, f"{lbl}__weight"] = float(recover_weight)

    stats = {
        "distilled_studies": n_distilled_studies,
        "strong_disagreements_damped": n_disagreements,
        "uncertain_labels_recovered": n_recovered_uncertain,
        "mean_abs_teacher_vs_qwen_diff": float(np.mean(abs_diffs)) if abs_diffs else 0.0,
    }
    print(
        f"[distill] Distilled {n_distilled_studies} studies | "
        f"disagreements damped={n_disagreements} | "
        f"uncertain recovered={n_recovered_uncertain} | "
        f"mean |p_teacher - y_qwen|={stats['mean_abs_teacher_vs_qwen_diff']:.4f}"
    )

    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_p, index=False)
        print(f"[distill] Saved distilled label table -> {out_p}")

    return df, stats
