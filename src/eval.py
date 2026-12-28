"""Evaluation metrics, bootstrap confidence intervals, and per-label attention diagnostics.

Provides:
- `evaluate_loader`: runs inference on any DataLoader (gold_val or weak_val), returning
  macro/per-label AUC, Brier score, confidence, raw predictions, and `(12, 6)` average
  per-label slot attention weights.
- `bootstrap_macro_auc`: 95% CI via stratified-safe resampling (essential for 11-12 study gold folds).
- `plot_label_slot_attention`: 12x6 heatmap showing which MRI slots each finding attends to.
- `plot_correlation_comparison`: compares predicted vs. true gold label correlations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

from src.config import CFG


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    cfg: CFG,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Evaluate `model` over `loader` and compute macro/per-label AUC, Brier, and attention stats."""
    was_training = model.training
    model.eval()

    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_sids: list[str] = []

    # Accumulate per-label slot attention: sum over K slices -> (B, 12, S) where S=6 or 12 (dual-scale)
    n_labels = len(cfg.LABEL_COLS)
    n_slots = len(cfg.CANONICAL_SLOTS) * (2 if getattr(cfg, "USE_DUAL_SCALE", False) else 1)
    slot_attn_sum = np.zeros((n_labels, n_slots), dtype=np.float64)
    slot_present_count = np.zeros((1, n_slots), dtype=np.float64)

    amp_enabled = use_amp and torch.cuda.is_available() and str(device).startswith("cuda")

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        slot_mask = batch["slot_mask"].to(device, non_blocking=True)
        slice_pos = (
            batch["slice_pos"].to(device, non_blocking=True) if "slice_pos" in batch else None
        )

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            outputs = model(images, slot_mask, slot_dropout_p=0.0, slice_pos=slice_pos)

        all_logits.append(outputs["logits"].float().cpu().numpy())
        all_targets.append(batch["targets"].numpy())
        all_masks.append(batch["label_mask"].numpy())
        all_sids.extend(batch["study_id"])

        # attn_weights: (B, 12, 6, K) -> sum over K gives total attention mass on each slot
        attn_slot = outputs["attn_weights"].float().sum(dim=-1).cpu().numpy()  # (B, 12, 6)
        sm_np = batch["slot_mask"].numpy()  # (B, 6)
        slot_attn_sum += (attn_slot * sm_np[:, None, :]).sum(axis=0)
        slot_present_count += sm_np.sum(axis=0, keepdims=True)

    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    per_label_auc: dict[str, float] = {}
    per_label_brier: dict[str, float] = {}
    per_label_conf: dict[str, float] = {}

    for i, lbl in enumerate(cfg.LABEL_COLS):
        valid = masks[:, i] == 1.0
        if valid.sum() == 0:
            per_label_auc[lbl] = float("nan")
            per_label_brier[lbl] = float("nan")
            per_label_conf[lbl] = float("nan")
            continue

        y_true = (targets[valid, i] >= 0.5).astype(int)
        y_score = probs[valid, i]
        per_label_auc[lbl] = (
            float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else float("nan")
        )
        per_label_brier[lbl] = float(brier_score_loss(y_true, y_score))
        per_label_conf[lbl] = float(np.mean(np.abs(y_score - 0.5) * 2.0))

    macro_auc = float(np.nanmean(list(per_label_auc.values())))
    mean_brier = float(np.nanmean(list(per_label_brier.values())))
    mean_conf = float(np.nanmean(list(per_label_conf.values())))
    mean_slot_attn = slot_attn_sum / np.maximum(slot_present_count, 1.0)

    if was_training:
        model.train()

    return {
        "macro_auc": macro_auc,
        "mean_brier": mean_brier,
        "mean_conf": mean_conf,
        "per_label_auc": per_label_auc,
        "per_label_brier": per_label_brier,
        "per_label_conf": per_label_conf,
        "probs": probs,
        "targets": targets,
        "masks": masks,
        "study_ids": all_sids,
        "mean_label_slot_attn": mean_slot_attn,  # (12, 6)
    }


def bootstrap_macro_auc(
    targets: np.ndarray,
    probs: np.ndarray,
    masks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bootstrap median and 95% CI for macro AUC-ROC."""
    rng = np.random.RandomState(seed)
    n_samples, n_labels = targets.shape
    scores: list[float] = []

    for _ in range(n_boot):
        idx = rng.randint(0, n_samples, size=n_samples)
        aucs = []
        for j in range(n_labels):
            valid = masks[idx, j] == 1.0
            if valid.sum() < 2:
                continue
            yt = (targets[idx, j][valid] >= 0.5).astype(int)
            if len(np.unique(yt)) < 2:
                continue
            aucs.append(roc_auc_score(yt, probs[idx, j][valid]))
        if aucs:
            scores.append(float(np.mean(aucs)))

    arr = np.array(scores, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
    }


def plot_label_slot_attention(
    mean_label_slot_attn: np.ndarray,
    label_cols: list[str],
    slot_names: list[str],
):
    """Plot a 12x6 heatmap showing which anatomical MRI slots each finding attends to."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.DataFrame(mean_label_slot_attn, index=label_cols, columns=slot_names)
    fig_w = max(9, int(len(slot_names) * 1.1))
    fig, ax = plt.subplots(figsize=(fig_w, 6))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=1.0, ax=ax)
    ax.set_title("Per-Label Slot Importance / Gate Weight by MRI Slot (when slot present)")
    ax.set_xlabel(
        "Canonical Slot"
        if len(slot_names) == 6
        else "Dual-Scale Slot (180mm Global | 110mm Joint ROI)"
    )
    ax.set_ylabel("RSNA Finding")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    return fig


def plot_correlation_comparison(
    probs: np.ndarray,
    gold_true_corr: pd.DataFrame,
    label_cols: list[str],
):
    """Compare predicted probability correlations against true gold correlations."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    pred_corr = pd.DataFrame(probs, columns=label_cols).corr().fillna(0.0)
    triu = np.triu_indices(len(label_cols), k=1)
    true_abs = float(gold_true_corr.abs().values[triu].mean())
    pred_abs = float(pred_corr.abs().values[triu].mean())

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    sns.heatmap(gold_true_corr, ax=axes[0], cmap="coolwarm", center=0, vmin=-0.5, vmax=0.5)
    axes[0].set_title(f"True Gold Corr (mean |r|={true_abs:.3f})")
    sns.heatmap(pred_corr, ax=axes[1], cmap="coolwarm", center=0, vmin=-0.5, vmax=0.5)
    axes[1].set_title(f"Predicted Corr (mean |r|={pred_abs:.3f})")
    sns.heatmap(
        pred_corr - gold_true_corr, ax=axes[2], cmap="coolwarm", center=0, vmin=-0.5, vmax=0.5
    )
    axes[2].set_title("Difference (Pred - True)")
    plt.tight_layout()
    return fig, {"true_mean_abs_r": true_abs, "pred_mean_abs_r": pred_abs}
