"""Offline test-set inference, flip TTA, multi-checkpoint ensembling, and submission validation.

Designed for Kaggle's Internet-OFF code-competition runtime:
1. Zero network calls: loads full model architecture via `build_model(cfg, device, pretrained=False)`
   and restores both frozen backbone weights and trainable LoRA/BiGRU/Attention/EMA weights
   directly from the saved checkpoint (`.pt`).
2. Exact train/test preprocessing parity: reuses `build_series_routing_table` and
   `extract_study_volume` from `src/preprocess.py` (anatomical DICOM sorting, 10% edge trim,
   K=12 physical-FOV resize) and `_assemble_25d_triplets` from `src/dataset.py`.
3. Built-in Horizontal-Flip TTA and Multi-Checkpoint Ensembling (supports both probability
   averaging and rank averaging across folds and diverse backbones like DINOv3 + ConvNeXt + ResNet).
4. Strict submission validator checking ID alignment, columns, NaNs, and `[0, 1]` bounds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.config import CFG
from src.dataset import _assemble_slice_channels, _subsample_slices
from src.model import build_model
from src.preprocess import build_series_routing_table, extract_study_volume
from src.train import ModelEMA, load_checkpoint


# ---------------------------------------------------------------------------
# 1. On-the-Fly Test Dataset (Exact Parity with Cached Stage 1 Preprocessing)
# ---------------------------------------------------------------------------

class TestKneeMRIDataset(Dataset):
    """Reads `test_series/` DICOMs using the exact Stage 1 preprocessing pipeline."""

    def __init__(
        self,
        study_ids: list[str],
        routing_df: pd.DataFrame,
        series_dir: Path,
        cfg: CFG,
    ) -> None:
        self.study_ids = list(study_ids)
        self.series_dir = Path(series_dir)
        self.cfg = cfg

        # Group routing rows by StudyInstanceUID once for O(1) lookup per study
        self._routing_by_study: dict[str, pd.DataFrame] = {
            sid: grp.reset_index(drop=True)
            for sid, grp in routing_df.groupby("StudyInstanceUID")
        }
        self._empty_routing = routing_df.iloc[0:0].copy()
        self._mean = np.array(cfg.IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3, 1, 1)
        self._std = np.array(cfg.IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.study_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        study_id = self.study_ids[idx]
        study_routing = self._routing_by_study.get(study_id, self._empty_routing)

        channel_mode = getattr(self.cfg, "INPUT_CHANNEL_MODE", "gray3")
        vol_u8, slot_mask, _ = extract_study_volume(
            study_id=study_id,
            study_routing_df=study_routing,
            series_dir=self.series_dir,
            cfg=self.cfg,
            k_slices=self.cfg.K_CACHE,
        )
        vol_u8 = _subsample_slices(vol_u8, self.cfg.K_SLICES)
        vol_f32 = vol_u8.astype(np.float32) * (1.0 / 255.0)
        images = _assemble_slice_channels(vol_f32, slot_mask, self._mean, self._std, channel_mode)

        if getattr(self.cfg, "USE_DUAL_SCALE", False):
            roi_cfg = CFG(
                K_CACHE=self.cfg.K_CACHE,
                K_SLICES=self.cfg.K_SLICES,
                TRIM_FRAC=self.cfg.TRIM_FRAC,
                INPUT_SIZE=self.cfg.INPUT_SIZE,
                TARGET_FOV_MM=110.0,
            )
            roi_u8, roi_mask, _ = extract_study_volume(
                study_id=study_id,
                study_routing_df=study_routing,
                series_dir=self.series_dir,
                cfg=roi_cfg,
                k_slices=self.cfg.K_CACHE,
            )
            roi_u8 = _subsample_slices(roi_u8, self.cfg.K_SLICES)
            roi_f32 = roi_u8.astype(np.float32) * (1.0 / 255.0)
            imgs_roi = _assemble_slice_channels(roi_f32, roi_mask, self._mean, self._std, channel_mode)
            images = np.concatenate([images, imgs_roi], axis=0)
            slot_mask = np.concatenate([slot_mask, roi_mask], axis=0)

        return {
            "study_id": study_id,
            "images": torch.from_numpy(images),          # (6 or 12, K, 3, H, W)
            "slot_mask": torch.from_numpy(slot_mask),    # (6 or 12,)
        }


# ---------------------------------------------------------------------------
# 2. Checkpoint Loader (Auto-Reads Saved Config & Applies EMA Weights)
# ---------------------------------------------------------------------------

def _cfg_from_checkpoint(ckpt_dict: dict[str, Any], base_cfg: CFG) -> CFG:
    """Reconstruct model-relevant `CFG` fields from a checkpoint's saved config dict."""
    saved = ckpt_dict.get("config", {})
    if not isinstance(saved, dict):
        return base_cfg

    model_keys = (
        "BACKBONE_NAME",
        "K_CACHE",
        "K_SLICES",
        "TRIM_FRAC",
        "INPUT_SIZE",
        "TARGET_FOV_MM",
        "LORA_R",
        "LORA_ALPHA",
        "LORA_DROPOUT",
        "NUM_ATTN_HEADS",
        "HEAD_DROPOUT",
        "BIGRU_DROPOUT",
        "USE_CONTRASTIVE",
        "TEXT_EMBED_DIM",
        "USE_MULTI_ROI",
        "USE_QUERY_SELF_ATTN",
        "BACKBONE_MODE",
        "CNN_UNFREEZE_STAGES",
        "PROJ_DIM",
        "USE_BIGRU",
        "DROP_PATH_RATE",
        "USE_DUAL_SCALE",
        "SCALE_DROPOUT_P",
        "POOL_MODE",
        "SLOT_DIM",
        "INPUT_CHANNEL_MODE",
    )
    overrides = {k: saved[k] for k in model_keys if k in saved}
    # Older checkpoints (02, 05, 07-v1/v3) predated v4 slot_concat & gray3 -> preserve exact architecture
    overrides.setdefault("USE_MULTI_ROI", False)
    overrides.setdefault("USE_QUERY_SELF_ATTN", False)
    overrides.setdefault("PROJ_DIM", None)
    overrides.setdefault("USE_BIGRU", True)
    overrides.setdefault("DROP_PATH_RATE", 0.0)
    overrides.setdefault("USE_DUAL_SCALE", False)
    overrides.setdefault("POOL_MODE", "cross_attn")
    overrides.setdefault("INPUT_CHANNEL_MODE", "triplet")
    return CFG(**overrides)


def load_inference_model(
    ckpt_path: Path | str,
    device: torch.device | str,
    base_cfg: CFG | None = None,
    use_ema: bool = True,
) -> tuple[torch.nn.Module, CFG]:
    """Load a trained checkpoint completely offline (`pretrained=False`) with optional EMA."""
    ckpt_path = Path(ckpt_path)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = _cfg_from_checkpoint(raw_ckpt, base_cfg or CFG())
    cfg.GRAD_CHECKPOINTING = False  # never needed at inference

    model, _ = build_model(cfg, device=device, pretrained=False)
    ema = ModelEMA(model, decay=cfg.EMA_DECAY) if (use_ema and raw_ckpt.get("ema_state_dict") is not None) else None
    load_checkpoint(ckpt_path, model, device=device, ema=ema)

    # Permanently copy EMA shadow weights AND EMA buffers (BatchNorm running stats) into `model`
    if ema is not None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.shadow:
                    p.data.copy_(ema.shadow[name].to(dtype=p.dtype, device=p.device))
            for name, b in model.named_buffers():
                if name in ema.buffers:
                    b.data.copy_(ema.buffers[name].to(dtype=b.dtype, device=b.device))
        print(f"[infer] Loaded {ckpt_path.name} ({cfg.BACKBONE_NAME}, pool={cfg.POOL_MODE}) with EMA weights+buffers applied")
    else:
        print(f"[infer] Loaded {ckpt_path.name} ({cfg.BACKBONE_NAME}, pool={cfg.POOL_MODE}) with raw model weights")

    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# 3. Single-Model & Multi-Model Ensemble Prediction (with Optional Flip TTA)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_single_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    use_tta: bool = True,
    use_amp: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Run inference on `loader` with optional horizontal-flip TTA (averages probabilities)."""
    model.eval()
    amp_enabled = use_amp and torch.cuda.is_available() and str(device).startswith("cuda")

    all_sids: list[str] = []
    all_probs: list[np.ndarray] = []

    for batch in tqdm(loader, desc="Predicting"):
        images = batch["images"].to(device, non_blocking=True)
        slot_mask = batch["slot_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(images, slot_mask, slot_dropout_p=0.0)["logits"]
            probs = torch.sigmoid(logits.float())

            if use_tta:
                # 3D-accurate Left <-> Right knee mirror for both single-scale (6) and dual-scale (12) slots
                mirrored = images.clone()
                n_s = mirrored.shape[1]
                for offset in (0, 6) if n_s == 12 else (0,):
                    mirrored[:, offset : offset + 2] = torch.flip(mirrored[:, offset : offset + 2], dims=[2])
                    mirrored[:, offset + 2 : offset + 6] = torch.flip(mirrored[:, offset + 2 : offset + 6], dims=[-1])
                logits_flip = model(mirrored, slot_mask, slot_dropout_p=0.0)["logits"]
                probs = 0.5 * (probs + torch.sigmoid(logits_flip.float()))

        all_sids.extend(batch["study_id"])
        all_probs.append(probs.cpu().numpy())

    return all_sids, np.concatenate(all_probs, axis=0)


def _rank_normalize(probs: np.ndarray) -> np.ndarray:
    """Convert each label column to `[0, 1]` percentile ranks (ideal for macro AUC ensembling)."""
    out = np.zeros_like(probs, dtype=np.float64)
    n = probs.shape[0]
    denom = max(1, n - 1)
    for j in range(probs.shape[1]):
        out[:, j] = (rankdata(probs[:, j]) - 1.0) / denom if n > 1 else probs[:, j]
    return out


def predict_ensemble(
    ckpt_paths: list[Path | str],
    test_df: pd.DataFrame,
    test_series_df: pd.DataFrame,
    series_dir: Path,
    device: torch.device | str,
    cfg: CFG | None = None,
    weights: list[float] | None = None,
    use_tta: bool = True,
    use_ema: bool = True,
    blend_mode: str = "prob",
    batch_size: int = 4,
    num_workers: int = 2,
) -> pd.DataFrame:
    """Run one or more checkpoints over `test_df` and return a validated submission DataFrame.

    Parameters
    ----------
    blend_mode : {"prob", "rank"}
        `"prob"` averages raw probabilities (best for single model or same-family folds).
        `"rank"` averages per-column percentile ranks (best when blending diverse architectures
        like DINOv3 + ConvNeXt + ResNet under macro AUC-ROC).
    """
    assert len(ckpt_paths) > 0, "Provide at least one checkpoint path"
    base_cfg = cfg or CFG()

    if weights is None:
        w = np.ones(len(ckpt_paths), dtype=np.float64) / len(ckpt_paths)
    else:
        assert len(weights) == len(ckpt_paths)
        w = np.array(weights, dtype=np.float64)
        w = w / w.sum()

    # Geometrically sort test series once and reuse across all ensemble models
    routing_df = build_series_routing_table(
        test_series_df,
        series_dir,
        cache_path=None,
        max_workers=4,
    )
    study_ids = test_df["StudyInstanceUID"].tolist()

    blended = np.zeros((len(study_ids), len(base_cfg.LABEL_COLS)), dtype=np.float64)
    for idx, ckpt_path in enumerate(ckpt_paths):
        model, model_cfg = load_inference_model(ckpt_path, device=device, base_cfg=base_cfg, use_ema=use_ema)
        ds = TestKneeMRIDataset(study_ids, routing_df, series_dir, model_cfg)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        pred_sids, probs = predict_single_model(model, loader, device=device, use_tta=use_tta)
        assert pred_sids == study_ids, "StudyInstanceUID ordering mismatch during inference!"

        contrib = _rank_normalize(probs) if (blend_mode == "rank" and len(ckpt_paths) > 1) else probs.astype(np.float64)
        blended += w[idx] * contrib

        del model, loader, ds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sub = pd.DataFrame({"StudyInstanceUID": study_ids})
    for j, lbl in enumerate(base_cfg.LABEL_COLS):
        sub[lbl] = np.clip(blended[:, j], 0.0, 1.0).astype(np.float32)
    return sub


# ---------------------------------------------------------------------------
# 4. Strict Submission Validation
# ---------------------------------------------------------------------------

def validate_submission(
    sub_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
    label_cols: list[str],
) -> None:
    """Assert submission matches Kaggle's exact schema, row order, and numerical bounds."""
    expected_cols = ["StudyInstanceUID"] + list(label_cols)
    assert list(sub_df.columns) == expected_cols, f"Column mismatch: {list(sub_df.columns)} vs {expected_cols}"
    assert len(sub_df) == len(sample_sub_df), f"Row count mismatch: {len(sub_df)} vs {len(sample_sub_df)}"
    assert (sub_df["StudyInstanceUID"].values == sample_sub_df["StudyInstanceUID"].values).all(), (
        "StudyInstanceUID alignment mismatch vs sample_submission.csv!"
    )

    vals = sub_df[label_cols].values
    assert np.isfinite(vals).all(), "Submission contains NaN or Inf values!"
    assert (vals >= 0.0).all() and (vals <= 1.0).all(), "Submission probabilities out of [0, 1] range!"

    print(f"[validate_submission] PASSED — shape={sub_df.shape}, 0 NaNs, all values in [0, 1]")
    summary = pd.DataFrame(
        {
            "mean": sub_df[label_cols].mean(),
            "std": sub_df[label_cols].std(),
            "min": sub_df[label_cols].min(),
            "max": sub_df[label_cols].max(),
        }
    ).round(4)
    print(summary)
