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
from src.dataset import _assemble_slice_channels, _select_slice_indices, _subsample_slices
from src.model import build_model
from src.preprocess import build_series_routing_table, extract_study_volume
from src.train import ModelEMA, load_checkpoint


# ---------------------------------------------------------------------------
# 1. On-the-Fly Test Dataset (Exact Parity with Cached Stage 1 Preprocessing)
# ---------------------------------------------------------------------------

class TestKneeMRIDataset(Dataset):
    """Reads `test_series/` DICOMs using the exact Stage 1 preprocessing pipeline.

    When `keep_full_k=True` (used for 2-pass even/odd `z`-TTA when `K_SLICES < K_CACHE`),
    returns all `K_CACHE` uint8 slices once so `predict_single_model` runs both `z`-passes
    on GPU with zero extra DICOM I/O.
    """

    def __init__(
        self,
        study_ids: list[str],
        routing_df: pd.DataFrame,
        series_dir: Path,
        cfg: CFG,
        keep_full_k: bool = False,
    ) -> None:
        self.study_ids = list(study_ids)
        self.series_dir = Path(series_dir)
        self.cfg = cfg
        self.keep_full_k = keep_full_k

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
        return_u8 = bool(getattr(self.cfg, "RETURN_UINT8_IMAGES", True)) or self.keep_full_k
        vol_u8, slot_mask, _ = extract_study_volume(
            study_id=study_id,
            study_routing_df=study_routing,
            series_dir=self.series_dir,
            cfg=self.cfg,
            k_slices=self.cfg.K_CACHE,
        )
        k_cache = vol_u8.shape[1]
        if self.keep_full_k:
            idxs = list(range(k_cache))
        else:
            idxs = _select_slice_indices(k_cache, self.cfg.K_SLICES, stratified=False)
            vol_u8 = vol_u8[:, idxs]
        base_pos = np.array(idxs, dtype=np.float32) / float(max(1, k_cache - 1))
        slice_pos = np.broadcast_to(base_pos[None, :], (vol_u8.shape[0], len(idxs))).copy()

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
            if not self.keep_full_k:
                roi_u8 = roi_u8[:, idxs]
            slot_mask = np.concatenate([slot_mask, roi_mask], axis=0)
            slice_pos = np.concatenate([slice_pos, slice_pos], axis=0)
            if return_u8:
                images = np.concatenate([vol_u8, roi_u8], axis=0)
            else:
                vol_f32 = vol_u8.astype(np.float32) * (1.0 / 255.0)
                roi_f32 = roi_u8.astype(np.float32) * (1.0 / 255.0)
                imgs_global = _assemble_slice_channels(vol_f32, slot_mask[:6], self._mean, self._std, channel_mode)
                imgs_roi = _assemble_slice_channels(roi_f32, roi_mask, self._mean, self._std, channel_mode)
                images = np.concatenate([imgs_global, imgs_roi], axis=0)
        else:
            if return_u8:
                images = vol_u8
            else:
                vol_f32 = vol_u8.astype(np.float32) * (1.0 / 255.0)
                images = _assemble_slice_channels(vol_f32, slot_mask, self._mean, self._std, channel_mode)

        return {
            "study_id": study_id,
            "images": torch.from_numpy(images),          # (S, K, H, W) uint8 or (S, K, 3, H, W) f32
            "slot_mask": torch.from_numpy(slot_mask),    # (S,)
            "slice_pos": torch.from_numpy(slice_pos),    # (S, K)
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

def _mirror_knee_batch(
    images: torch.Tensor,
    slice_pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """3D-accurate Left <-> Right knee mirror on `(B, S, K, ...)` (works on 5D uint8 & 6D float)."""
    mirrored = images.clone()
    pos_flip = slice_pos.clone() if slice_pos is not None else None
    n_s = mirrored.shape[1]
    for offset in (0, 6) if n_s == 12 else (0,):
        # Sagittal slots: reverse slice order along K (dim=2)
        mirrored[:, offset : offset + 2] = torch.flip(mirrored[:, offset : offset + 2], dims=[2])
        if pos_flip is not None:
            pos_flip[:, offset : offset + 2] = 1.0 - torch.flip(pos_flip[:, offset : offset + 2], dims=[2])
        # Coronal & Axial slots: horizontal flip along W (dim=-1)
        mirrored[:, offset + 2 : offset + 6] = torch.flip(mirrored[:, offset + 2 : offset + 6], dims=[-1])
    return mirrored, pos_flip


@torch.no_grad()
def predict_single_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    use_tta: bool = True,
    use_amp: bool = True,
    use_z_tta: bool = True,
    k_slices: int | None = None,
) -> tuple[list[str], np.ndarray]:
    """Run inference on `loader` with optional 3D mirror TTA and 2-pass even/odd `z`-TTA.

    When `use_z_tta=True` and `loader` supplies `K_CACHE > k_slices` slices (e.g. 12 cached
    slices for a `K=6` dual-scale model), evaluates BOTH the even bin `[0,2,4,6,8,10]` and
    odd bin `[1,3,5,7,9,11]` passes on GPU — covering 100% of cached slices with zero extra I/O.
    """
    model.eval()
    amp_enabled = use_amp and torch.cuda.is_available() and str(device).startswith("cuda")
    target_k = int(k_slices) if k_slices is not None else int(getattr(model, "k_slices", 12))

    all_sids: list[str] = []
    all_probs: list[np.ndarray] = []

    for batch in tqdm(loader, desc="Predicting"):
        images = batch["images"].to(device, non_blocking=True)
        slot_mask = batch["slot_mask"].to(device, non_blocking=True)
        slice_pos = batch["slice_pos"].to(device, non_blocking=True) if "slice_pos" in batch else None
        k_in = images.shape[2]

        if use_z_tta and k_in > target_k:
            z_passes: list[list[int]] = [
                _select_slice_indices(k_in, target_k, z_pass="even"),
                _select_slice_indices(k_in, target_k, z_pass="odd"),
            ]
        elif k_in > target_k:
            z_passes = [_select_slice_indices(k_in, target_k, stratified=False)]
        else:
            z_passes = []

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            if z_passes:
                prob_accum = None
                for idxs in z_passes:
                    idx_t = torch.tensor(idxs, device=images.device, dtype=torch.long)
                    imgs_p = images.index_select(2, idx_t)
                    if slice_pos is not None:
                        pos_p = slice_pos.index_select(2, idx_t)
                    else:
                        base_p = idx_t.float() / float(max(1, k_in - 1))
                        pos_p = base_p.view(1, 1, -1).expand(images.shape[0], images.shape[1], -1).contiguous()

                    logits = model(imgs_p, slot_mask, slot_dropout_p=0.0, slice_pos=pos_p)["logits"]
                    p = torch.sigmoid(logits.float())
                    if use_tta:
                        mirrored, pos_flip = _mirror_knee_batch(imgs_p, pos_p)
                        logits_flip = model(mirrored, slot_mask, slot_dropout_p=0.0, slice_pos=pos_flip)["logits"]
                        p = 0.5 * (p + torch.sigmoid(logits_flip.float()))
                    prob_accum = p if prob_accum is None else (prob_accum + p)
                probs = prob_accum / float(len(z_passes))
            else:
                logits = model(images, slot_mask, slot_dropout_p=0.0, slice_pos=slice_pos)["logits"]
                probs = torch.sigmoid(logits.float())
                if use_tta:
                    mirrored, pos_flip = _mirror_knee_batch(images, slice_pos)
                    logits_flip = model(mirrored, slot_mask, slot_dropout_p=0.0, slice_pos=pos_flip)["logits"]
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
    use_z_tta: bool = True,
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
        keep_full_k = bool(use_z_tta and model_cfg.K_SLICES < model_cfg.K_CACHE)
        ds = TestKneeMRIDataset(study_ids, routing_df, series_dir, model_cfg, keep_full_k=keep_full_k)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        pred_sids, probs = predict_single_model(
            model,
            loader,
            device=device,
            use_tta=use_tta,
            use_z_tta=use_z_tta,
            k_slices=model_cfg.K_SLICES,
        )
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
