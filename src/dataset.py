"""Fast cached-volume Dataset, on-the-fly 2.5D triplets, and dual-streamed DataLoaders.

Design goals for speed & performance:
1. Zero raw-DICOM I/O during training: reads pre-extracted `(6, K, 224, 224)` uint8
   volumes from `.npz` (or memory-mapped `.npy` if present).
2. On-the-fly 2.5D triplets `[prev, center, next]`: assembled in ~0.2 ms in background
   CPU workers, keeping natural grayscale statistics for frozen DINOv3 patch embeddings.
3. Study-consistent augmentations (all 6 slots x K slices transformed coherently):
   - Horizontal flip (`p=0.5`)
   - Mild random affine (±10° rotation, ±5% shift, 0.9–1.1x scale, MRNet-style)
   - Mild brightness/contrast jitter (±10%)
4. Asymmetric weak-label smoothing: weak `present` targets are smoothed to `0.90` and
   weak `absent` targets to `0.02` (gold labels remain crisp `0.0`/`1.0`), directly
   countering Qwen3's documented false-positive over-calling.
5. Dual-streamed prefetching: `pin_memory=True`, `prefetch_factor=2`,
   `persistent_workers=True` so batch N+1 is decoded & augmented while GPU trains batch N.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import CFG


def _subsample_slices(volume: np.ndarray, target_k: int) -> np.ndarray:
    """Evenly subsample `(S, K_cache, H, W)` -> `(S, target_k, H, W)` if `target_k < K_cache`."""
    k_cache = volume.shape[1]
    if target_k >= k_cache:
        return volume
    idxs = [int(round(i)) for i in np.linspace(0, k_cache - 1, target_k)]
    return volume[:, idxs]


def _apply_study_augmentations(
    volume_f32: np.ndarray,
    slot_mask: np.ndarray,
    cfg: CFG,
    extra_volume_f32: np.ndarray | None = None,
    extra_slot_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply study-consistent spatial & intensity augmentations to `(S, K, H, W)` in [0, 1].

    When `extra_volume_f32` (e.g. 110mm zoomed ROI scale) is provided, the EXACT same
    random 3D mirror, affine matrix, and brightness/contrast jitter are applied to both
    scales so they stay 100% geometrically synchronized.
    """
    S, K, H, W = volume_f32.shape
    sag_idxs = [i for i, (plane, _) in enumerate(cfg.CANONICAL_SLOTS) if plane == "Sagittal"]
    other_idxs = [i for i, (plane, _) in enumerate(cfg.CANONICAL_SLOTS) if plane != "Sagittal"]

    # 1. 3D-accurate Left <-> Right knee mirror
    if random.random() < cfg.AUG_HFLIP_P:
        volume_f32 = volume_f32.copy()
        if sag_idxs:
            volume_f32[sag_idxs] = volume_f32[sag_idxs, ::-1, :, :]
        if other_idxs:
            volume_f32[other_idxs] = volume_f32[other_idxs, :, :, ::-1]
        if extra_volume_f32 is not None:
            extra_volume_f32 = extra_volume_f32.copy()
            if sag_idxs:
                extra_volume_f32[sag_idxs] = extra_volume_f32[sag_idxs, ::-1, :, :]
            if other_idxs:
                extra_volume_f32[other_idxs] = extra_volume_f32[other_idxs, :, :, ::-1]

    # 2. Study-consistent mild affine (rotation + shift + scale)
    if random.random() < cfg.AUG_AFFINE_P:
        angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
        scale = random.uniform(cfg.AUG_SCALE_RANGE[0], cfg.AUG_SCALE_RANGE[1])
        tx = random.uniform(-cfg.AUG_SHIFT_FRAC, cfg.AUG_SHIFT_FRAC) * W
        ty = random.uniform(-cfg.AUG_SHIFT_FRAC, cfg.AUG_SHIFT_FRAC) * H

        mat = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        for s in range(S):
            if slot_mask[s] != 0:
                for k in range(K):
                    volume_f32[s, k] = cv2.warpAffine(
                        volume_f32[s, k], mat, (W, H),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                    )
            if extra_volume_f32 is not None and extra_slot_mask is not None and extra_slot_mask[s] != 0:
                for k in range(K):
                    extra_volume_f32[s, k] = cv2.warpAffine(
                        extra_volume_f32[s, k], mat, (W, H),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                    )

    # 3. Mild study-consistent brightness/contrast jitter (MRI scanner gain variation)
    if random.random() < cfg.AUG_JITTER_P:
        alpha = 1.0 + random.uniform(-cfg.AUG_BRIGHTNESS_CONTRAST, cfg.AUG_BRIGHTNESS_CONTRAST)
        beta = random.uniform(-cfg.AUG_BRIGHTNESS_CONTRAST, cfg.AUG_BRIGHTNESS_CONTRAST)
        for s in range(S):
            if slot_mask[s] != 0:
                volume_f32[s] = np.clip(volume_f32[s] * alpha + beta, 0.0, 1.0)
            if extra_volume_f32 is not None and extra_slot_mask is not None and extra_slot_mask[s] != 0:
                extra_volume_f32[s] = np.clip(extra_volume_f32[s] * alpha + beta, 0.0, 1.0)

    return volume_f32, extra_volume_f32


def _assemble_slice_channels(
    volume_f32: np.ndarray,
    slot_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    channel_mode: str = "gray3",
) -> np.ndarray:
    """Convert `(S, K, H, W)` in [0, 1] -> ImageNet-normalized `(S, K, 3, H, W)`.

    channel_mode:
      - `"gray3"` (default v4): replicates `[center, center, center]` so all 3 RGB channels
        are 100% pixel-aligned. Eliminates the 15-40 mm cross-slice ghosting bug that hurt
        ImageNet CNN stems (`ResNet50d`, `ConvNeXt`) when `K` slices are subsampled.
      - `"triplet"` (legacy v2/v3 compatibility): stacks `[prev, center, next]` along K.
    Missing slots (`slot_mask == 0`) remain strictly zeroed.
    """
    if channel_mode == "triplet":
        K = volume_f32.shape[1]
        prev_idx = np.clip(np.arange(K) - 1, 0, K - 1)
        next_idx = np.clip(np.arange(K) + 1, 0, K - 1)
        stacked = np.stack(
            [volume_f32[:, prev_idx], volume_f32, volume_f32[:, next_idx]],
            axis=2,
        )
    else:
        stacked = np.stack([volume_f32, volume_f32, volume_f32], axis=2)

    stacked = (stacked - mean) / std
    missing = slot_mask == 0
    if np.any(missing):
        stacked[missing] = 0.0
    return stacked.astype(np.float32, copy=False)


# Backward-compatible alias for any external callers
def _assemble_25d_triplets(
    volume_f32: np.ndarray,
    slot_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return _assemble_slice_channels(volume_f32, slot_mask, mean, std, channel_mode="triplet")


class CachedKneeMRIDataset(Dataset):
    """High-throughput PyTorch Dataset reading pre-extracted uint8 volumes.

    Supports both:
      - Compressed per-study `.npz` files (`volume` + `slot_mask`) produced by Stage 1
      - Optional uncompressed memory-mapped `.npy` (`<sid>_vol.npy` + `<sid>_mask.npy`)
    """

    def __init__(
        self,
        study_ids: list[str],
        unified_labels_df: pd.DataFrame,
        volumes_dir: Path,
        cfg: CFG,
        mode: str = "train",
        text_embeddings: dict[str, torch.Tensor] | None = None,
        roi110_volumes_dir: Path | None = None,
    ) -> None:
        self.study_ids = list(study_ids)
        self.volumes_dir = Path(volumes_dir)
        self.roi110_volumes_dir = Path(roi110_volumes_dir) if roi110_volumes_dir is not None else None
        self.use_dual_scale = bool(getattr(cfg, "USE_DUAL_SCALE", False) and self.roi110_volumes_dir is not None)
        self.cfg = cfg
        self.mode = mode
        self.is_train = mode == "train"
        self.text_embeddings = text_embeddings

        # Pre-extract label arrays into contiguous NumPy tables for O(1) __getitem__ lookup
        # (avoids slow pandas .loc inside DataLoader workers!)
        label_df = unified_labels_df.set_index("StudyInstanceUID").loc[self.study_ids]
        n = len(self.study_ids)
        n_labels = len(cfg.LABEL_COLS)

        self.is_gold = label_df["is_gold"].values.astype(bool)
        self.targets = np.zeros((n, n_labels), dtype=np.float32)
        self.masks = np.zeros((n, n_labels), dtype=np.float32)
        self.weights = np.zeros((n, n_labels), dtype=np.float32)

        for j, lbl in enumerate(cfg.LABEL_COLS):
            t = label_df[f"{lbl}__target"].values.astype(np.float32)
            # Asymmetric weak-label smoothing during training ONLY (val always uses crisp targets)
            if self.is_train:
                weak_rows = ~self.is_gold
                t_smooth = np.where(t >= 0.5, cfg.WEAK_POS_SMOOTH, cfg.WEAK_NEG_SMOOTH).astype(np.float32)
                t = np.where(weak_rows, t_smooth, t)
            self.targets[:, j] = t
            self.masks[:, j] = label_df[f"{lbl}__mask"].values.astype(np.float32)
            self.weights[:, j] = label_df[f"{lbl}__weight"].values.astype(np.float32)

        # Pre-broadcast ImageNet mean/std for fast vectorized normalization
        self._mean = np.array(cfg.IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3, 1, 1)
        self._std = np.array(cfg.IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.study_ids)

    def _load_volume(self, study_id: str, base_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Load `(6, K, H, W)` uint8 volume and `(6,)` slot_mask from `.npy` mmap or `.npz`."""
        vdir = base_dir or self.volumes_dir
        npy_vol = vdir / f"{study_id}_vol.npy"
        if npy_vol.exists():
            vol = np.load(npy_vol, mmap_mode="r")
            mask = np.load(vdir / f"{study_id}_mask.npy")
            return np.array(vol, dtype=np.uint8), mask.astype(np.float32)

        npz_path = vdir / f"{study_id}.npz"
        with np.load(npz_path) as data:
            vol = data["volume"]
            mask = data["slot_mask"].astype(np.float32)
        return vol, mask

    def __getitem__(self, idx: int) -> dict[str, Any]:
        study_id = self.study_ids[idx]
        vol_u8, slot_mask = self._load_volume(study_id, self.volumes_dir)
        vol_u8 = _subsample_slices(vol_u8, self.cfg.K_SLICES)
        vol_f32 = vol_u8.astype(np.float32) * (1.0 / 255.0)

        channel_mode = getattr(self.cfg, "INPUT_CHANNEL_MODE", "gray3")

        if self.use_dual_scale and self.roi110_volumes_dir is not None:
            roi_u8, roi_mask = self._load_volume(study_id, self.roi110_volumes_dir)
            roi_u8 = _subsample_slices(roi_u8, self.cfg.K_SLICES)
            roi_f32 = roi_u8.astype(np.float32) * (1.0 / 255.0)

            if self.is_train:
                vol_f32, roi_f32 = _apply_study_augmentations(
                    vol_f32, slot_mask, self.cfg, extra_volume_f32=roi_f32, extra_slot_mask=roi_mask
                )
            imgs_global = _assemble_slice_channels(vol_f32, slot_mask, self._mean, self._std, channel_mode)
            imgs_roi = _assemble_slice_channels(roi_f32, roi_mask, self._mean, self._std, channel_mode)
            # Concatenate along slot axis -> (12, K, 3, H, W) and (12,)
            images = np.concatenate([imgs_global, imgs_roi], axis=0)
            slot_mask = np.concatenate([slot_mask, roi_mask], axis=0)
        else:
            if self.is_train:
                vol_f32, _ = _apply_study_augmentations(vol_f32, slot_mask, self.cfg)
            images = _assemble_slice_channels(vol_f32, slot_mask, self._mean, self._std, channel_mode)

        item: dict[str, Any] = {
            "study_id": study_id,
            "images": torch.from_numpy(images),               # (6, K, 3, H, W)
            "slot_mask": torch.from_numpy(slot_mask),         # (6,)
            "targets": torch.from_numpy(self.targets[idx]),   # (12,)
            "label_mask": torch.from_numpy(self.masks[idx]),  # (12,)
            "label_weight": torch.from_numpy(self.weights[idx]),  # (12,)
            "is_gold": torch.tensor(self.is_gold[idx], dtype=torch.bool),
        }

        # Optional contrastive report embedding (only populated when CFG.USE_CONTRASTIVE=True)
        if self.cfg.USE_CONTRASTIVE and self.text_embeddings is not None:
            t_emb = self.text_embeddings.get(study_id)
            if t_emb is None:
                item["text_embed"] = torch.zeros(self.cfg.TEXT_EMBED_DIM, dtype=torch.float32)
                item["has_text"] = torch.tensor(False, dtype=torch.bool)
            else:
                item["text_embed"] = t_emb.float()
                item["has_text"] = torch.tensor(bool(t_emb.norm() > 1e-6), dtype=torch.bool)

        return item


def build_dataloaders(
    train_ids: list[str],
    gold_val_ids: list[str],
    weak_val_ids: list[str],
    unified_labels_df: pd.DataFrame,
    volumes_dir: Path,
    cfg: CFG,
    text_embeddings: dict[str, torch.Tensor] | None = None,
    roi110_volumes_dir: Path | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build prefetched, pin-memory DataLoaders for train, gold_val, and weak_val."""
    train_ds = CachedKneeMRIDataset(
        train_ids, unified_labels_df, volumes_dir, cfg, mode="train",
        text_embeddings=text_embeddings, roi110_volumes_dir=roi110_volumes_dir,
    )
    gold_val_ds = CachedKneeMRIDataset(
        gold_val_ids, unified_labels_df, volumes_dir, cfg, mode="val",
        roi110_volumes_dir=roi110_volumes_dir,
    )
    weak_val_ds = CachedKneeMRIDataset(
        weak_val_ids, unified_labels_df, volumes_dir, cfg, mode="val",
        roi110_volumes_dir=roi110_volumes_dir,
    )

    nw = cfg.NUM_WORKERS
    common_kwargs: dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": cfg.PIN_MEMORY,
    }
    if nw > 0:
        common_kwargs["prefetch_factor"] = cfg.PREFETCH_FACTOR
        common_kwargs["persistent_workers"] = cfg.PERSISTENT_WORKERS

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        **common_kwargs,
    )
    gold_val_loader = DataLoader(
        gold_val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        **common_kwargs,
    )
    weak_val_loader = DataLoader(
        weak_val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        **common_kwargs,
    )
    return train_loader, gold_val_loader, weak_val_loader
