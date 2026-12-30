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


def _select_slice_indices(
    k_cache: int,
    target_k: int,
    stratified: bool = False,
    z_pass: str | None = None,
) -> list[int]:
    """Select `target_k` slice indices from `k_cache` slices.

    Modes:
      - `target_k >= k_cache`: returns all `[0, ..., k_cache - 1]`.
      - `z_pass == "even"`: first slice of each bin (e.g. `[0, 2, 4, 6, 8, 10]` for 12 -> 6).
      - `z_pass == "odd"`:  last slice of each bin (e.g. `[1, 3, 5, 7, 9, 11]` for 12 -> 6).
      - `stratified=True`:  1 random slice per equal bin (TSN-style training jitter, unlocks 100% of cached slices).
      - default:            deterministic evenly spaced `linspace` indices.
    """
    if target_k >= k_cache:
        return list(range(k_cache))

    if z_pass in ("even", "odd") or stratified:
        edges = np.linspace(0, k_cache, target_k + 1)
        idxs: list[int] = []
        for b in range(target_k):
            lo = int(edges[b])
            hi = max(lo + 1, int(edges[b + 1]))
            if z_pass == "even":
                idxs.append(lo)
            elif z_pass == "odd":
                idxs.append(min(k_cache - 1, hi - 1))
            else:
                idxs.append(random.randint(lo, min(k_cache - 1, hi - 1)))
        return idxs

    return [int(round(i)) for i in np.linspace(0, k_cache - 1, target_k)]


def _subsample_slices(volume: np.ndarray, target_k: int) -> np.ndarray:
    """Evenly subsample `(S, K_cache, H, W)` -> `(S, target_k, H, W)` if `target_k < K_cache`."""
    k_cache = volume.shape[1]
    if target_k >= k_cache:
        return volume
    idxs = _select_slice_indices(k_cache, target_k, stratified=False)
    return volume[:, idxs]


def _warp_slot_hwk(slot_u8: np.ndarray, mat: np.ndarray, w: int, h: int) -> np.ndarray:
    """Warp all `K` slices of a slot `(K, H, W)` or `(K, C, H, W)` in one multi-channel `cv2.warpAffine` call."""
    if slot_u8.ndim == 4:
        K, C, H, W = slot_u8.shape
        flat = slot_u8.reshape(K * C, H, W)
        hwk = np.ascontiguousarray(flat.transpose(1, 2, 0))  # (H, W, K*C)
        warped = cv2.warpAffine(
            hwk,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if warped.ndim == 2:
            warped = warped[:, :, None]
        return warped.transpose(2, 0, 1).reshape(K, C, h, w)

    hwk = np.ascontiguousarray(slot_u8.transpose(1, 2, 0))  # (H, W, K)
    warped = cv2.warpAffine(
        hwk,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if warped.ndim == 2:
        warped = warped[:, :, None]
    return warped.transpose(2, 0, 1)


def _apply_study_augmentations(
    volume_u8: np.ndarray,
    slot_mask: np.ndarray,
    cfg: CFG,
    extra_volume_u8: np.ndarray | None = None,
    extra_slot_mask: np.ndarray | None = None,
    slice_pos: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Apply study-consistent spatial & intensity augmentations directly on `uint8`.

    Supports both 4D `(S, K, H, W)` (v2) and 5D `(S, K, 3, H, W)` (v3 physical adjacent 2.5D).
    On Sagittal 3D mirror, reverses `K` (and reverses `[prev, center, next]` channel order for 5D).
    """
    S = volume_u8.shape[0]
    H, W = volume_u8.shape[-2], volume_u8.shape[-1]
    is_5d = volume_u8.ndim == 5
    sag_idxs = [i for i, (plane, _) in enumerate(cfg.CANONICAL_SLOTS) if plane == "Sagittal"]
    other_idxs = [i for i, (plane, _) in enumerate(cfg.CANONICAL_SLOTS) if plane != "Sagittal"]

    vol = volume_u8.copy()
    extra = extra_volume_u8.copy() if extra_volume_u8 is not None else None
    pos_out = slice_pos.copy() if slice_pos is not None else None

    # 1. 3D-accurate Left <-> Right knee mirror
    if random.random() < cfg.AUG_HFLIP_P:
        if sag_idxs:
            if is_5d:
                vol[sag_idxs] = vol[sag_idxs, ::-1, ::-1, :, :]
            else:
                vol[sag_idxs] = vol[sag_idxs, ::-1, :, :]
            if pos_out is not None:
                pos_out[sag_idxs] = 1.0 - pos_out[sag_idxs, ::-1]
        if other_idxs:
            vol[other_idxs] = vol[other_idxs, ..., ::-1]
        if extra is not None:
            if sag_idxs:
                if extra.ndim == 5:
                    extra[sag_idxs] = extra[sag_idxs, ::-1, ::-1, :, :]
                else:
                    extra[sag_idxs] = extra[sag_idxs, ::-1, :, :]
            if other_idxs:
                extra[other_idxs] = extra[other_idxs, ..., ::-1]

    # 2. Study-consistent mild affine (1 multi-channel cv2.warpAffine call per present slot)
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
                vol[s] = _warp_slot_hwk(vol[s], mat, W, H)
            if extra is not None and extra_slot_mask is not None and extra_slot_mask[s] != 0:
                extra[s] = _warp_slot_hwk(extra[s], mat, W, H)

    # 3. Mild study-consistent brightness/contrast jitter via 256-entry uint8 LUT
    if random.random() < cfg.AUG_JITTER_P:
        alpha = 1.0 + random.uniform(-cfg.AUG_BRIGHTNESS_CONTRAST, cfg.AUG_BRIGHTNESS_CONTRAST)
        beta = random.uniform(-cfg.AUG_BRIGHTNESS_CONTRAST, cfg.AUG_BRIGHTNESS_CONTRAST) * 255.0
        lut = np.clip(np.arange(256, dtype=np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
        for s in range(S):
            if slot_mask[s] != 0:
                vol[s] = lut[vol[s]]
            if extra is not None and extra_slot_mask is not None and extra_slot_mask[s] != 0:
                extra[s] = lut[extra[s]]

    return vol, extra, pos_out


def prepare_images_on_device(
    images: torch.Tensor,
    slot_mask: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    channel_mode: str = "gray3",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Convert 5D `(B, S, K, H, W)` uint8 OR 6D `(B, S, K, 3, H, W)` uint8 -> ImageNet-normalized 6D on GPU.

    If `images` is already 6D floating-point (legacy float32 loader or already prepared), returns as-is.
    Missing slots (`slot_mask <= 0.5`) are strictly zeroed.
    """
    if images.ndim == 6 and images.dtype != torch.uint8:
        return images.to(dtype=dtype) if dtype is not None else images

    target_dtype = dtype or (torch.float16 if images.is_cuda else torch.float32)
    x = images.to(dtype=target_dtype)
    if images.dtype == torch.uint8:
        x = x * (1.0 / 255.0)

    if images.ndim == 6:
        # v3 physical adjacent 2.5D `(B, S, K, 3, H, W)` uint8 already has its 3 channels!
        x3 = x
    elif channel_mode == "triplet":
        K = x.shape[2]
        prev_idx = torch.arange(K, device=x.device).sub(1).clamp(0, K - 1)
        next_idx = torch.arange(K, device=x.device).add(1).clamp(0, K - 1)
        x3 = torch.stack([x.index_select(2, prev_idx), x, x.index_select(2, next_idx)], dim=3)
    else:
        x3 = x.unsqueeze(3)  # broadcasts cleanly to 3 channels against mean/std (1, 1, 1, 3, 1, 1)

    m = mean.to(device=x.device, dtype=target_dtype).view(1, 1, 1, 3, 1, 1)
    s = std.to(device=x.device, dtype=target_dtype).view(1, 1, 1, 3, 1, 1)
    out = (x3 - m) / s

    valid_mask = (
        (slot_mask > 0.5)
        .to(dtype=target_dtype)
        .view(slot_mask.shape[0], slot_mask.shape[1], 1, 1, 1, 1)
    )
    return out * valid_mask


def _worker_init_fn(worker_id: int) -> None:
    """Disable OpenCV internal thread pools inside DataLoader workers and seed RNGs cleanly."""
    cv2.setNumThreads(0)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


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
        self.roi110_volumes_dir = (
            Path(roi110_volumes_dir) if roi110_volumes_dir is not None else None
        )
        self.use_dual_scale = bool(
            getattr(cfg, "USE_DUAL_SCALE", False) and self.roi110_volumes_dir is not None
        )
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
        self.is_distilled = (
            label_df["is_distilled"].values.astype(bool)
            if "is_distilled" in label_df.columns
            else np.zeros(n, dtype=bool)
        )
        self.targets = np.zeros((n, n_labels), dtype=np.float32)
        self.masks = np.zeros((n, n_labels), dtype=np.float32)
        self.weights = np.zeros((n, n_labels), dtype=np.float32)

        for j, lbl in enumerate(cfg.LABEL_COLS):
            t = label_df[f"{lbl}__target"].values.astype(np.float32)
            # Asymmetric weak-label smoothing for raw Qwen3 weak rows ONLY
            # (gold rows stay crisp 0/1; Round-2 distilled soft targets are preserved verbatim!)
            if self.is_train:
                raw_weak_rows = (~self.is_gold) & (~self.is_distilled)
                t_smooth = np.where(t >= 0.5, cfg.WEAK_POS_SMOOTH, cfg.WEAK_NEG_SMOOTH).astype(
                    np.float32
                )
                t = np.where(raw_weak_rows, t_smooth, t)
            self.targets[:, j] = t
            self.masks[:, j] = label_df[f"{lbl}__mask"].values.astype(np.float32)
            self.weights[:, j] = label_df[f"{lbl}__weight"].values.astype(np.float32)

        # Pre-broadcast ImageNet mean/std for fast vectorized normalization
        self._mean = np.array(cfg.IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3, 1, 1)
        self._std = np.array(cfg.IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.study_ids)

    def _load_volume(
        self, study_id: str, base_dir: Path | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load `(6, K, [3], H, W)` uint8 volume and `(6,)` slot_mask from `.npy` mmap or `.npz`."""
        vdir = base_dir or self.volumes_dir
        npy_vol = vdir / f"{study_id}_vol.npy"
        if npy_vol.exists():
            vol = np.load(npy_vol, mmap_mode="r")
            mask = np.load(vdir / f"{study_id}_mask.npy")
            return np.array(vol, dtype=np.uint8), mask.astype(np.float32)

        npz_path = vdir / f"{study_id}.npz"
        with np.load(npz_path) as data:
            vol = data["volume_180"] if "volume_180" in data.files else data["volume"]
            mask = data["slot_mask"].astype(np.float32)
        return vol, mask

    def _load_dual_volumes(
        self, study_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load `(180mm, 110mm)` pair — uses 1 file open for unified v3 `.npz` or 2 opens for legacy v2."""
        npz_path = self.volumes_dir / f"{study_id}.npz"
        if npz_path.exists():
            with np.load(npz_path) as data:
                if "volume_180" in data.files and "volume_110" in data.files:
                    mask = data["slot_mask"].astype(np.float32)
                    return data["volume_180"], mask, data["volume_110"], mask.copy()
                vol_180 = data["volume"]
                mask_180 = data["slot_mask"].astype(np.float32)
            roi_110, mask_110 = self._load_volume(study_id, self.roi110_volumes_dir)
            return vol_180, mask_180, roi_110, mask_110

        vol_180, mask_180 = self._load_volume(study_id, self.volumes_dir)
        roi_110, mask_110 = self._load_volume(study_id, self.roi110_volumes_dir)
        return vol_180, mask_180, roi_110, mask_110

    def __getitem__(self, idx: int) -> dict[str, Any]:
        study_id = self.study_ids[idx]
        use_dual = bool(getattr(self.cfg, "USE_DUAL_SCALE", False))
        has_unified_or_roi = use_dual and (
            self.roi110_volumes_dir is not None or (self.volumes_dir / f"{study_id}.npz").exists()
        )
        if has_unified_or_roi and (
            self.roi110_volumes_dir is not None
            or getattr(self.cfg, "PREPROC_25D_MODE", "single") == "adjacent"
        ):
            vol_u8, slot_mask, roi_u8, roi_mask = self._load_dual_volumes(study_id)
        else:
            vol_u8, slot_mask = self._load_volume(study_id, self.volumes_dir)
            roi_u8, roi_mask = None, None

        k_cache = vol_u8.shape[1]
        use_stratified = self.is_train and bool(
            getattr(self.cfg, "USE_STRATIFIED_SLICE_SAMPLING", True)
        )
        idxs = _select_slice_indices(k_cache, self.cfg.K_SLICES, stratified=use_stratified)
        vol_u8 = vol_u8[:, idxs]
        base_pos = np.array(idxs, dtype=np.float32) / float(max(1, k_cache - 1))
        slice_pos = np.broadcast_to(base_pos[None, :], (vol_u8.shape[0], len(idxs))).copy()

        channel_mode = getattr(self.cfg, "INPUT_CHANNEL_MODE", "gray3")
        return_u8 = bool(getattr(self.cfg, "RETURN_UINT8_IMAGES", True)) or (vol_u8.ndim == 5)

        if roi_u8 is not None and roi_mask is not None:
            k_roi = roi_u8.shape[1]
            if k_roi == k_cache:
                roi_idxs = idxs
            else:
                # Align physical depth z in [0, 1] when 180mm & 110mm caches have different K_CACHE (e.g. 8 vs 6)
                roi_idxs = [int(round(i * (k_roi - 1) / max(1, k_cache - 1))) for i in idxs]
            roi_u8 = roi_u8[:, roi_idxs]
            if self.is_train:
                vol_u8, roi_u8, slice_pos = _apply_study_augmentations(
                    vol_u8,
                    slot_mask,
                    self.cfg,
                    extra_volume_u8=roi_u8,
                    extra_slot_mask=roi_mask,
                    slice_pos=slice_pos,
                )

            slot_mask = np.concatenate([slot_mask, roi_mask], axis=0)
            slice_pos = np.concatenate([slice_pos, slice_pos], axis=0)  # (12, K)
            if return_u8:
                images = np.concatenate([vol_u8, roi_u8], axis=0)  # (12, K, [3], H, W) uint8
                missing = slot_mask == 0
                if np.any(missing):
                    images[missing] = 0
            else:
                vol_f32 = vol_u8.astype(np.float32) * (1.0 / 255.0)
                roi_f32 = roi_u8.astype(np.float32) * (1.0 / 255.0)
                imgs_global = _assemble_slice_channels(
                    vol_f32, slot_mask[:6], self._mean, self._std, channel_mode
                )
                imgs_roi = _assemble_slice_channels(
                    roi_f32, roi_mask, self._mean, self._std, channel_mode
                )
                images = np.concatenate([imgs_global, imgs_roi], axis=0)
        else:
            if self.is_train:
                vol_u8, _, slice_pos = _apply_study_augmentations(
                    vol_u8,
                    slot_mask,
                    self.cfg,
                    slice_pos=slice_pos,
                )
            if return_u8:
                images = vol_u8  # (6, K, [3], H, W) uint8
                missing = slot_mask == 0
                if np.any(missing):
                    images = images.copy()
                    images[missing] = 0
            else:
                vol_f32 = vol_u8.astype(np.float32) * (1.0 / 255.0)
                images = _assemble_slice_channels(
                    vol_f32, slot_mask, self._mean, self._std, channel_mode
                )

        item: dict[str, Any] = {
            "study_id": study_id,
            "images": torch.from_numpy(images),  # (S, K, H, W) uint8 or (S, K, 3, H, W) f32
            "slot_mask": torch.from_numpy(slot_mask),  # (S,)
            "slice_pos": torch.from_numpy(slice_pos),  # (S, K) normalized depth in [0, 1]
            "targets": torch.from_numpy(self.targets[idx]),  # (12,)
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
    """Build prefetched, pin-memory DataLoaders with gold oversampling and smart worker allocation."""
    gold_factor = int(getattr(cfg, "GOLD_OVERSAMPLE_FACTOR", 1))
    if gold_factor > 1:
        gold_lookup = unified_labels_df.set_index("StudyInstanceUID")["is_gold"].to_dict()
        eff_train_ids: list[str] = []
        n_gold = 0
        for sid in train_ids:
            if bool(gold_lookup.get(sid, False)):
                eff_train_ids.extend([sid] * gold_factor)
                n_gold += 1
            else:
                eff_train_ids.append(sid)
        print(
            f"[build_dataloaders] Gold-anchor oversampling {gold_factor}x: "
            f"{n_gold} gold -> {n_gold * gold_factor} rows | total train rows={len(eff_train_ids)}"
        )
    else:
        eff_train_ids = list(train_ids)

    train_ds = CachedKneeMRIDataset(
        eff_train_ids,
        unified_labels_df,
        volumes_dir,
        cfg,
        mode="train",
        text_embeddings=text_embeddings,
        roi110_volumes_dir=roi110_volumes_dir,
    )
    gold_val_ds = CachedKneeMRIDataset(
        gold_val_ids,
        unified_labels_df,
        volumes_dir,
        cfg,
        mode="val",
        roi110_volumes_dir=roi110_volumes_dir,
    )
    weak_val_ds = CachedKneeMRIDataset(
        weak_val_ids,
        unified_labels_df,
        volumes_dir,
        cfg,
        mode="val",
        roi110_volumes_dir=roi110_volumes_dir,
    )

    train_nw = int(cfg.NUM_WORKERS)
    train_kwargs: dict[str, Any] = {
        "num_workers": train_nw,
        "pin_memory": cfg.PIN_MEMORY,
    }
    if train_nw > 0:
        train_kwargs["prefetch_factor"] = cfg.PREFETCH_FACTOR
        train_kwargs["persistent_workers"] = cfg.PERSISTENT_WORKERS
        train_kwargs["worker_init_fn"] = _worker_init_fn

    val_nw = min(int(getattr(cfg, "VAL_NUM_WORKERS", 2)), train_nw)
    weak_val_kwargs: dict[str, Any] = {
        "num_workers": val_nw,
        "pin_memory": cfg.PIN_MEMORY,
    }
    if val_nw > 0:
        weak_val_kwargs["prefetch_factor"] = cfg.PREFETCH_FACTOR
        weak_val_kwargs["persistent_workers"] = (
            False  # exit after val pass so train_loader keeps all CPU cores
        )
        weak_val_kwargs["worker_init_fn"] = _worker_init_fn

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        **train_kwargs,
    )
    # gold_val has only 11-12 studies: 0 workers avoids spawning idle processes
    gold_val_loader = DataLoader(
        gold_val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=cfg.PIN_MEMORY,
    )
    weak_val_loader = DataLoader(
        weak_val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        **weak_val_kwargs,
    )
    return train_loader, gold_val_loader, weak_val_loader
