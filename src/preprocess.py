"""Anatomical DICOM preprocessing, series routing, and uint8 volume caching.

Key v2 fixes over the v1 notebook:
1. Geometric slice sorting: slices are ordered along the physical slice normal
   (`ImagePositionPatient` projected onto `cross(row_cos, col_cos)`), falling
   back to `InstanceNumber` and finally filename. This guarantees that sampled
   slices and 2.5D neighbors `[prev, center, next]` are truly adjacent in 3D.
2. Edge trimming + higher slice budget: drops outer `TRIM_FRAC` (10%) empty
   edge slices and samples `K=12` interior slices per canonical slot.
3. Offline uint8 caching: pre-extracts normalized, physical-FOV-resized slices
   as compressed per-study `.npz` files (`(6, K, 224, 224)` uint8 + `slot_mask`),
   eliminating the 37 min/epoch raw-DICOM I/O bottleneck.
4. Train/test parity: `extract_study_volume()` is shared by both the Stage 1
   cacher and Stage 3 offline inference so train and test preprocessing match.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pydicom
from tqdm.auto import tqdm

from src.config import CFG

# ---------------------------------------------------------------------------
# 1. Geometric DICOM Slice Sorting
# ---------------------------------------------------------------------------


def _slice_sort_key(dcm_path: Path) -> tuple[int, float, str]:
    """Read minimal DICOM headers to compute a deterministic anatomical sort key.

    Priority:
      0 -> Physical position along the slice normal (ImagePositionPatient · normal)
      1 -> DICOM InstanceNumber
      2 -> Filename fallback (only if both geometric tags and InstanceNumber fail)
    """
    try:
        ds = pydicom.dcmread(
            dcm_path,
            stop_before_pixels=True,
            specific_tags=[
                "ImagePositionPatient",
                "ImageOrientationPatient",
                "InstanceNumber",
            ],
        )
        ipp = ds.get("ImagePositionPatient", None)
        iop = ds.get("ImageOrientationPatient", None)
        if ipp is not None and iop is not None and len(ipp) == 3 and len(iop) == 6:
            row_cos = np.array([float(x) for x in iop[0:3]], dtype=np.float64)
            col_cos = np.array([float(x) for x in iop[3:6]], dtype=np.float64)
            normal = np.cross(row_cos, col_cos)
            proj = float(np.dot(np.array([float(x) for x in ipp], dtype=np.float64), normal))
            return (0, proj, dcm_path.name)

        inst = ds.get("InstanceNumber", None)
        if inst is not None:
            return (1, float(inst), dcm_path.name)
    except Exception:
        pass
    return (2, 0.0, dcm_path.name)


def sort_dicom_files(series_dir: Path) -> list[Path]:
    """Return all `.dcm` files in `series_dir` sorted in anatomical slice order."""
    dcm_files = list(series_dir.glob("*.dcm"))
    if len(dcm_files) <= 1:
        return dcm_files
    return sorted(dcm_files, key=_slice_sort_key)


# ---------------------------------------------------------------------------
# 2. Series Routing Table (Anatomical Plane x Fluid_Sensitive -> 6 Slots)
# ---------------------------------------------------------------------------


def _route_one_series(args: tuple[str, str, str, int, str]) -> dict[str, Any] | None:
    """Worker helper to inspect and anatomically sort a single DICOM series."""
    study_id, series_id, plane, fluid_sensitive, series_dir_str = args
    sp = Path(series_dir_str) / study_id / series_id
    if not sp.exists():
        return None

    sorted_files = sort_dicom_files(sp)
    if not sorted_files:
        return None

    # Read PixelSpacing from the middle slice (more reliable than edge slices)
    mid_fp = sorted_files[len(sorted_files) // 2]
    spacing = None
    try:
        ds = pydicom.dcmread(mid_fp, stop_before_pixels=True, specific_tags=["PixelSpacing"])
        if "PixelSpacing" in ds and len(ds.PixelSpacing) == 2:
            spacing = [float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])]
    except Exception:
        spacing = None

    return {
        "StudyInstanceUID": study_id,
        "SeriesInstanceUID": series_id,
        "Anatomical_Plane": plane,
        "Fluid_Sensitive": int(fluid_sensitive),
        "n_slices": len(sorted_files),
        "pixel_spacing_row": spacing[0] if spacing else np.nan,
        "pixel_spacing_col": spacing[1] if spacing else np.nan,
        # Store only basenames (small, portable across mount paths)
        "sorted_files_json": json.dumps([p.name for p in sorted_files]),
    }


def build_series_routing_table(
    series_df: pd.DataFrame,
    series_dir: Path,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Build (or load) the anatomically sorted series routing table.

    Parameters
    ----------
    series_df : pd.DataFrame
        `train_series.csv` or `test_series.csv`.
    series_dir : Path
        Root directory containing `<StudyInstanceUID>/<SeriesInstanceUID>/*.dcm`.
    cache_path : Path | None
        Optional parquet path to save/load the routing table.
    force_rebuild : bool
        If True, recompute even if `cache_path` already exists.
    max_workers : int | None
        Number of worker processes for parallel DICOM header reading.
    """
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        return pd.read_parquet(cache_path)

    tasks = [
        (
            row.StudyInstanceUID,
            row.SeriesInstanceUID,
            row.Anatomical_Plane,
            int(row.Fluid_Sensitive),
            str(series_dir),
        )
        for row in series_df.itertuples(index=False)
    ]

    # Network-mounted GCS FUSE header reads are I/O-bound -> 16 threads is ~3-4x faster than 4 processes
    workers = max_workers or min(16, max(4, (os.cpu_count() or 2) * 4))
    records: list[dict[str, Any]] = []

    if workers > 1 and len(tasks) > 16:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_route_one_series, t) for t in tasks]
            for fut in tqdm(
                as_completed(futures), total=len(futures), desc="Routing & sorting series"
            ):
                res = fut.result()
                if res is not None:
                    records.append(res)
    else:
        for t in tqdm(tasks, desc="Routing & sorting series"):
            res = _route_one_series(t)
            if res is not None:
                records.append(res)

    df = pd.DataFrame(records)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Slice-Level Normalization, Physical-FOV Resize, and Trimmed Sampling
# ---------------------------------------------------------------------------


def center_crop_or_pad(
    arr: np.ndarray, target_h: int, target_w: int, pad_value: float = 0.0
) -> np.ndarray:
    """Center-pad or center-crop a 2D image to `(target_h, target_w)`."""
    h, w = arr.shape
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    if pad_h or pad_w:
        arr = np.pad(
            arr,
            ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
            mode="constant",
            constant_values=pad_value,
        )
        h, w = arr.shape
    sh = (h - target_h) // 2
    sw = (w - target_w) // 2
    return arr[sh : sh + target_h, sw : sw + target_w]


def physical_aware_resize(
    arr: np.ndarray,
    pixel_spacing: tuple[float, float] | None,
    target_fov_mm: float = 180.0,
    target_px: int = 224,
) -> np.ndarray:
    """Resize slice so physical anatomy occupies a consistent FOV (mm/px), then center-crop/pad."""
    if pixel_spacing is None or np.isnan(pixel_spacing[0]) or np.isnan(pixel_spacing[1]):
        return cv2.resize(arr, (target_px, target_px), interpolation=cv2.INTER_LINEAR)

    row_sp, col_sp = float(pixel_spacing[0]), float(pixel_spacing[1])
    if row_sp <= 0 or col_sp <= 0:
        return cv2.resize(arr, (target_px, target_px), interpolation=cv2.INTER_LINEAR)

    target_spacing = target_fov_mm / target_px
    new_h = max(1, int(round(arr.shape[0] * row_sp / target_spacing)))
    new_w = max(1, int(round(arr.shape[1] * col_sp / target_spacing)))
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return center_crop_or_pad(resized, target_px, target_px)


def load_slice_uint8(
    dcm_path: Path,
    pixel_spacing: tuple[float, float] | None,
    target_fov_mm: float = 180.0,
    target_px: int = 224,
) -> np.ndarray:
    """Decode one DICOM slice -> rescale -> 1st-99th pct clip -> physical resize -> uint8."""
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        # Rare multi-channel / multi-frame edge case: take first frame/channel
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    resized = physical_aware_resize(
        arr, pixel_spacing, target_fov_mm=target_fov_mm, target_px=target_px
    )
    return np.clip(np.round(resized * 255.0), 0, 255).astype(np.uint8)


def safe_load_slice_uint8(
    dcm_files: list[Path],
    idx: int,
    pixel_spacing: tuple[float, float] | None,
    target_fov_mm: float = 180.0,
    target_px: int = 224,
    max_shift: int = 3,
) -> tuple[np.ndarray, bool]:
    """Load slice `idx` with neighbor fallback (`±max_shift`) if a DICOM is corrupt."""
    offsets = [0]
    for d in range(1, max_shift + 1):
        offsets.extend([d, -d])

    for offset in offsets:
        cand = idx + offset
        if 0 <= cand < len(dcm_files):
            try:
                return load_slice_uint8(
                    dcm_files[cand], pixel_spacing, target_fov_mm=target_fov_mm, target_px=target_px
                ), True
            except Exception:
                continue
    return np.zeros((target_px, target_px), dtype=np.uint8), False


def sample_trimmed_indices(n_slices: int, k: int = 12, trim_frac: float = 0.10) -> list[int]:
    """Sample `k` evenly spaced indices from the central `[trim_frac, 1 - trim_frac]` range.

    Avoids wasting slice budget on empty air/fat edge slices at index 0 and n_slices-1.
    Short series (`n_slices <= k`) are padded cleanly by repeating boundary slices.
    """
    if n_slices <= 0:
        return [0] * k
    if n_slices <= k:
        # Evenly interpolate across available slices when series is shorter than k
        return [int(round(i)) for i in np.linspace(0, n_slices - 1, k)]

    lo = int(round((n_slices - 1) * trim_frac))
    hi = int(round((n_slices - 1) * (1.0 - trim_frac)))
    if hi - lo + 1 < k:
        # Series is just barely longer than k: fall back to full range so we don't duplicate unnecessarily
        lo, hi = 0, n_slices - 1
    return [int(round(i)) for i in np.linspace(lo, hi, k)]


# ---------------------------------------------------------------------------
# 4. Study-Level Volume Extraction (Shared by Stage 1 Cache & Stage 3 Inference)
# ---------------------------------------------------------------------------


def pick_series_for_slot(
    study_routing_df: pd.DataFrame,
    plane: str,
    fluid_sensitive: int,
    select_mode: str = "max_slices",
) -> pd.Series | None:
    """Select the primary series for a canonical `(plane, fluid_sensitive)` slot.

    select_mode:
      - `"max_slices"` (legacy v2): picks acquisition with the most slices.
      - `"diagnostic_2d"` (v3): prefers standard diagnostic 2D TSE slice counts (`16..56` slices)
        and finest in-plane `PixelSpacing` over low-SNR 160-slice 3D isotropic scans.
    """
    match = study_routing_df[
        (study_routing_df["Anatomical_Plane"] == plane)
        & (study_routing_df["Fluid_Sensitive"] == fluid_sensitive)
    ]
    if match.empty:
        return None
    if len(match) == 1 or select_mode != "diagnostic_2d":
        return match.sort_values("n_slices", ascending=False).iloc[0]

    cand = match.copy()
    in_2d_band = (cand["n_slices"] >= 16) & (cand["n_slices"] <= 56)
    cand["_tier"] = np.where(in_2d_band, 0, 1)
    sp_r = cand["pixel_spacing_row"] if "pixel_spacing_row" in cand.columns else np.nan
    sp_c = cand["pixel_spacing_col"] if "pixel_spacing_col" in cand.columns else np.nan
    cand["_spacing"] = (
        pd.to_numeric(sp_r, errors="coerce") + pd.to_numeric(sp_c, errors="coerce")
    ) * 0.5
    cand["_spacing"] = cand["_spacing"].fillna(999.0)
    cand["_dist32"] = (cand["n_slices"] - 32).abs()
    return cand.sort_values(
        ["_tier", "_spacing", "_dist32", "n_slices"], ascending=[True, True, True, False]
    ).iloc[0]


def extract_study_volume(
    study_id: str,
    study_routing_df: pd.DataFrame,
    series_dir: Path,
    cfg: CFG,
    k_slices: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Extract a `(6, K, H, W)` uint8 volume and `(6,)` float32 slot_mask for one study.

    Returns
    -------
    volume : np.ndarray, shape (6, K, INPUT_SIZE, INPUT_SIZE), dtype uint8
    slot_mask : np.ndarray, shape (6,), dtype float32 (1.0 = slot present, 0.0 = missing)
    corrupt_events : list[dict]
        Any slices that failed decoding even after neighbor fallback.
    """
    k = k_slices or cfg.K_CACHE
    volume = np.zeros((len(cfg.CANONICAL_SLOTS), k, cfg.INPUT_SIZE, cfg.INPUT_SIZE), dtype=np.uint8)
    slot_mask = np.zeros(len(cfg.CANONICAL_SLOTS), dtype=np.float32)
    corrupt_events: list[dict[str, Any]] = []

    for slot_i, (plane, fs) in enumerate(cfg.CANONICAL_SLOTS):
        srow = pick_series_for_slot(study_routing_df, plane, fs)
        if srow is None:
            continue

        sp = series_dir / study_id / srow["SeriesInstanceUID"]
        if "sorted_files_json" in srow and pd.notna(srow["sorted_files_json"]):
            dcm_files = [sp / fn for fn in json.loads(srow["sorted_files_json"])]
        else:
            dcm_files = sort_dicom_files(sp)

        if not dcm_files:
            continue

        spacing = None
        if pd.notna(srow.get("pixel_spacing_row", np.nan)) and pd.notna(
            srow.get("pixel_spacing_col", np.nan)
        ):
            spacing = (float(srow["pixel_spacing_row"]), float(srow["pixel_spacing_col"]))

        idxs = sample_trimmed_indices(len(dcm_files), k=k, trim_frac=cfg.TRIM_FRAC)
        for ki, slice_idx in enumerate(idxs):
            img_u8, ok = safe_load_slice_uint8(
                dcm_files,
                slice_idx,
                spacing,
                target_fov_mm=cfg.TARGET_FOV_MM,
                target_px=cfg.INPUT_SIZE,
            )
            volume[slot_i, ki] = img_u8
            if not ok:
                corrupt_events.append(
                    {
                        "study": study_id,
                        "series": srow["SeriesInstanceUID"],
                        "slot": slot_i,
                        "idx": slice_idx,
                    }
                )
        slot_mask[slot_i] = 1.0

    return volume, slot_mask, corrupt_events


# ---------------------------------------------------------------------------
# 5. Parallel, Resumable Per-Study .npz Cache Builder
# ---------------------------------------------------------------------------


def _savez_fast(path: Path, compresslevel: int = 1, **arrays: np.ndarray) -> None:
    """Write a standard `.npz` archive with configurable zlib compression level."""
    with zipfile.ZipFile(
        path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel
    ) as zf:
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zf.writestr(f"{name}.npy", buf.getvalue())


def _cache_one_study(
    args: tuple[str, list[dict[str, Any]], str, str, dict[str, Any]],
) -> tuple[str, int, list[dict[str, Any]]]:
    """Worker process: extract and save `<study_id>.npz` (fast level-1 compressed uint8 + slot_mask)."""
    study_id, study_rows, series_dir_str, out_dir_str, cfg_kwargs = args
    out_path = Path(out_dir_str) / f"{study_id}.npz"
    if out_path.exists():
        return study_id, 0, []

    cfg = CFG(**cfg_kwargs)
    study_routing_df = pd.DataFrame(study_rows)
    volume, slot_mask, corrupt = extract_study_volume(
        study_id=study_id,
        study_routing_df=study_routing_df,
        series_dir=Path(series_dir_str),
        cfg=cfg,
        k_slices=cfg.K_CACHE,
    )
    # Atomic write: write to .tmp then rename so interrupted runs never leave partial .npz files
    tmp_path = out_path.with_suffix(".tmp.npz")
    _savez_fast(tmp_path, volume=volume, slot_mask=slot_mask)
    tmp_path.replace(out_path)
    return study_id, int(out_path.stat().st_size), corrupt


def build_volume_cache(
    study_ids: list[str],
    routing_df: pd.DataFrame,
    series_dir: Path,
    out_dir: Path,
    cfg: CFG,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Pre-extract compressed uint8 `.npz` volumes for all `study_ids` (resumable).

    Each file `<out_dir>/<StudyInstanceUID>.npz` contains:
      - `volume`:    uint8  (6, K_CACHE, INPUT_SIZE, INPUT_SIZE)
      - `slot_mask`: float32 (6,)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    already_done = {p.stem for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")}
    remaining = [sid for sid in study_ids if sid not in already_done]
    print(
        f"Volume cache: {len(already_done)} already cached, {len(remaining)} remaining -> {out_dir}"
    )

    if not remaining:
        total_mb = sum(p.stat().st_size for p in out_dir.glob("*.npz")) / 1e6
        return {
            "cached_now": 0,
            "total_files": len(already_done),
            "total_size_mb": round(total_mb, 1),
            "corrupt": [],
        }

    # Group routing rows by study once (fast O(N) instead of O(N^2) filtering)
    grouped = {
        sid: grp.to_dict(orient="records")
        for sid, grp in routing_df[routing_df["StudyInstanceUID"].isin(remaining)].groupby(
            "StudyInstanceUID"
        )
    }
    cfg_kwargs = {
        "K_CACHE": cfg.K_CACHE,
        "K_SLICES": cfg.K_SLICES,
        "TRIM_FRAC": cfg.TRIM_FRAC,
        "INPUT_SIZE": cfg.INPUT_SIZE,
        "TARGET_FOV_MM": cfg.TARGET_FOV_MM,
    }
    tasks = [
        (sid, grouped.get(sid, []), str(series_dir), str(out_dir), cfg_kwargs) for sid in remaining
    ]

    workers = max_workers or min(4, max(1, (os.cpu_count() or 2)))
    corrupt_all: list[dict[str, Any]] = []
    written = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_cache_one_study, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Caching uint8 volumes"):
            _, nbytes, corrupt = fut.result()
            if nbytes > 0:
                written += 1
            corrupt_all.extend(corrupt)

    if corrupt_all:
        corrupt_log = out_dir / "corrupt_dicom_log.jsonl"
        with open(corrupt_log, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(ev) + "\n" for ev in corrupt_all)

    total_files = len(list(out_dir.glob("*.npz")))
    total_mb = sum(p.stat().st_size for p in out_dir.glob("*.npz")) / 1e6
    print(
        f"Done. Cached {written} new studies | Total: {total_files} files ({total_mb:.1f} MB) | Corrupt slices: {len(corrupt_all)}"
    )
    return {
        "cached_now": written,
        "total_files": total_files,
        "total_size_mb": round(total_mb, 1),
        "corrupt": corrupt_all,
    }


# ---------------------------------------------------------------------------
# 6. v3 Physics-Clean Volume Extraction & Unified Dual-Scale Cache Builder
#    (3D Series-Level [p1, p99] + True Physical Adjacent +-1 2.5D Triplets)
# ---------------------------------------------------------------------------


def _read_raw_slice_f32(dcm_path: Path) -> np.ndarray:
    """Decode one DICOM slice into rescaled `float32` without per-slice percentile clipping."""
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    return arr * slope + intercept


def _safe_read_raw_slice_f32(
    dcm_files: list[Path],
    idx: int,
    max_shift: int = 3,
) -> tuple[np.ndarray | None, bool]:
    """Read raw float32 slice `idx` with neighbor fallback (`+-max_shift`)."""
    offsets = [0]
    for d in range(1, max_shift + 1):
        offsets.extend([d, -d])
    for offset in offsets:
        cand = idx + offset
        if 0 <= cand < len(dcm_files):
            try:
                return _read_raw_slice_f32(dcm_files[cand]), True
            except Exception:
                continue
    return None, False


def extract_study_volume_v3(
    study_id: str,
    study_routing_df: pd.DataFrame,
    series_dir: Path,
    cfg: CFG,
    k_slices: int | None = None,
    fovs: tuple[float, ...] = (180.0, 110.0),
) -> tuple[dict[float, np.ndarray], np.ndarray, list[dict[str, Any]]]:
    """Extract physics-clean multi-FOV volumes in a SINGLE DICOM pass per study.

    Upgrades over v2 `extract_study_volume`:
      1. `SERIES_SELECT_MODE="diagnostic_2d"`: prefers high-SNR 2D TSE (16..56 slices) over 160-slice 3D scans.
      2. `NORM_MODE="series"`: computes a single 3D `[p1, p99]` window across the series so relative
         cross-slice MRI brightness is preserved (dark normal `_fs` slices stay dark!).
      3. `PREPROC_25D_MODE="adjacent"`: packs true physical `[raw_idx - 1, raw_idx, raw_idx + 1]`
         adjacent raw DICOM slices (~3 mm apart) into `(6, K, 3, H, W)` uint8.
      4. Extracts all requested `fovs` (e.g. 180mm & 110mm) from the exact same decoded slices.
    """
    k = k_slices or cfg.K_CACHE
    n_slots = len(cfg.CANONICAL_SLOTS)
    adjacent = getattr(cfg, "PREPROC_25D_MODE", "adjacent") == "adjacent"
    norm_mode = getattr(cfg, "NORM_MODE", "series")
    select_mode = getattr(cfg, "SERIES_SELECT_MODE", "diagnostic_2d")

    shape = (
        (n_slots, k, 3, cfg.INPUT_SIZE, cfg.INPUT_SIZE)
        if adjacent
        else (n_slots, k, cfg.INPUT_SIZE, cfg.INPUT_SIZE)
    )
    volumes: dict[float, np.ndarray] = {float(fov): np.zeros(shape, dtype=np.uint8) for fov in fovs}
    slot_mask = np.zeros(n_slots, dtype=np.float32)
    corrupt_events: list[dict[str, Any]] = []

    for slot_i, (plane, fs) in enumerate(cfg.CANONICAL_SLOTS):
        srow = pick_series_for_slot(study_routing_df, plane, fs, select_mode=select_mode)
        if srow is None:
            continue

        sp = series_dir / study_id / srow["SeriesInstanceUID"]
        if "sorted_files_json" in srow and pd.notna(srow["sorted_files_json"]):
            dcm_files = [sp / fn for fn in json.loads(srow["sorted_files_json"])]
        else:
            dcm_files = sort_dicom_files(sp)
        if not dcm_files:
            continue

        spacing = None
        if pd.notna(srow.get("pixel_spacing_row", np.nan)) and pd.notna(
            srow.get("pixel_spacing_col", np.nan)
        ):
            spacing = (float(srow["pixel_spacing_row"]), float(srow["pixel_spacing_col"]))

        n_raw = len(dcm_files)
        center_idxs = sample_trimmed_indices(n_raw, k=k, trim_frac=cfg.TRIM_FRAC)

        # Decode every needed raw DICOM index at most once
        needed_raw: set[int] = set()
        for ci in center_idxs:
            if adjacent:
                needed_raw.add(max(0, ci - 1))
                needed_raw.add(ci)
                needed_raw.add(min(n_raw - 1, ci + 1))
            else:
                needed_raw.add(ci)

        raw_cache: dict[int, np.ndarray] = {}
        for ri in sorted(needed_raw):
            arr, ok = _safe_read_raw_slice_f32(dcm_files, ri)
            if ok and arr is not None:
                raw_cache[ri] = arr
            else:
                corrupt_events.append(
                    {
                        "study": study_id,
                        "series": srow["SeriesInstanceUID"],
                        "slot": slot_i,
                        "idx": ri,
                    }
                )

        if not raw_cache:
            continue

        # 3D Series-Level [p1, p99] standardization across all decoded slices of this series
        if norm_mode == "series":
            # Subsample 2x spatially when computing series percentiles for fast, exact 3D stats
            sample_vals = np.concatenate([a[::2, ::2].ravel() for a in raw_cache.values()])
            s_lo, s_hi = np.percentile(sample_vals, [1, 99])
            denom = float(s_hi - s_lo) + 1e-6
            norm_cache = {
                ri: np.clip((a - float(s_lo)) / denom, 0.0, 1.0) for ri, a in raw_cache.items()
            }
        else:
            norm_cache = {}
            for ri, a in raw_cache.items():
                lo, hi = np.percentile(a, [1, 99])
                norm_cache[ri] = np.clip((a - float(lo)) / (float(hi - lo) + 1e-6), 0.0, 1.0)

        # Resize once per (raw_idx, fov) and assemble into `(6, K, [3], H, W)` uint8
        for fov in fovs:
            fov_f = float(fov)
            resized_cache = {
                ri: np.clip(
                    np.round(
                        physical_aware_resize(
                            a, spacing, target_fov_mm=fov_f, target_px=cfg.INPUT_SIZE
                        )
                        * 255.0
                    ),
                    0,
                    255,
                ).astype(np.uint8)
                for ri, a in norm_cache.items()
            }
            zero_slice = np.zeros((cfg.INPUT_SIZE, cfg.INPUT_SIZE), dtype=np.uint8)
            for ki, ci in enumerate(center_idxs):
                if adjacent:
                    p_idx = max(0, ci - 1)
                    n_idx = min(n_raw - 1, ci + 1)
                    volumes[fov_f][slot_i, ki, 0] = resized_cache.get(p_idx, zero_slice)
                    volumes[fov_f][slot_i, ki, 1] = resized_cache.get(ci, zero_slice)
                    volumes[fov_f][slot_i, ki, 2] = resized_cache.get(n_idx, zero_slice)
                else:
                    volumes[fov_f][slot_i, ki] = resized_cache.get(ci, zero_slice)

        slot_mask[slot_i] = 1.0

    return volumes, slot_mask, corrupt_events


def _cache_one_study_v3(
    args: tuple[str, list[dict[str, Any]], str, str, dict[str, Any], tuple[float, ...], int],
) -> tuple[str, int, list[dict[str, Any]]]:
    """Worker process: extract and save v3 physics-clean `<study_id>.npz` (single-FOV or dual-FOV)."""
    study_id, study_rows, series_dir_str, out_dir_str, cfg_kwargs, fovs, compresslevel = args
    out_path = Path(out_dir_str) / f"{study_id}.npz"
    if out_path.exists():
        return study_id, 0, []

    cfg = CFG(**cfg_kwargs)
    study_routing_df = pd.DataFrame(study_rows)
    vols, slot_mask, corrupt = extract_study_volume_v3(
        study_id=study_id,
        study_routing_df=study_routing_df,
        series_dir=Path(series_dir_str),
        cfg=cfg,
        k_slices=cfg.K_CACHE,
        fovs=fovs,
    )
    tmp_path = out_path.with_suffix(".tmp.npz")
    if len(fovs) == 1:
        _savez_fast(
            tmp_path,
            compresslevel=compresslevel,
            volume=vols[float(fovs[0])],
            slot_mask=slot_mask,
        )
    else:
        _savez_fast(
            tmp_path,
            compresslevel=compresslevel,
            volume_180=vols[float(fovs[0])],
            volume_110=vols[float(fovs[1])],
            slot_mask=slot_mask,
        )
    tmp_path.replace(out_path)
    return study_id, int(out_path.stat().st_size), corrupt


def build_volume_cache_v3(
    study_ids: list[str],
    routing_df: pd.DataFrame,
    series_dir: Path,
    out_dir: Path,
    cfg: CFG,
    fovs: tuple[float, ...] | None = None,
    compresslevel: int = 6,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Build v3 physics-clean `.npz` cache (3D series [p1, p99] + physical adjacent +-1 2.5D).

    Pass `fovs=(180.0,)` or `fovs=(110.0,)` (recommended for Kaggle's 19.5 GB working disk limit
    at `K_CACHE=8`, ~12-13 GB per scale) to save `volume` + `slot_mask`, or `fovs=(180.0, 110.0)`
    to save a unified dual-scale `.npz` (`volume_180` + `volume_110` + `slot_mask`).
    """
    target_fovs = tuple(float(f) for f in (fovs if fovs is not None else (cfg.TARGET_FOV_MM,)))
    out_dir.mkdir(parents=True, exist_ok=True)
    already_done = {p.stem for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")}
    remaining = [sid for sid in study_ids if sid not in already_done]
    print(
        f"v3 Physics Cache (fovs={target_fovs}, K={cfg.K_CACHE}, zlib={compresslevel}): "
        f"{len(already_done)} already cached, {len(remaining)} remaining -> {out_dir}"
    )

    if not remaining:
        total_mb = sum(p.stat().st_size for p in out_dir.glob("*.npz")) / 1e6
        return {
            "cached_now": 0,
            "total_files": len(already_done),
            "total_size_mb": round(total_mb, 1),
            "corrupt": [],
        }

    grouped = {
        sid: grp.to_dict(orient="records")
        for sid, grp in routing_df[routing_df["StudyInstanceUID"].isin(remaining)].groupby(
            "StudyInstanceUID"
        )
    }
    cfg_kwargs = {
        "K_CACHE": cfg.K_CACHE,
        "K_SLICES": cfg.K_SLICES,
        "TRIM_FRAC": cfg.TRIM_FRAC,
        "INPUT_SIZE": cfg.INPUT_SIZE,
        "TARGET_FOV_MM": target_fovs[0],
        "NORM_MODE": getattr(cfg, "NORM_MODE", "series"),
        "PREPROC_25D_MODE": getattr(cfg, "PREPROC_25D_MODE", "adjacent"),
        "SERIES_SELECT_MODE": getattr(cfg, "SERIES_SELECT_MODE", "diagnostic_2d"),
    }
    tasks = [
        (
            sid,
            grouped.get(sid, []),
            str(series_dir),
            str(out_dir),
            cfg_kwargs,
            target_fovs,
            int(compresslevel),
        )
        for sid in remaining
    ]

    workers = max_workers or min(4, max(1, (os.cpu_count() or 2)))
    corrupt_all: list[dict[str, Any]] = []
    written = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_cache_one_study_v3, t) for t in tasks]
        for fut in tqdm(
            as_completed(futures), total=len(futures), desc="Caching v3 physics volumes"
        ):
            _, nbytes, corrupt = fut.result()
            if nbytes > 0:
                written += 1
            corrupt_all.extend(corrupt)

    if corrupt_all:
        corrupt_log = out_dir / "corrupt_dicom_log.jsonl"
        with open(corrupt_log, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(ev) + "\n" for ev in corrupt_all)

    total_files = len(list(out_dir.glob("*.npz")))
    total_mb = sum(p.stat().st_size for p in out_dir.glob("*.npz")) / 1e6
    print(
        f"Done. Cached {written} new v3 studies | Total: {total_files} files ({total_mb:.1f} MB) | Corrupt: {len(corrupt_all)}"
    )
    return {
        "cached_now": written,
        "total_files": total_files,
        "total_size_mb": round(total_mb, 1),
        "corrupt": corrupt_all,
    }
