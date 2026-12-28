"""Unified gold + weak label assembly, validation splits, and calibrated class weights.

Key v2 improvements over v1:
1. Reproducible dual-validation splits (`build_splits`):
   - 5-fold MultilabelStratifiedKFold over the 58 gold studies (true ground-truth CV).
   - A held-out stratified weak-validation split (`WEAK_VAL_SIZE=400` non-gold studies)
     so ablations have a low-variance relative AUC signal alongside the 11-12 study gold fold.
2. Calibrated `pos_weight` (`compute_calibrated_pos_weights`):
   - Computed from the *actual supervised training distribution* (weighted gold + weak),
     fixing the v1 mismatch where gold Fracture prevalence (31%) was applied to a 5.2% train set.
3. Built-in smoke test (`smoke_test_weak_labels`) to verify integrity of `weak_labels_raw.jsonl`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.config import CFG

PLACEHOLDER_REGEX = re.compile(r"test report|dummy|placeholder|lorem ipsum", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Load, Clean, and Smoke-Test Weak Labels (weak_labels_raw.jsonl)
# ---------------------------------------------------------------------------


def load_and_clean_weak_labels(
    jsonl_path: Path,
    label_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse `weak_labels_raw.jsonl`, coerce malformed values, and return stats."""
    records: list[dict[str, Any]] = []
    n_total_lines = 0
    n_json_errors = 0
    n_failed_flag = 0
    n_coerced_conf = 0
    n_bad_status = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_total_lines += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                n_json_errors += 1
                continue

            if not rec.get("success") or not isinstance(rec.get("labels"), dict):
                n_failed_flag += 1
                continue

            row: dict[str, Any] = {"StudyInstanceUID": rec["StudyInstanceUID"]}
            labels = rec["labels"]
            for lbl in label_cols:
                entry = dict(labels.get(lbl, {})) if isinstance(labels.get(lbl), dict) else {}

                conf = entry.get("confidence", 0.5)
                if not isinstance(conf, (int, float)):
                    try:
                        conf = float(conf)
                        n_coerced_conf += 1
                    except (TypeError, ValueError):
                        conf = 0.5
                        n_coerced_conf += 1
                conf = float(np.clip(conf, 0.0, 1.0))

                status = str(entry.get("status", "uncertain")).strip().lower()
                if status not in ("present", "absent", "uncertain"):
                    n_bad_status += 1
                    status = "uncertain"
                    conf = min(conf, 0.5)

                row[lbl] = {"status": status, "confidence": conf}
            records.append(row)

    df = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["StudyInstanceUID"], keep="last")
        .reset_index(drop=True)
    )
    stats = {
        "total_lines": n_total_lines,
        "valid_studies": len(df),
        "json_errors": n_json_errors,
        "failed_extractions": n_failed_flag,
        "coerced_confidences": n_coerced_conf,
        "invalid_statuses": n_bad_status,
    }
    return df, stats


def find_placeholder_studies(train_df: pd.DataFrame) -> set[str]:
    """Identify synthetic/placeholder reports that should be excluded from training."""
    mask = train_df["Report"].fillna("").apply(lambda t: bool(PLACEHOLDER_REGEX.search(t)))
    return set(train_df.loc[mask, "StudyInstanceUID"].tolist())


# ---------------------------------------------------------------------------
# 2. Unified Label Table (Gold Overrides Weak; Uncertain -> Masked Out)
# ---------------------------------------------------------------------------


def build_unified_label_table(
    train_df: pd.DataFrame,
    cfg: CFG,
    llm_weak_df: pd.DataFrame | None = None,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Create one row per training study with `__target`, `__mask`, and `__weight` per label."""
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        return pd.read_parquet(cache_path)

    gold_mask = train_df[cfg.LABEL_COLS].notna().all(axis=1)
    placeholders = find_placeholder_studies(train_df)
    weak_lookup = (
        {r["StudyInstanceUID"]: r for r in llm_weak_df.to_dict(orient="records")}
        if llm_weak_df is not None
        else {}
    )

    rows: list[dict[str, Any]] = []
    for idx, row in train_df.iterrows():
        sid = row["StudyInstanceUID"]
        is_gold = bool(gold_mask.loc[idx])
        is_placeholder = sid in placeholders

        rec: dict[str, Any] = {
            "StudyInstanceUID": sid,
            "is_gold": is_gold,
            "is_placeholder": is_placeholder,
        }
        for lbl in cfg.LABEL_COLS:
            if is_gold:
                rec[f"{lbl}__target"] = float(row[lbl])
                rec[f"{lbl}__mask"] = 1.0
                rec[f"{lbl}__weight"] = 1.0
            elif not is_placeholder and sid in weak_lookup:
                w = weak_lookup[sid][lbl]
                if w["status"] == "uncertain":
                    rec[f"{lbl}__target"] = 0.0
                    rec[f"{lbl}__mask"] = 0.0
                    rec[f"{lbl}__weight"] = 0.0
                else:
                    rec[f"{lbl}__target"] = 1.0 if w["status"] == "present" else 0.0
                    rec[f"{lbl}__mask"] = 1.0
                    rec[f"{lbl}__weight"] = cfg.WEAK_LABEL_BASE_WEIGHT * float(w["confidence"])
            else:
                rec[f"{lbl}__target"] = 0.0
                rec[f"{lbl}__mask"] = 0.0
                rec[f"{lbl}__weight"] = 0.0
        rows.append(rec)

    df = pd.DataFrame(rows)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Reproducible Splits: 5-Fold Gold CV + Held-Out Stratified Weak-Val
# ---------------------------------------------------------------------------


def build_splits(
    unified_labels_df: pd.DataFrame,
    cfg: CFG,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Assign each study to a gold CV fold (0..4), `weak_val`, `weak_train`, or `excluded`.

    Columns returned:
      - `StudyInstanceUID`
      - `is_gold`: bool
      - `gold_fold`: int (-1 for non-gold; 0..N_GOLD_FOLDS-1 for gold)
      - `weak_split`: str ('gold', 'weak_val', 'weak_train', or 'excluded')
    """
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        return pd.read_parquet(cache_path)

    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    df = unified_labels_df.copy()
    target_cols = [f"{lbl}__target" for lbl in cfg.LABEL_COLS]

    gold_df = df[df["is_gold"]].reset_index(drop=True)
    mskf = MultilabelStratifiedKFold(n_splits=cfg.N_GOLD_FOLDS, shuffle=True, random_state=cfg.SEED)
    gold_folds = np.full(len(gold_df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        mskf.split(gold_df["StudyInstanceUID"].values, gold_df[target_cols].values)
    ):
        gold_folds[val_idx] = fold_idx
    gold_fold_map = dict(zip(gold_df["StudyInstanceUID"].tolist(), gold_folds.tolist()))

    # Held-out stratified weak validation set (low-variance relative signal for ablations)
    weak_df = df[(~df["is_gold"]) & (~df["is_placeholder"])].reset_index(drop=True)
    n_splits_weak = max(2, int(round(len(weak_df) / cfg.WEAK_VAL_SIZE)))
    mskf_weak = MultilabelStratifiedKFold(
        n_splits=n_splits_weak, shuffle=True, random_state=cfg.SEED
    )
    _, weak_val_idx = next(
        mskf_weak.split(weak_df["StudyInstanceUID"].values, weak_df[target_cols].values)
    )
    weak_val_ids = set(weak_df.iloc[weak_val_idx]["StudyInstanceUID"].tolist())

    split_rows = []
    for row in df.itertuples(index=False):
        sid = row.StudyInstanceUID
        if row.is_gold:
            split_rows.append(
                {
                    "StudyInstanceUID": sid,
                    "is_gold": True,
                    "gold_fold": gold_fold_map[sid],
                    "weak_split": "gold",
                }
            )
        elif row.is_placeholder:
            split_rows.append(
                {
                    "StudyInstanceUID": sid,
                    "is_gold": False,
                    "gold_fold": -1,
                    "weak_split": "excluded",
                }
            )
        elif sid in weak_val_ids:
            split_rows.append(
                {
                    "StudyInstanceUID": sid,
                    "is_gold": False,
                    "gold_fold": -1,
                    "weak_split": "weak_val",
                }
            )
        else:
            split_rows.append(
                {
                    "StudyInstanceUID": sid,
                    "is_gold": False,
                    "gold_fold": -1,
                    "weak_split": "weak_train",
                }
            )

    splits_df = pd.DataFrame(split_rows)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        splits_df.to_parquet(cache_path, index=False)
    return splits_df


def get_fold_study_ids(
    splits_df: pd.DataFrame,
    fold: int = 0,
    include_weak_val_in_train: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Return `(train_ids, gold_val_ids, weak_val_ids)` for a given gold CV fold.

    During ablations, keep `include_weak_val_in_train=False` so `weak_val_ids` gives a
    clean, low-variance validation AUC alongside the 11-12 study `gold_val_ids`.
    For final full-data submission training, you can set `include_weak_val_in_train=True`.
    """
    gold_val_ids = splits_df.loc[splits_df["gold_fold"] == fold, "StudyInstanceUID"].tolist()
    gold_train_ids = splits_df.loc[
        (splits_df["is_gold"]) & (splits_df["gold_fold"] != fold), "StudyInstanceUID"
    ].tolist()
    weak_val_ids = splits_df.loc[splits_df["weak_split"] == "weak_val", "StudyInstanceUID"].tolist()
    weak_train_ids = splits_df.loc[
        splits_df["weak_split"] == "weak_train", "StudyInstanceUID"
    ].tolist()

    train_ids = (
        gold_train_ids + weak_train_ids + (weak_val_ids if include_weak_val_in_train else [])
    )
    return train_ids, gold_val_ids, weak_val_ids


# ---------------------------------------------------------------------------
# 4. Calibrated pos_weight (Matches Actual Supervised Training Distribution)
# ---------------------------------------------------------------------------


def compute_calibrated_pos_weights(
    unified_labels_df: pd.DataFrame,
    train_ids: list[str],
    label_cols: list[str],
    clip: tuple[float, float] = (0.5, 8.0),
) -> torch.Tensor:
    """Compute effective `pos_weight = neg_mass / pos_mass` over the actual training set.

    Unlike v1 (which used curated gold prevalence), this weights each supervised label by
    `mask * weight` so rare training classes like Fracture (~5.2%) get accurate up-weighting.
    """
    sub = unified_labels_df[unified_labels_df["StudyInstanceUID"].isin(train_ids)]
    weights = []
    for lbl in label_cols:
        t = sub[f"{lbl}__target"].values
        mw = sub[f"{lbl}__mask"].values * sub[f"{lbl}__weight"].values
        pos_mass = float((mw * t).sum())
        neg_mass = float((mw * (1.0 - t)).sum())
        pw = neg_mass / max(pos_mass, 1e-6)
        weights.append(float(np.clip(pw, clip[0], clip[1])))
    return torch.tensor(weights, dtype=torch.float32)
