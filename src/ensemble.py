"""Per-class temperature scaling and class-wise simplex ensemble weight optimization.

Why this matters for multi-backbone ensembling (DINOv3 + ConvNeXt + ResNet):
1. Per-class temperature scaling (`fit_per_class_temperatures`):
   Different architectures produce differently sharpened probability distributions
   (e.g., CNNs are often sharper than ViTs). Fitting a scalar temperature `T_{m,c}` per
   model `m` and finding `c` via NLL minimization puts all models on the same calibrated
   probability scale BEFORE blending so no overconfident model dominates.
2. Class-wise `12 x M` ensemble weights (`fit_classwise_ensemble_weights`):
   Each of the 12 knee findings gets its own simplex weight vector `w_c` (`w >= 0, sum=1`)
   optimized on OOF `weak_val` ROC-AUC via Dirichlet random search + Nelder-Mead/SLSQP
   with mild L2 regularization toward uniform `1/M` to prevent overfitting.
3. Clean serialization (`save_ensemble_config` / `load_ensemble_config` / `apply_ensemble_config`)
   so offline submission notebooks can apply exact calibrated weights at test time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import roc_auc_score


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _binary_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    p = _sigmoid(logits)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    y = (targets >= 0.5).astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_per_class_temperatures(
    probs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    t_bounds: tuple[float, float] = (0.2, 5.0),
) -> np.ndarray:
    """Fit one temperature `T_c` per class minimizing masked binary NLL on validation predictions."""
    n_labels = probs.shape[1]
    logits = _probs_to_logits(probs)
    temps = np.ones(n_labels, dtype=np.float64)

    for c in range(n_labels):
        valid = masks[:, c] == 1.0
        if valid.sum() < 10:
            continue
        lc = logits[valid, c]
        yc = targets[valid, c]
        if len(np.unique((yc >= 0.5).astype(int))) < 2:
            continue
        res = minimize_scalar(
            lambda t: _binary_nll(lc / t, yc),
            bounds=t_bounds,
            method="bounded",
        )
        temps[c] = float(res.x)
    return temps


def apply_temperature_scaling(probs: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """Apply per-class temperatures `(12,)` to `(N, 12)` probabilities."""
    logits = _probs_to_logits(probs)
    scaled = logits / np.asarray(temperatures, dtype=np.float64).reshape(1, -1)
    return _sigmoid(scaled)


def fit_classwise_ensemble_weights(
    calibrated_probs_list: list[np.ndarray],
    targets: np.ndarray,
    masks: np.ndarray,
    reg_strength: float = 0.005,
    n_dirichlet: int = 400,
    seed: int = 42,
) -> np.ndarray:
    """Optimize a `(12, M)` matrix of simplex weights maximizing per-class validation AUC.

    Uses Dirichlet simplex search followed by Nelder-Mead refinement with mild L2
    regularization toward uniform `1/M` weights to avoid overfitting `weak_val`.
    """
    M = len(calibrated_probs_list)
    n_labels = targets.shape[1]
    if M == 1:
        return np.ones((n_labels, 1), dtype=np.float64)

    rng = np.random.RandomState(seed)
    uniform = np.full(M, 1.0 / M, dtype=np.float64)
    weights_mat = np.tile(uniform, (n_labels, 1))

    # Candidate pool: uniform + corners + Dirichlet samples
    candidates = [uniform] + [np.eye(M)[i] for i in range(M)]
    candidates.extend(rng.dirichlet(np.ones(M), size=n_dirichlet))
    cand_arr = np.asarray(candidates, dtype=np.float64)  # (C, M)

    for c in range(n_labels):
        valid = masks[:, c] == 1.0
        yt = (targets[valid, c] >= 0.5).astype(int)
        if valid.sum() < 10 or len(np.unique(yt)) < 2:
            continue

        # Stack model predictions for class c -> (M, N_valid)
        P_c = np.stack([p[valid, c] for p in calibrated_probs_list], axis=0)

        def objective(raw_w: np.ndarray) -> float:
            w = np.clip(raw_w, 0.0, None)
            s = w.sum()
            w = uniform if s <= 1e-12 else (w / s)
            blend = w @ P_c
            auc = roc_auc_score(yt, blend)
            reg = reg_strength * float(np.sum((w - uniform) ** 2))
            return -float(auc) + reg

        # 1. Global search over Dirichlet simplex candidates
        scores = np.array([objective(w) for w in cand_arr])
        best_w = cand_arr[int(np.argmin(scores))].copy()

        # 2. Local Nelder-Mead refinement from best Dirichlet point
        res = minimize(objective, best_w, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3})
        w_opt = np.clip(res.x, 0.0, None)
        w_opt = uniform if w_opt.sum() <= 1e-12 else (w_opt / w_opt.sum())
        weights_mat[c] = w_opt

    return weights_mat


def fit_ensemble_from_npz(
    model_names: list[str],
    val_npz_paths: list[Path | str],
    label_cols: list[str],
    reg_strength: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit per-class temperatures and class-wise weights from saved `val_preds_fold*.npz` files."""
    assert len(model_names) == len(val_npz_paths) >= 1

    weak_probs_raw: list[np.ndarray] = []
    gold_probs_raw: list[np.ndarray] = []
    weak_targets = weak_masks = gold_targets = gold_masks = None

    for p in val_npz_paths:
        with np.load(p, allow_pickle=True) as d:
            weak_probs_raw.append(d["weak_probs"].astype(np.float64))
            gold_probs_raw.append(d["gold_probs"].astype(np.float64))
            if weak_targets is None:
                weak_targets, weak_masks = d["weak_targets"], d["weak_masks"]
                gold_targets, gold_masks = d["gold_targets"], d["gold_masks"]

    # 1. Fit per-class temperature scaling on each model's weak_val predictions
    temps_list = [
        fit_per_class_temperatures(p, weak_targets, weak_masks)
        for p in weak_probs_raw
    ]
    weak_cal = [apply_temperature_scaling(p, t) for p, t in zip(weak_probs_raw, temps_list)]
    gold_cal = [apply_temperature_scaling(p, t) for p, t in zip(gold_probs_raw, temps_list)]

    # 2. Optimize class-wise 12 x M ensemble weights on calibrated weak_val predictions
    weights_mat = fit_classwise_ensemble_weights(
        weak_cal, weak_targets, weak_masks, reg_strength=reg_strength, seed=seed
    )

    def _macro_auc(probs: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> float:
        aucs = []
        for c in range(probs.shape[1]):
            v = masks[:, c] == 1.0
            yt = (targets[v, c] >= 0.5).astype(int)
            if v.sum() >= 2 and len(np.unique(yt)) >= 2:
                aucs.append(roc_auc_score(yt, probs[v, c]))
        return float(np.mean(aucs))

    # Compare individual models vs naive uniform blend vs calibrated class-wise blend
    naive_weak = np.mean(weak_probs_raw, axis=0)
    naive_gold = np.mean(gold_probs_raw, axis=0)

    opt_weak = apply_ensemble_weights(weak_cal, weights_mat)
    opt_gold = apply_ensemble_weights(gold_cal, weights_mat)

    print("=== Ensemble Calibration & Weighting Summary ===")
    for name, pw, pg in zip(model_names, weak_probs_raw, gold_probs_raw):
        print(f"  Single [{name:<18s}] weak_val={_macro_auc(pw, weak_targets, weak_masks):.4f} | "
              f"gold_val={_macro_auc(pg, gold_targets, gold_masks):.4f}")
    print(f"  Naive Equal Blend           weak_val={_macro_auc(naive_weak, weak_targets, weak_masks):.4f} | "
          f"gold_val={_macro_auc(naive_gold, gold_targets, gold_masks):.4f}")
    print(f"  Calibrated Class-Wise Blend weak_val={_macro_auc(opt_weak, weak_targets, weak_masks):.4f} | "
          f"gold_val={_macro_auc(opt_gold, gold_targets, gold_masks):.4f}")

    return {
        "model_names": list(model_names),
        "label_cols": list(label_cols),
        "temperatures": {name: t.tolist() for name, t in zip(model_names, temps_list)},
        "class_weights": {lbl: weights_mat[c].tolist() for c, lbl in enumerate(label_cols)},
        "metrics": {
            "naive_weak_auc": _macro_auc(naive_weak, weak_targets, weak_masks),
            "opt_weak_auc": _macro_auc(opt_weak, weak_targets, weak_masks),
            "naive_gold_auc": _macro_auc(naive_gold, gold_targets, gold_masks),
            "opt_gold_auc": _macro_auc(opt_gold, gold_targets, gold_masks),
        },
    }


def apply_ensemble_weights(
    calibrated_probs_list: list[np.ndarray],
    weights_mat: np.ndarray,
) -> np.ndarray:
    """Blend `M` calibrated `(N, 12)` probability arrays using `(12, M)` class-wise weights."""
    stacked = np.stack(calibrated_probs_list, axis=-1)  # (N, 12, M)
    return np.einsum("ncm,cm->nc", stacked, weights_mat)


def apply_ensemble_config(
    raw_probs_by_model: dict[str, np.ndarray],
    ensemble_cfg: dict[str, Any],
) -> np.ndarray:
    """Apply saved `ensemble_config.json` (per-class temperatures + class-wise weights) to test probs."""
    model_names = ensemble_cfg["model_names"]
    label_cols = ensemble_cfg["label_cols"]

    cal_list = [
        apply_temperature_scaling(raw_probs_by_model[name], np.array(ensemble_cfg["temperatures"][name]))
        for name in model_names
    ]
    weights_mat = np.array([ensemble_cfg["class_weights"][lbl] for lbl in label_cols], dtype=np.float64)
    return np.clip(apply_ensemble_weights(cal_list, weights_mat), 0.0, 1.0)


def save_ensemble_config(ensemble_cfg: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ensemble_cfg, indent=2), encoding="utf-8")


def load_ensemble_config(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
