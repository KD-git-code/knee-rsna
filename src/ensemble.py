"""Per-class temperature scaling, 5-fold nested-CV ensemble benchmarking, and calibrated blending.

Post-training tools designed for multi-family RSNA knee MRI ensembling
(e.g., ConvNeXt-Small + ResNet50d + DINOv3-Small):
1. ID-safe alignment of saved `val_preds_fold*.npz` files by `StudyInstanceUID`.
2. Per-model, per-class Temperature Scaling (`T_{m,c}`) minimizing masked binary NLL.
3. Leak-free **5-Fold Nested CV** on `weak_val` (fit temperatures + class-wise weights on
   4/5, evaluate on held-out 1/5) comparing:
   - `"prob"`   : calibrated probability blend with class-wise `12 x M` simplex weights
   - `"logit"`  : calibrated log-odds blend (preserves tail ranking under AUC-ROC)
   - `"rank"`   : per-column percentile rank blend with class-wise `12 x M` weights
   - `"hybrid"` : 50% calibrated logit + 50% rank blend
   - `"stacker"`: heavily L2-regularized cross-label Logistic stacker (`12*M -> 12`)
4. Auto-selection (or manual pinning) of the winning blend mode, plus JSON serialization
   (`save_ensemble_config` / `load_ensemble_config` / `apply_ensemble_config`) for
   Internet-OFF Kaggle submission notebooks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _rank_normalize(probs: np.ndarray) -> np.ndarray:
    """Convert each label column to `[0, 1]` percentile ranks."""
    out = np.zeros_like(probs, dtype=np.float64)
    n = probs.shape[0]
    denom = max(1, n - 1)
    for j in range(probs.shape[1]):
        out[:, j] = (rankdata(probs[:, j]) - 1.0) / denom if n > 1 else probs[:, j]
    return out


def _binary_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    p = _sigmoid(logits)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    y = (targets >= 0.5).astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_macro_auc(
    probs: np.ndarray, targets: np.ndarray, masks: np.ndarray
) -> tuple[float, np.ndarray]:
    """Compute macro AUC and per-label AUC array `(12,)` respecting `masks == 1.0`."""
    n_labels = probs.shape[1]
    per_lbl = np.full(n_labels, np.nan, dtype=np.float64)
    for c in range(n_labels):
        v = masks[:, c] == 1.0
        yt = (targets[v, c] >= 0.5).astype(int)
        if v.sum() >= 2 and len(np.unique(yt)) >= 2:
            per_lbl[c] = float(roc_auc_score(yt, probs[v, c]))
    return float(np.nanmean(per_lbl)), per_lbl


def compute_diagnostic_youden_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    label_cols: list[str],
) -> dict[str, float]:
    """Compute per-class Youden-J thresholds for clinical diagnostics ONLY (never for AUC submission)."""
    out: dict[str, float] = {}
    for c, lbl in enumerate(label_cols):
        v = masks[:, c] == 1.0
        yt = (targets[v, c] >= 0.5).astype(int)
        if v.sum() < 5 or len(np.unique(yt)) < 2:
            out[lbl] = 0.5
            continue
        fpr, tpr, thr = roc_curve(yt, probs[v, c])
        best_idx = int(np.argmax(tpr - fpr))
        out[lbl] = float(np.clip(thr[best_idx], 0.01, 0.99))
    return out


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


def _transform_for_blend(
    calibrated_probs_list: list[np.ndarray],
    blend_mode: str,
) -> list[np.ndarray]:
    """Map calibrated probabilities into the target blending space (`prob`, `logit`, `rank`, `hybrid`)."""
    if blend_mode == "prob":
        return [p.astype(np.float64) for p in calibrated_probs_list]
    if blend_mode == "logit":
        return [_probs_to_logits(p) for p in calibrated_probs_list]
    if blend_mode == "rank":
        return [_rank_normalize(p) for p in calibrated_probs_list]
    if blend_mode == "hybrid":
        return [
            0.5 * p.astype(np.float64) + 0.5 * _rank_normalize(p) for p in calibrated_probs_list
        ]
    raise ValueError(f"Unsupported blend_mode: {blend_mode}")


def apply_ensemble_weights(
    calibrated_probs_list: list[np.ndarray],
    weights_mat: np.ndarray,
    blend_mode: str = "logit",
) -> np.ndarray:
    """Blend `M` calibrated `(N, 12)` probability arrays using `(12, M)` class-wise weights.

    Returns continuous probabilities in `[0, 1]` suitable for Macro AUC-ROC evaluation.
    """
    if blend_mode == "hybrid":
        # 50% calibrated log-odds blend + 50% rank-percentile blend
        logit_blend = apply_ensemble_weights(calibrated_probs_list, weights_mat, blend_mode="logit")
        rank_blend = apply_ensemble_weights(calibrated_probs_list, weights_mat, blend_mode="rank")
        return np.clip(0.5 * logit_blend + 0.5 * rank_blend, 0.0, 1.0)

    transformed = _transform_for_blend(calibrated_probs_list, blend_mode)
    stacked = np.stack(transformed, axis=-1)  # (N, 12, M)
    blended = np.einsum("ncm,cm->nc", stacked, weights_mat)
    if blend_mode == "logit":
        return _sigmoid(blended)
    return np.clip(blended, 0.0, 1.0)


def fit_classwise_ensemble_weights(
    calibrated_probs_list: list[np.ndarray],
    targets: np.ndarray,
    masks: np.ndarray,
    blend_mode: str = "logit",
    reg_strength: float = 0.015,
    n_dirichlet: int = 400,
    seed: int = 42,
) -> np.ndarray:
    """Optimize a `(12, M)` matrix of simplex weights maximizing per-class validation AUC.

    Uses Dirichlet simplex search followed by Nelder-Mead refinement with L2 regularization
    toward uniform `1/M` weights to avoid overfitting `weak_val`.
    """
    M = len(calibrated_probs_list)
    n_labels = targets.shape[1]
    if M == 1:
        return np.ones((n_labels, 1), dtype=np.float64)

    space = "logit" if blend_mode == "hybrid" else blend_mode
    transformed = _transform_for_blend(calibrated_probs_list, space)

    rng = np.random.RandomState(seed)
    uniform = np.full(M, 1.0 / M, dtype=np.float64)
    weights_mat = np.tile(uniform, (n_labels, 1))

    candidates = [uniform] + [np.eye(M)[i] for i in range(M)]
    candidates.extend(rng.dirichlet(np.ones(M), size=n_dirichlet))
    cand_arr = np.asarray(candidates, dtype=np.float64)

    for c in range(n_labels):
        valid = masks[:, c] == 1.0
        yt = (targets[valid, c] >= 0.5).astype(int)
        if valid.sum() < 10 or len(np.unique(yt)) < 2:
            continue

        P_c = np.stack([arr[valid, c] for arr in transformed], axis=0)  # (M, N_valid)

        def objective(raw_w: np.ndarray) -> float:
            w = np.clip(raw_w, 0.0, None)
            s = w.sum()
            w = uniform if s <= 1e-12 else (w / s)
            blend = w @ P_c
            auc = roc_auc_score(yt, blend)
            reg = reg_strength * float(np.sum((w - uniform) ** 2))
            return -float(auc) + reg

        scores = np.array([objective(w) for w in cand_arr])
        best_w = cand_arr[int(np.argmin(scores))].copy()

        res = minimize(
            objective, best_w, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3}
        )
        w_opt = np.clip(res.x, 0.0, None)
        w_opt = uniform if w_opt.sum() <= 1e-12 else (w_opt / w_opt.sum())
        weights_mat[c] = w_opt

    return weights_mat


def _fit_cross_label_stacker(
    calibrated_probs_list: list[np.ndarray],
    targets: np.ndarray,
    masks: np.ndarray,
    C: float = 0.05,
) -> dict[str, Any]:
    """Fit a heavily L2-regularized cross-label logistic meta-learner (`12*M -> 12`)."""
    X = np.concatenate([_probs_to_logits(p) for p in calibrated_probs_list], axis=1)  # (N, 12*M)
    n_labels = targets.shape[1]
    coef = np.zeros((n_labels, X.shape[1]), dtype=np.float64)
    intercept = np.zeros(n_labels, dtype=np.float64)

    for c in range(n_labels):
        v = masks[:, c] == 1.0
        yt = (targets[v, c] >= 0.5).astype(int)
        if v.sum() < 15 or len(np.unique(yt)) < 2:
            continue
        clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        clf.fit(X[v], yt)
        coef[c] = clf.coef_[0]
        intercept[c] = float(clf.intercept_[0])
    return {"coef": coef, "intercept": intercept, "C": C}


def _apply_cross_label_stacker(
    calibrated_probs_list: list[np.ndarray],
    stacker: dict[str, Any],
) -> np.ndarray:
    X = np.concatenate([_probs_to_logits(p) for p in calibrated_probs_list], axis=1)
    coef = np.asarray(stacker["coef"], dtype=np.float64)
    intercept = np.asarray(stacker["intercept"], dtype=np.float64)
    return _sigmoid(X @ coef.T + intercept[None, :])


def _load_and_align_npz(
    val_npz_paths: list[Path | str],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Load multiple `val_preds_fold*.npz` files and align rows strictly by `StudyInstanceUID`."""
    raw_dicts = []
    for p in val_npz_paths:
        with np.load(p, allow_pickle=True) as d:
            raw_dicts.append({k: d[k] for k in d.files})

    ref = raw_dicts[0]
    weak_sids = [str(s) for s in ref["weak_sids"]]
    gold_sids = [str(s) for s in ref["gold_sids"]]
    weak_targets = ref["weak_targets"].astype(np.float64)
    weak_masks = ref["weak_masks"].astype(np.float64)
    gold_targets = ref["gold_targets"].astype(np.float64)
    gold_masks = ref["gold_masks"].astype(np.float64)

    weak_probs_list: list[np.ndarray] = []
    gold_probs_list: list[np.ndarray] = []

    for idx, d in enumerate(raw_dicts):
        cur_ws = [str(s) for s in d["weak_sids"]]
        cur_gs = [str(s) for s in d["gold_sids"]]
        if cur_ws == weak_sids:
            weak_probs_list.append(d["weak_probs"].astype(np.float64))
        else:
            w_map = {sid: i for i, sid in enumerate(cur_ws)}
            order = [w_map[sid] for sid in weak_sids]
            weak_probs_list.append(d["weak_probs"][order].astype(np.float64))

        if cur_gs == gold_sids:
            gold_probs_list.append(d["gold_probs"].astype(np.float64))
        else:
            g_map = {sid: i for i, sid in enumerate(cur_gs)}
            order = [g_map[sid] for sid in gold_sids]
            gold_probs_list.append(d["gold_probs"][order].astype(np.float64))

    return weak_probs_list, weak_targets, weak_masks, gold_probs_list, gold_targets, gold_masks


def nested_cv_benchmark(
    weak_probs_raw: list[np.ndarray],
    weak_targets: np.ndarray,
    weak_masks: np.ndarray,
    reg_strength: float = 0.015,
    n_splits: int = 5,
    stacker_c: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Leak-free K-fold nested CV on `weak_val` comparing all calibration & blending regimes."""
    N, n_labels = weak_targets.shape
    M = len(weak_probs_raw)
    modes = ("prob", "logit", "rank", "hybrid", "stacker")
    oof_preds = {m: np.zeros((N, n_labels), dtype=np.float64) for m in modes}

    kf = KFold(n_splits=min(n_splits, max(2, N // 10)), shuffle=True, random_state=seed)
    for fold_idx, (tr, va) in enumerate(kf.split(np.arange(N))):
        tr_probs = [p[tr] for p in weak_probs_raw]
        va_probs = [p[va] for p in weak_probs_raw]
        tr_t, tr_m = weak_targets[tr], weak_masks[tr]

        temps = [fit_per_class_temperatures(p, tr_t, tr_m) for p in tr_probs]
        tr_cal = [apply_temperature_scaling(p, t) for p, t in zip(tr_probs, temps)]
        va_cal = [apply_temperature_scaling(p, t) for p, t in zip(va_probs, temps)]

        for mode in ("prob", "logit", "rank", "hybrid"):
            w_mat = fit_classwise_ensemble_weights(
                tr_cal,
                tr_t,
                tr_m,
                blend_mode=mode,
                reg_strength=reg_strength,
                n_dirichlet=250,
                seed=seed + fold_idx,
            )
            oof_preds[mode][va] = apply_ensemble_weights(va_cal, w_mat, blend_mode=mode)

        stk = _fit_cross_label_stacker(tr_cal, tr_t, tr_m, C=stacker_c)
        oof_preds["stacker"][va] = _apply_cross_label_stacker(va_cal, stk)

    results: dict[str, float] = {}
    naive = np.mean(weak_probs_raw, axis=0)
    results["naive_equal"] = compute_macro_auc(naive, weak_targets, weak_masks)[0]
    for mode in modes:
        results[mode] = compute_macro_auc(oof_preds[mode], weak_targets, weak_masks)[0]
    return results


def fit_ensemble_from_npz(
    model_names: list[str],
    val_npz_paths: list[Path | str],
    label_cols: list[str],
    blend_mode: str = "auto",
    reg_strength: float = 0.015,
    stacker_c: float = 0.05,
    allow_stacker_auto: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit per-class temperatures & class-wise weights with leak-free 5-fold nested CV selection.

    Parameters
    ----------
    blend_mode : {"auto", "logit", "prob", "rank", "hybrid", "stacker"}
        When `"auto"`, runs 5-fold nested CV on `weak_val` and selects the highest OOF Macro AUC
        regime (preferring `"logit"` / `"hybrid"` / `"prob"` / `"rank"`, or `"stacker"` if
        `allow_stacker_auto=True` and it strictly wins by >= 0.002 AUC).
    """
    assert len(model_names) == len(val_npz_paths) >= 1

    (
        weak_probs_raw,
        weak_targets,
        weak_masks,
        gold_probs_raw,
        gold_targets,
        gold_masks,
    ) = _load_and_align_npz(val_npz_paths)

    # 1. Leak-free 5-fold nested CV benchmark on weak_val
    nested_scores = nested_cv_benchmark(
        weak_probs_raw,
        weak_targets,
        weak_masks,
        reg_strength=reg_strength,
        stacker_c=stacker_c,
        seed=seed,
    )

    if blend_mode == "auto":
        base_candidates = ("logit", "hybrid", "prob", "rank")
        best_base = max(base_candidates, key=lambda m: nested_scores[m])
        if allow_stacker_auto and (nested_scores["stacker"] >= nested_scores[best_base] + 0.002):
            selected_mode = "stacker"
        else:
            selected_mode = best_base
    else:
        selected_mode = blend_mode

    # 2. Fit final per-class temperatures & weights on full aligned weak_val
    temps_list = [fit_per_class_temperatures(p, weak_targets, weak_masks) for p in weak_probs_raw]
    weak_cal = [apply_temperature_scaling(p, t) for p, t in zip(weak_probs_raw, temps_list)]
    gold_cal = [apply_temperature_scaling(p, t) for p, t in zip(gold_probs_raw, temps_list)]

    weight_space = "logit" if selected_mode == "stacker" else selected_mode
    weights_mat = fit_classwise_ensemble_weights(
        weak_cal,
        weak_targets,
        weak_masks,
        blend_mode=weight_space,
        reg_strength=reg_strength,
        seed=seed,
    )
    stacker = (
        _fit_cross_label_stacker(weak_cal, weak_targets, weak_masks, C=stacker_c)
        if selected_mode == "stacker"
        else None
    )

    if selected_mode == "stacker" and stacker is not None:
        opt_weak = _apply_cross_label_stacker(weak_cal, stacker)
        opt_gold = _apply_cross_label_stacker(gold_cal, stacker)
    else:
        opt_weak = apply_ensemble_weights(weak_cal, weights_mat, blend_mode=selected_mode)
        opt_gold = apply_ensemble_weights(gold_cal, weights_mat, blend_mode=selected_mode)

    naive_weak = np.mean(weak_probs_raw, axis=0)
    naive_gold = np.mean(gold_probs_raw, axis=0)
    youden_thr = compute_diagnostic_youden_thresholds(
        opt_weak, weak_targets, weak_masks, label_cols
    )

    print("=== Ensemble Calibration & 5-Fold Nested-CV Summary ===")
    for name, pw, pg in zip(model_names, weak_probs_raw, gold_probs_raw):
        w_auc = compute_macro_auc(pw, weak_targets, weak_masks)[0]
        g_auc = compute_macro_auc(pg, gold_targets, gold_masks)[0]
        print(f"  Single [{name:<18s}] weak_val={w_auc:.4f} | gold_val={g_auc:.4f}")
    print("  --- Nested 5-Fold OOF weak_val AUC (leak-free) ---")
    for k, v in nested_scores.items():
        tag = " <-- SELECTED" if k == selected_mode else ""
        print(f"    {k:<14s}: {v:.4f}{tag}")
    print(
        f"  Final [{selected_mode}] full weak_val={compute_macro_auc(opt_weak, weak_targets, weak_masks)[0]:.4f} | "
        f"independent gold_val={compute_macro_auc(opt_gold, gold_targets, gold_masks)[0]:.4f} "
        f"(vs naive equal gold_val={compute_macro_auc(naive_gold, gold_targets, gold_masks)[0]:.4f})"
    )

    cfg_out: dict[str, Any] = {
        "model_names": list(model_names),
        "label_cols": list(label_cols),
        "blend_mode": selected_mode,
        "temperatures": {name: t.tolist() for name, t in zip(model_names, temps_list)},
        "class_weights": {lbl: weights_mat[c].tolist() for c, lbl in enumerate(label_cols)},
        "diagnostic_youden_thresholds": youden_thr,
        "nested_cv_weak_auc": nested_scores,
        "metrics": {
            "naive_weak_auc": compute_macro_auc(naive_weak, weak_targets, weak_masks)[0],
            "opt_weak_auc": compute_macro_auc(opt_weak, weak_targets, weak_masks)[0],
            "naive_gold_auc": compute_macro_auc(naive_gold, gold_targets, gold_masks)[0],
            "opt_gold_auc": compute_macro_auc(opt_gold, gold_targets, gold_masks)[0],
            "nested_selected_weak_auc": nested_scores.get(selected_mode, float("nan")),
        },
    }
    if stacker is not None:
        cfg_out["stacker"] = {
            "coef": stacker["coef"].tolist(),
            "intercept": stacker["intercept"].tolist(),
            "C": stacker["C"],
        }
    return cfg_out


def apply_ensemble_config(
    raw_probs_by_model: dict[str, np.ndarray],
    ensemble_cfg: dict[str, Any],
) -> np.ndarray:
    """Apply saved `ensemble_config.json` (per-class temperatures + calibrated blend) to test probs."""
    model_names = ensemble_cfg["model_names"]
    label_cols = ensemble_cfg["label_cols"]
    blend_mode = ensemble_cfg.get("blend_mode", "prob")

    cal_list = [
        apply_temperature_scaling(
            raw_probs_by_model[name], np.array(ensemble_cfg["temperatures"][name])
        )
        for name in model_names
    ]

    if blend_mode == "stacker" and "stacker" in ensemble_cfg:
        return np.clip(_apply_cross_label_stacker(cal_list, ensemble_cfg["stacker"]), 0.0, 1.0)

    weights_mat = np.array(
        [ensemble_cfg["class_weights"][lbl] for lbl in label_cols], dtype=np.float64
    )
    return np.clip(apply_ensemble_weights(cal_list, weights_mat, blend_mode=blend_mode), 0.0, 1.0)


def save_ensemble_config(ensemble_cfg: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ensemble_cfg, indent=2), encoding="utf-8")


def load_ensemble_config(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
