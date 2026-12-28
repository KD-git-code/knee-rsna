"""Loss functions for v2/v3 RSNA Knee MRI training.

Includes:
1. `asymmetric_focal_bce` (Asymmetric Loss / ASL, Ridnik et al. ICCV 2021):
   Multi-label focal loss tailored to severe class imbalance + noisy weak labels.
   Down-weights easy negatives (`gamma_neg=2.0`, probability margin `clip=0.05`) while
   preserving full gradient on rare positives (`gamma_pos=0.0`), with optional per-label
   `pos_weight` and EDA-grounded `class_loss_weights`.
2. `focal_tversky_loss` (Batch-level Focal Tversky):
   Directly penalizes False Negatives more than False Positives (`beta=0.7 > alpha=0.3`,
   `gamma=0.75`) to sharpen ranking on rare findings (`Fracture`, `MCL`, `Lateral Meniscus`).
   Includes a zero-positive batch guard so micro-batches without rare positives stay stable.
3. `masked_weighted_bce`: standard calibrated BCE (used when `USE_ASL_TVERSKY=False`).
4. `masked_aux_bce`: soft "any positive finding" auxiliary regularizer.
5. `QueuedInfoNCELoss`: MoCo-style FIFO embedding queue (128 negatives) for image-report
   contrastive alignment when `CFG.USE_CONTRASTIVE = True`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.config import CFG


def masked_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar masked weighted BCE and detached per-label loss breakdown `(12,)`."""
    per_elem = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    mw = mask * weight
    if class_weights is not None:
        mw = mw * class_weights.view(1, -1)
    weighted = per_elem * mw
    scalar_loss = weighted.sum() / mw.sum().clamp(min=1e-6)

    raw_mw = mask * weight
    per_label = ((per_elem * raw_mw).sum(dim=0) / raw_mw.sum(dim=0).clamp(min=1e-6)).detach()
    return scalar_loss, per_label


def asymmetric_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    gamma_neg: float = 2.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric Focal Loss (ASL) adapted for soft/smoothed targets, masks, and sample weights.

    - Easy negatives with `p < clip` are shifted to 0 probability -> zero gradient noise.
    - Hard negatives are focal-weighted by `(p_shifted)^gamma_neg`.
    - Positives keep full gradient (`gamma_pos=0.0`) and optional `pos_weight` scaling.
    """
    logits_f = logits.float()
    targets_f = targets.float()
    probs = torch.sigmoid(logits_f)

    # Asymmetric probability shifting for negative branch
    probs_neg = (probs - clip).clamp(min=0.0) if clip > 0.0 else probs

    # Soft-target cross-entropy terms (numerically stable log)
    log_p = torch.log(probs.clamp(min=1e-6))
    log_1_minus_p = torch.log((1.0 - probs_neg).clamp(min=1e-6))

    pos_term = -targets_f * log_p
    # Only apply pos_weight if gamma_neg == 0; stacking pos_weight + ASL gamma_neg>0 double-counts imbalance
    if pos_weight is not None and gamma_neg == 0.0:
        pos_term = pos_term * pos_weight.view(1, -1)
    if gamma_pos > 0.0:
        pos_mod = ((1.0 - probs).clamp(min=0.0) ** gamma_pos).detach()
        pos_term = pos_term * pos_mod

    neg_term = -(1.0 - targets_f) * log_1_minus_p
    if gamma_neg > 0.0:
        neg_mod = (probs_neg**gamma_neg).detach()
        neg_term = neg_term * neg_mod

    per_elem = pos_term + neg_term

    mw = mask * weight
    if class_weights is not None:
        mw = mw * class_weights.view(1, -1)

    scalar_loss = (per_elem * mw).sum() / mw.sum().clamp(min=1e-6)
    raw_mw = mask * weight
    per_label = ((per_elem * raw_mw).sum(dim=0) / raw_mw.sum(dim=0).clamp(min=1e-6)).detach()
    return scalar_loss, per_label


def focal_tversky_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 0.75,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Batch-level masked Focal Tversky Loss over the 12 findings.

    With `beta > alpha` (0.7 vs 0.3), False Negatives are penalized more heavily than
    False Positives. Classes with zero positive targets in the current micro-batch are
    excluded from the average to prevent noisy gradients on rare classes (`Fracture`).
    """
    probs = torch.sigmoid(logits.float())
    # Crisp positive indicator (handles smoothed weak targets like 0.90 / 0.02 cleanly)
    y_pos = (targets.float() >= 0.5).float()
    mw = (mask * weight).float()

    tp = (mw * probs * y_pos).sum(dim=0)
    fp = (mw * probs * (1.0 - y_pos)).sum(dim=0)
    fn = (mw * (1.0 - probs) * y_pos).sum(dim=0)

    # Only compute Tversky on classes that actually have >=1 supervised positive in this batch
    has_pos = (mw * y_pos).sum(dim=0) > 1e-6
    if not has_pos.any():
        return logits.new_tensor(0.0, dtype=torch.float32)

    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    ftl_per_class = (1.0 - tversky).clamp(min=1e-6) ** gamma

    active_ftl = ftl_per_class[has_pos]
    if class_weights is not None:
        cw = class_weights[has_pos]
        return (active_ftl * cw).sum() / cw.sum().clamp(min=1e-6)
    return active_ftl.mean()


def masked_aux_bce(
    aux_logit: torch.Tensor,
    targets: torch.Tensor,
    label_mask: torch.Tensor,
) -> torch.Tensor:
    """Soft auxiliary loss predicting whether a study has ANY known positive finding."""
    any_pos = ((targets >= 0.5).float() * label_mask).max(dim=1).values
    any_mask = label_mask.max(dim=1).values
    per = F.binary_cross_entropy_with_logits(aux_logit, any_pos, reduction="none")
    return (per * any_mask).sum() / any_mask.sum().clamp(min=1e-6)


class QueuedInfoNCELoss(nn.Module):
    """Bidirectional InfoNCE with a FIFO negative queue (solves small-batch contrastive collapse)."""

    def __init__(self, proj_dim: int, queue_size: int = 128, temperature: float = 0.07) -> None:
        super().__init__()
        self.queue_size = queue_size
        self.temperature = temperature
        self.register_buffer("img_queue", F.normalize(torch.randn(queue_size, proj_dim), dim=-1))
        self.register_buffer("txt_queue", F.normalize(torch.randn(queue_size, proj_dim), dim=-1))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _enqueue(self, img_z: torch.Tensor, txt_z: torch.Tensor) -> None:
        n = img_z.shape[0]
        ptr = int(self.queue_ptr.item())
        for i in range(n):
            self.img_queue[ptr] = img_z[i]
            self.txt_queue[ptr] = txt_z[i]
            ptr = (ptr + 1) % self.queue_size
        self.queue_ptr[0] = ptr
        self.queue_filled[0] = min(self.queue_size, int(self.queue_filled.item()) + n)

    def forward(
        self,
        img_proj: torch.Tensor,
        txt_proj: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if valid_mask.sum() < 1:
            return img_proj.new_tensor(0.0)

        img_z = F.normalize(img_proj[valid_mask].float(), dim=-1)
        txt_z = F.normalize(txt_proj[valid_mask].float(), dim=-1)
        n = img_z.shape[0]

        filled = int(self.queue_filled.item())
        if filled > 0:
            all_txt = torch.cat([txt_z, self.txt_queue[:filled].detach()], dim=0)
            all_img = torch.cat([img_z, self.img_queue[:filled].detach()], dim=0)
        else:
            if n < 2:
                self._enqueue(img_z.detach(), txt_z.detach())
                return img_proj.new_tensor(0.0)
            all_txt, all_img = txt_z, img_z

        labels = torch.arange(n, device=img_z.device)
        loss_i2t = F.cross_entropy((img_z @ all_txt.T) / self.temperature, labels)
        loss_t2i = F.cross_entropy((txt_z @ all_img.T) / self.temperature, labels)

        self._enqueue(img_z.detach(), txt_z.detach())
        return 0.5 * (loss_i2t + loss_t2i)


class CompositeLoss(nn.Module):
    """Combines ASL-BCE + Focal Tversky + per-label loss weights + aux BCE + optional InfoNCE."""

    def __init__(
        self,
        cfg: CFG,
        pos_weight: torch.Tensor | None = None,
        proj_dim: int = 256,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

        # Normalize per-label loss weights to mean 1.0 so total loss scale stays consistent
        cw_dict = getattr(cfg, "CLASS_LOSS_WEIGHTS", None)
        if isinstance(cw_dict, dict) and len(cw_dict) == len(cfg.LABEL_COLS):
            cw = torch.tensor([float(cw_dict[lbl]) for lbl in cfg.LABEL_COLS], dtype=torch.float32)
            cw = cw / cw.mean().clamp(min=1e-6)
            self.register_buffer("class_weights", cw)
        else:
            self.class_weights = None

        self.contrastive = (
            QueuedInfoNCELoss(proj_dim=proj_dim, queue_size=cfg.CONTRASTIVE_QUEUE_SIZE)
            if cfg.USE_CONTRASTIVE
            else None
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        text_proj: torch.Tensor | None = None,
        shared_text_logits: torch.Tensor | None = None,
        tversky_scale: float = 1.0,
        contra_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        loss_mode = getattr(self.cfg, "LOSS_MODE", "bce_tversky")
        tversky_w = float(getattr(self.cfg, "TVERSKY_WEIGHT", 0.15)) * float(tversky_scale)

        if loss_mode == "asl_tversky":
            bce, per_label = asymmetric_focal_bce(
                outputs["logits"],
                batch["targets"],
                batch["label_mask"],
                batch["label_weight"],
                pos_weight=None,
                class_weights=self.class_weights,
                gamma_neg=getattr(self.cfg, "ASL_GAMMA_NEG", 1.5),
                gamma_pos=getattr(self.cfg, "ASL_GAMMA_POS", 0.0),
                clip=getattr(self.cfg, "ASL_CLIP", 0.05),
            )
            if tversky_w > 0.0:
                tversky = focal_tversky_loss(
                    outputs["logits"],
                    batch["targets"],
                    batch["label_mask"],
                    batch["label_weight"],
                    class_weights=self.class_weights,
                    alpha=getattr(self.cfg, "TVERSKY_ALPHA", 0.45),
                    beta=getattr(self.cfg, "TVERSKY_BETA", 0.55),
                    gamma=getattr(self.cfg, "TVERSKY_GAMMA", 0.75),
                )
                total = bce + tversky_w * tversky
                tversky_val = float(tversky.item())
            else:
                total = bce
                tversky_val = 0.0
        elif loss_mode == "bce_tversky":
            bce, per_label = masked_weighted_bce(
                outputs["logits"],
                batch["targets"],
                batch["label_mask"],
                batch["label_weight"],
                pos_weight=self.pos_weight,
                class_weights=self.class_weights,
            )
            if tversky_w > 0.0:
                tversky = focal_tversky_loss(
                    outputs["logits"],
                    batch["targets"],
                    batch["label_mask"],
                    batch["label_weight"],
                    class_weights=self.class_weights,
                    alpha=getattr(self.cfg, "TVERSKY_ALPHA", 0.45),
                    beta=getattr(self.cfg, "TVERSKY_BETA", 0.55),
                    gamma=getattr(self.cfg, "TVERSKY_GAMMA", 0.75),
                )
                total = bce + tversky_w * tversky
                tversky_val = float(tversky.item())
            else:
                total = bce
                tversky_val = 0.0
        else:
            bce, per_label = masked_weighted_bce(
                outputs["logits"],
                batch["targets"],
                batch["label_mask"],
                batch["label_weight"],
                pos_weight=self.pos_weight,
                class_weights=self.class_weights,
            )
            total = bce
            tversky_val = 0.0

        aux = masked_aux_bce(outputs["aux_logit"], batch["targets"], batch["label_mask"])
        total = total + self.cfg.AUX_WEIGHT * aux

        contra_val = 0.0
        eff_contra_w = float(self.cfg.CONTRASTIVE_WEIGHT) * float(contra_scale)
        if (
            self.contrastive is not None
            and eff_contra_w > 0.0
            and text_proj is not None
            and "img_proj" in outputs
        ):
            valid = batch["has_text"]
            contra = self.contrastive(outputs["img_proj"], text_proj, valid)
            total = total + eff_contra_w * contra
            contra_val = float(contra.item())

        # GreenRFM Principle U+T: shared unnormalized diagnostic classifier on img_proj & text_proj
        greenrfm_img_val = 0.0
        greenrfm_txt_val = 0.0
        g_img_w = float(getattr(self.cfg, "GREENRFM_SHARED_WEIGHT", 0.20))
        g_txt_w = float(getattr(self.cfg, "GREENRFM_TEXT_WEIGHT", 0.20))
        if "shared_img_logits" in outputs and g_img_w > 0.0:
            g_img_loss, _ = masked_weighted_bce(
                outputs["shared_img_logits"],
                batch["targets"],
                batch["label_mask"],
                batch["label_weight"],
                pos_weight=self.pos_weight,
                class_weights=self.class_weights,
            )
            total = total + g_img_w * g_img_loss
            greenrfm_img_val = float(g_img_loss.item())

        if shared_text_logits is not None and g_txt_w > 0.0 and "has_text" in batch:
            txt_mask = batch["label_mask"] * batch["has_text"].float().unsqueeze(-1)
            if txt_mask.sum() > 0:
                g_txt_loss, _ = masked_weighted_bce(
                    shared_text_logits,
                    batch["targets"],
                    txt_mask,
                    batch["label_weight"],
                    pos_weight=self.pos_weight,
                    class_weights=self.class_weights,
                )
                total = total + g_txt_w * g_txt_loss
                greenrfm_txt_val = float(g_txt_loss.item())

        parts = {
            "total": float(total.item()),
            "bce": float(bce.item()),
            "tversky": tversky_val,
            "aux": float(aux.item()),
            "contrastive": contra_val,
            "greenrfm_img": greenrfm_img_val,
            "greenrfm_text": greenrfm_txt_val,
        }
        return total, parts, per_label
