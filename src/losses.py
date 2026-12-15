"""Loss functions for v2 RSNA Knee MRI training.

Includes:
1. `masked_weighted_bce`: calibrated `pos_weight` BCE normalized by `sum(mask * weight)`
   so gold labels (`weight=1.0`), down-weighted weak labels (`0.25 * conf`), and
   masked uncertain labels (`mask=0`) combine cleanly.
2. `masked_aux_bce`: soft "any positive finding" auxiliary regularizer.
3. `QueuedInfoNCELoss`: MoCo-style FIFO embedding queue (default 256 negatives) so
   image-report contrastive alignment works even with small micro-batches (`B=4`).
   Completely inactive when `CFG.USE_CONTRASTIVE = False`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CFG


def masked_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar masked weighted BCE and detached per-label loss breakdown `(12,)`."""
    per_elem = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    mw = mask * weight
    weighted = per_elem * mw
    scalar_loss = weighted.sum() / mw.sum().clamp(min=1e-6)

    per_label = (weighted.sum(dim=0) / mw.sum(dim=0).clamp(min=1e-6)).detach()
    return scalar_loss, per_label


def masked_aux_bce(
    aux_logit: torch.Tensor,
    targets: torch.Tensor,
    label_mask: torch.Tensor,
) -> torch.Tensor:
    """Soft auxiliary loss predicting whether a study has ANY known positive finding."""
    # Use threshold >= 0.5 so smoothed weak positives (0.90) still count as positive
    any_pos = ((targets >= 0.5).float() * label_mask).max(dim=1).values
    any_mask = label_mask.max(dim=1).values
    per = F.binary_cross_entropy_with_logits(aux_logit, any_pos, reduction="none")
    return (per * any_mask).sum() / any_mask.sum().clamp(min=1e-6)


class QueuedInfoNCELoss(nn.Module):
    """Bidirectional InfoNCE with a FIFO negative queue (solves small-batch contrastive collapse)."""

    def __init__(self, proj_dim: int, queue_size: int = 256, temperature: float = 0.07) -> None:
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
    """Combines calibrated multi-label BCE, soft aux BCE, and optional queued InfoNCE."""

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
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        bce, per_label = masked_weighted_bce(
            outputs["logits"],
            batch["targets"],
            batch["label_mask"],
            batch["label_weight"],
            pos_weight=self.pos_weight,
        )
        aux = masked_aux_bce(outputs["aux_logit"], batch["targets"], batch["label_mask"])
        total = bce + self.cfg.AUX_WEIGHT * aux

        contra_val = 0.0
        if self.contrastive is not None and text_proj is not None and "img_proj" in outputs:
            valid = batch["has_text"]
            contra = self.contrastive(outputs["img_proj"], text_proj, valid)
            total = total + self.cfg.CONTRASTIVE_WEIGHT * contra
            contra_val = float(contra.item())

        parts = {
            "total": float(total.item()),
            "bce": float(bce.item()),
            "aux": float(aux.item()),
            "contrastive": contra_val,
        }
        return total, parts, per_label
