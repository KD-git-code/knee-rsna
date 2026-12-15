"""v2 Knee MRI Architecture: Frozen 2D Backbone + LoRA + BiGRU + 12-Query Cross-Attention.

Architectural upgrades over v1:
1. Masked Backbone Forward (`encode_valid_slots`):
   Only runs the 2D backbone on *present* slots (`slot_mask == 1`), skipping zero-filled
   missing slots (e.g. `Axial_std` is absent in ~81% of studies) for ~18% free speedup
   and VRAM savings.
2. Through-Plane Sequence Modeling (`BiGRU` + learned slice positional embeddings):
   Captures 3D anatomical continuity across the `K=12` ordered slices per slot and lets
   the model distinguish medial vs. lateral slice positions.
3. Slot Identity + 12-Query Per-Label Cross-Attention (ML-Decoder / C-Tran style):
   Adds learned 6-slot embeddings, flattens to `6 * K = 72` tokens, and lets **12 learned
   label queries** cross-attend directly to all valid `(slot, slice)` tokens. Eliminates
   v1's single-vector bottleneck and outputs interpretable `(B, 12, 6, K)` attention maps.
4. Toggled Contrastive Branch (`CFG.USE_CONTRASTIVE`):
   When enabled, adds projection heads and a MoCo-style FIFO embedding queue so InfoNCE
   has 256+ negatives even at small micro-batch sizes. Zero overhead when disabled.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CFG


# ---------------------------------------------------------------------------
# 1. Custom Lightweight LoRA (No `peft` Dependency)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Frozen `nn.Linear` wrapped with a trainable low-rank residual adapter."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * (1.0 / max(1, in_f) ** 0.5))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))
        self.scaling = alpha / float(r)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * (self.dropout(x) @ self.lora_A.T @ self.lora_B.T)


def inject_lora(
    module: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.1,
    target_substrings: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2", "pwconv1", "pwconv2"),
    _wrapped: list[str] | None = None,
) -> tuple[nn.Module, list[str]]:
    """Recursively wrap matching `nn.Linear` layers with `LoRALinear` (works on ViT & ConvNeXt)."""
    if _wrapped is None:
        _wrapped = []
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and any(t in name for t in target_substrings):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            _wrapped.append(name)
        else:
            inject_lora(child, r=r, alpha=alpha, dropout=dropout, target_substrings=target_substrings, _wrapped=_wrapped)
    return module, _wrapped


# ---------------------------------------------------------------------------
# 2. Per-Label Query Cross-Attention Block
# ---------------------------------------------------------------------------

class LabelCrossAttentionBlock(nn.Module):
    """One Transformer-decoder cross-attention layer: 12 label queries -> 72 (slot, slice) tokens."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attend `queries (B, L, D)` over `tokens (B, N, D)`.

        `key_padding_mask`: `(B, N)` bool tensor where `True` = ignore/missing token.
        Returns updated queries `(B, L, D)` and attention weights `(B, L, N)`.
        """
        q = self.norm_q(queries)
        kv = self.norm_kv(tokens)
        attn_out, attn_weights = self.cross_attn(
            q, kv, kv,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        queries = queries + self.drop1(attn_out)
        queries = queries + self.ffn(self.norm_ffn(queries))
        return queries, attn_weights


# ---------------------------------------------------------------------------
# 3. Main v2 Knee MRI Model
# ---------------------------------------------------------------------------

class KneeMRIModelV2(nn.Module):
    """DINOv3/ConvNeXt + LoRA -> BiGRU across slices -> 12-Query Cross-Attention."""

    def __init__(self, backbone: nn.Module, embed_dim: int, cfg: CFG) -> None:
        super().__init__()
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.n_slots = len(cfg.CANONICAL_SLOTS)
        self.k_slices = cfg.K_SLICES
        self.n_labels = len(cfg.LABEL_COLS)
        self.use_contrastive = cfg.USE_CONTRASTIVE

        # Learned positional (slice depth) and anatomical-slot embeddings
        self.slice_pos_embed = nn.Parameter(torch.randn(1, 1, self.k_slices, embed_dim) * 0.02)
        self.slot_embed = nn.Parameter(torch.randn(1, self.n_slots, 1, embed_dim) * 0.02)

        # Through-plane 3D sequence encoder across the K ordered slices within each slot
        self.slice_gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=embed_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.gru_norm = nn.LayerNorm(embed_dim)
        self.gru_drop = nn.Dropout(cfg.BIGRU_DROPOUT)

        # 12 learned label queries (one per RSNA finding) + cross-attention over all 6*K tokens
        self.label_queries = nn.Parameter(torch.randn(1, self.n_labels, embed_dim) * 0.02)
        self.label_cross_attn = LabelCrossAttentionBlock(
            embed_dim=embed_dim,
            num_heads=cfg.NUM_ATTN_HEADS,
            dropout=cfg.HEAD_DROPOUT,
        )

        # Independent linear classifier per finding: (L, D) weight + (L,) bias
        self.head_norm = nn.LayerNorm(embed_dim)
        self.head_drop = nn.Dropout(cfg.HEAD_DROPOUT)
        self.head_weight = nn.Parameter(torch.randn(self.n_labels, embed_dim) * 0.02)
        self.head_bias = nn.Parameter(torch.zeros(self.n_labels))

        # Soft auxiliary "any abnormal finding" head (regularizes shared representation)
        self.aux_any_abnormal = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(cfg.HEAD_DROPOUT),
            nn.Linear(embed_dim, 1),
        )

        # Optional contrastive projection heads (only instantiated when toggled ON)
        if self.use_contrastive:
            proj_dim = min(256, embed_dim)
            self.img_proj = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, proj_dim),
            )
            self.text_proj = nn.Sequential(
                nn.LayerNorm(cfg.TEXT_EMBED_DIM),
                nn.Linear(cfg.TEXT_EMBED_DIM, proj_dim),
            )
        else:
            self.img_proj = None
            self.text_proj = None

    def encode_valid_slots(self, images: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        """Run the 2D backbone ONLY on present slots (`slot_mask > 0.5`) to save ~18% compute/VRAM.

        images:    (B, S, K, 3, H, W)
        slot_mask: (B, S)
        returns:   (B, S, K, D) with zeros in missing slots
        """
        B, S, K, C, H, W = images.shape
        valid_flat = (slot_mask > 0.5).reshape(B * S)

        if valid_flat.all():
            feats = self.backbone(images.reshape(B * S * K, C, H, W))
            return feats.reshape(B, S, K, self.embed_dim)

        if not valid_flat.any():
            return torch.zeros((B, S, K, self.embed_dim), device=images.device, dtype=images.dtype)

        valid_imgs = images.reshape(B * S, K, C, H, W)[valid_flat]  # (N_valid, K, C, H, W)
        n_valid = valid_imgs.shape[0]
        valid_feats = self.backbone(valid_imgs.reshape(n_valid * K, C, H, W)).reshape(n_valid, K, self.embed_dim)

        out = torch.zeros((B * S, K, self.embed_dim), device=images.device, dtype=valid_feats.dtype)
        out[valid_flat] = valid_feats
        return out.reshape(B, S, K, self.embed_dim)

    def _apply_slot_dropout(self, slot_mask: torch.Tensor, slot_dropout_p: float) -> torch.Tensor:
        """Randomly drop present slots during training while guaranteeing >=1 slot survives."""
        if not self.training or slot_dropout_p <= 0.0:
            return slot_mask
        drop = (torch.rand_like(slot_mask) < slot_dropout_p).to(slot_mask.dtype)
        eff = slot_mask * (1.0 - drop)
        # Never drop every present slot for a study
        return torch.where(eff.sum(dim=1, keepdim=True) == 0, slot_mask, eff)

    def forward(
        self,
        images: torch.Tensor,
        slot_mask: torch.Tensor,
        slot_dropout_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning logits, aux_logit, attention map `(B, 12, 6, K)`, and study_embed."""
        B, S, K = images.shape[:3]

        # 1. Masked 2D backbone feature extraction -> (B, S, K, D)
        slice_feats = self.encode_valid_slots(images, slot_mask)

        # 2. Through-plane BiGRU context per slot (with residual + slice positional embedding)
        x = slice_feats + self.slice_pos_embed[:, :, :K, :]
        x_flat = x.reshape(B * S, K, self.embed_dim)
        # BiGRU runs cleanly in fp32/fp16; keep residual connection for stable gradient flow
        gru_out, _ = self.slice_gru(x_flat)
        x = self.gru_norm(x + self.gru_drop(gru_out.reshape(B, S, K, self.embed_dim)))

        # 3. Add anatomical slot embeddings & flatten to (B, S*K, D) tokens
        x = x + self.slot_embed[:, :S, :, :]
        tokens = x.reshape(B, S * K, self.embed_dim)

        # 4. Build token-level padding mask (True = missing/dropped slot -> ignored by attention)
        eff_slot_mask = self._apply_slot_dropout(slot_mask, slot_dropout_p)
        token_valid = eff_slot_mask.unsqueeze(-1).expand(B, S, K).reshape(B, S * K) > 0.5
        key_padding_mask = ~token_valid  # (B, S*K)

        # 5. Per-label query cross-attention: 12 queries attend to all 72 (slot, slice) tokens
        queries = self.label_queries.expand(B, -1, -1)
        label_feats, attn_weights = self.label_cross_attn(
            queries, tokens, key_padding_mask=key_padding_mask
        )

        # 6. Independent per-label logits: einsum("bld,ld->bl")
        lf = self.head_drop(self.head_norm(label_feats))
        logits = torch.einsum("bld,ld->bl", lf, self.head_weight) + self.head_bias

        # 7. Masked mean-pooled study embedding (for soft aux head + optional contrastive branch)
        valid_f = token_valid.unsqueeze(-1).to(tokens.dtype)
        study_embed = (tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        aux_logit = self.aux_any_abnormal(study_embed).squeeze(-1)

        out: dict[str, torch.Tensor] = {
            "logits": logits,                                   # (B, 12)
            "aux_logit": aux_logit,                             # (B,)
            "attn_weights": attn_weights.reshape(B, self.n_labels, S, K),  # (B, 12, 6, K)
            "study_embed": study_embed,                         # (B, D)
        }
        if self.use_contrastive and self.img_proj is not None:
            out["img_proj"] = self.img_proj(study_embed)
        return out


# ---------------------------------------------------------------------------
# 4. Single Model-Construction Entry Point (Prevents Stale-Backbone Bugs)
# ---------------------------------------------------------------------------

def build_model(
    cfg: CFG,
    device: torch.device | str,
    pretrained: bool = True,
) -> tuple[KneeMRIModelV2, int]:
    """Construct `KneeMRIModelV2` with frozen backbone + verified LoRA adapters.

    Always use `build_model(cfg, device)` — never instantiate `KneeMRIModelV2` directly.
    Pass `pretrained=False` during offline Stage 3 inference before loading a checkpoint.
    """
    backbone = timm.create_model(cfg.BACKBONE_NAME, pretrained=pretrained, num_classes=0)
    embed_dim = int(backbone.num_features)

    for p in backbone.parameters():
        p.requires_grad = False

    backbone, wrapped_names = inject_lora(
        backbone,
        r=cfg.LORA_R,
        alpha=cfg.LORA_ALPHA,
        dropout=cfg.LORA_DROPOUT,
    )
    assert len(wrapped_names) > 0, f"inject_lora wrapped 0 layers on {cfg.BACKBONE_NAME}"

    if hasattr(backbone, "set_grad_checkpointing"):
        backbone.set_grad_checkpointing(enable=cfg.GRAD_CHECKPOINTING)

    model = KneeMRIModelV2(backbone=backbone, embed_dim=embed_dim, cfg=cfg).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_trainable = sum(
        p.numel() for n, p in model.backbone.named_parameters() if "lora" in n and p.requires_grad
    )
    assert lora_trainable > 0, "Zero LoRA parameters are trainable!"

    print(
        f"[build_model] {cfg.BACKBONE_NAME} | embed_dim={embed_dim} | "
        f"trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.2f}%) | "
        f"LoRA={lora_trainable:,} ({len(wrapped_names)} layers) | "
        f"contrastive={cfg.USE_CONTRASTIVE}"
    )
    return model, embed_dim
