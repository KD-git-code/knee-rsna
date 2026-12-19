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
# 2. Inception-Style Multi-ROI Spatial Pooling (Global + Joint + Lesion ROI)
# ---------------------------------------------------------------------------

class MultiROISpatialPool(nn.Module):
    """Parallel Inception-style ROI pooling over a 2D spatial feature map `(N, D, H, W)`.

    Three complementary spatial branches on the *same* backbone feature map (~0% extra backbone cost):
      1. Global ROI:        full-slice average pool (catches Effusion, Baker's, shaft Fractures)
      2. Central Joint ROI: middle ~57% box (zooms into ACL, MCL, Menisci, OA cartilage)
      3. Lesion ROI:        learned 1x1-conv spatial attention softmax (locks onto focal tears/edema)
    Fuses all 3 branches back to `D` with a residual connection from the global feature.
    """

    def __init__(self, embed_dim: int, center_frac: float = 0.57, dropout: float = 0.1) -> None:
        super().__init__()
        self.center_frac = center_frac
        self.lesion_attn = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 4, 1, kernel_size=1),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(embed_dim * 3),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        """Pool `(N, D, H, W)` -> `(N, D)` combining Global, Central-Joint, and Lesion ROIs."""
        N, D, H, W = feat_map.shape

        # Branch 1: Global ROI (full slice)
        global_roi = feat_map.mean(dim=(2, 3))  # (N, D)

        # Branch 2: Central Joint ROI (inner box around tibiofemoral/patellofemoral joint)
        ch = max(1, int(round(H * self.center_frac)))
        cw = max(1, int(round(W * self.center_frac)))
        h0 = (H - ch) // 2
        w0 = (W - cw) // 2
        joint_roi = feat_map[:, :, h0 : h0 + ch, w0 : w0 + cw].mean(dim=(2, 3))  # (N, D)

        # Branch 3: Learnable Lesion ROI (soft spatial attention over all H*W locations)
        attn_logits = self.lesion_attn(feat_map).reshape(N, 1, H * W)
        attn_weights = F.softmax(attn_logits, dim=-1)
        lesion_roi = (feat_map.reshape(N, D, H * W) * attn_weights).sum(dim=-1)  # (N, D)

        fused = self.fuse(torch.cat([global_roi, joint_roi, lesion_roi], dim=-1))
        return self.out_norm(global_roi + fused)


# ---------------------------------------------------------------------------
# 3. Per-Label Query Self-Attention + Cross-Attention Block
# ---------------------------------------------------------------------------

class LabelCrossAttentionBlock(nn.Module):
    """Transformer-decoder layer: optional 12-query self-attention -> cross-attention to 72 tokens -> FFN."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.2,
        use_self_attn: bool = True,
    ) -> None:
        super().__init__()
        self.use_self_attn = use_self_attn
        if use_self_attn:
            self.norm_sa = nn.LayerNorm(embed_dim)
            self.self_attn = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.drop_sa = nn.Dropout(dropout)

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
        if self.use_self_attn:
            q_sa = self.norm_sa(queries)
            sa_out, _ = self.self_attn(q_sa, q_sa, q_sa, need_weights=False)
            queries = queries + self.drop_sa(sa_out)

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


class ClasswiseDropout(nn.Module):
    """Applies a distinct Bernoulli dropout rate `p_c` to each of the 12 finding tokens `(B, L, D)`."""

    def __init__(self, drop_rates: list[float]) -> None:
        super().__init__()
        self.drop_rates = [float(p) for p in drop_rates]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        # Apply per-class dropout cleanly across the L=12 label dimension
        cols = [
            F.dropout(x[:, i, :], p=p, training=True) if p > 0.0 else x[:, i, :]
            for i, p in enumerate(self.drop_rates)
        ]
        return torch.stack(cols, dim=1)


# ---------------------------------------------------------------------------
# 4. Main v2 Knee MRI Model
# ---------------------------------------------------------------------------

class KneeMRIModelV2(nn.Module):
    """Backbone (DINOv3+LoRA or Full CNN) -> Bottleneck -> (opt BiGRU) -> 12-Query Cross-Attention."""

    def __init__(self, backbone: nn.Module, embed_dim: int, cfg: CFG) -> None:
        super().__init__()
        self.backbone = backbone
        self.raw_embed_dim = embed_dim
        self.n_slots = len(cfg.CANONICAL_SLOTS)
        self.k_slices = cfg.K_SLICES
        self.n_labels = len(cfg.LABEL_COLS)
        self.use_contrastive = cfg.USE_CONTRASTIVE
        self.use_multi_roi = getattr(cfg, "USE_MULTI_ROI", False)
        self.use_bigru = getattr(cfg, "USE_BIGRU", False)
        self.use_dual_scale = getattr(cfg, "USE_DUAL_SCALE", False)
        self.scale_dropout_p = float(getattr(cfg, "SCALE_DROPOUT_P", 0.15))

        # Bottleneck projection (`PROJ_DIM = 256` keeps head <1M params across DINOv3/ConvNeXt/ResNet50d)
        proj_dim_cfg = getattr(cfg, "PROJ_DIM", None)
        if proj_dim_cfg is not None and int(proj_dim_cfg) > 0:
            self.embed_dim = int(proj_dim_cfg)
            self.feat_proj: nn.Module = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Dropout(cfg.BIGRU_DROPOUT),
            )
        else:
            self.embed_dim = embed_dim
            self.feat_proj = nn.Identity()

        # Optional legacy Multi-ROI pooling (kept only for backward compatibility; disabled in v3)
        self.multi_roi_pool = (
            MultiROISpatialPool(embed_dim=embed_dim, dropout=cfg.BIGRU_DROPOUT)
            if self.use_multi_roi
            else None
        )

        # Learned positional (slice depth), anatomical-slot, and optional dual-scale embeddings
        self.slice_pos_embed = nn.Parameter(torch.randn(1, 1, self.k_slices, self.embed_dim) * 0.02)
        self.slot_embed = nn.Parameter(torch.randn(1, self.n_slots, 1, self.embed_dim) * 0.02)
        self.scale_embed = (
            nn.Parameter(torch.randn(1, 2, 1, 1, self.embed_dim) * 0.02)
            if self.use_dual_scale
            else None
        )

        # Optional BiGRU (disabled by default in v3 to prevent slice smearing and reduce head bloat)
        if self.use_bigru:
            self.slice_gru: nn.Module | None = nn.GRU(
                input_size=self.embed_dim,
                hidden_size=self.embed_dim // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.gru_norm: nn.Module | None = nn.LayerNorm(self.embed_dim)
            self.gru_drop: nn.Module | None = nn.Dropout(cfg.BIGRU_DROPOUT)
        else:
            self.slice_gru = None
            self.gru_norm = None
            self.gru_drop = None

        # 12 learned label queries (one per RSNA finding) + cross-attention over all 6*K tokens
        self.label_queries = nn.Parameter(torch.randn(1, self.n_labels, self.embed_dim) * 0.02)
        self.label_cross_attn = LabelCrossAttentionBlock(
            embed_dim=self.embed_dim,
            num_heads=cfg.NUM_ATTN_HEADS,
            dropout=cfg.HEAD_DROPOUT,
            use_self_attn=getattr(cfg, "USE_QUERY_SELF_ATTN", False),
        )

        # Independent linear classifier per finding: (L, D) weight + (L,) bias
        self.head_norm = nn.LayerNorm(self.embed_dim)
        class_drop_cfg = getattr(cfg, "CLASS_HEAD_DROPOUT", None)
        if isinstance(class_drop_cfg, dict) and len(class_drop_cfg) == self.n_labels:
            drop_list = [float(class_drop_cfg[lbl]) for lbl in cfg.LABEL_COLS]
            self.head_drop: nn.Module = ClasswiseDropout(drop_list)
        else:
            self.head_drop = nn.Dropout(cfg.HEAD_DROPOUT)
        self.head_weight = nn.Parameter(torch.randn(self.n_labels, self.embed_dim) * 0.02)
        self.head_bias = nn.Parameter(torch.zeros(self.n_labels))

        # Soft auxiliary "any abnormal finding" head (regularizes shared representation)
        self.aux_any_abnormal = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(cfg.HEAD_DROPOUT),
            nn.Linear(self.embed_dim, 1),
        )

        # Optional contrastive projection heads (only instantiated when toggled ON)
        if self.use_contrastive:
            contra_dim = min(256, self.embed_dim)
            self.img_proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, contra_dim),
            )
            self.text_proj = nn.Sequential(
                nn.LayerNorm(cfg.TEXT_EMBED_DIM),
                nn.Linear(cfg.TEXT_EMBED_DIM, contra_dim),
            )
        else:
            self.img_proj = None
            self.text_proj = None

    def _extract_slice_vectors(self, flat_imgs: torch.Tensor) -> torch.Tensor:
        """Run backbone on `(N, 3, H, W)` -> `(N, D)`, optionally via Multi-ROI spatial pooling."""
        if not self.use_multi_roi or self.multi_roi_pool is None:
            return self.backbone(flat_imgs)

        feats = self.backbone.forward_features(flat_imgs)
        if feats.ndim == 4:
            # CNN feature map: (N, D, H_p, W_p)
            return self.multi_roi_pool(feats)

        # ViT / DINOv3 sequence: (N, num_prefix + H_p*W_p, D) -> strip prefix tokens -> (N, D, H_p, W_p)
        n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
        patch_tokens = feats[:, n_prefix:, :]
        N, num_patches, D = patch_tokens.shape
        grid = int(round(num_patches ** 0.5))
        if grid * grid != num_patches:
            # Fallback if a non-square patch grid is encountered
            return self.backbone.forward_head(feats, pre_logits=True)
        feat_map = patch_tokens.transpose(1, 2).reshape(N, D, grid, grid)
        return self.multi_roi_pool(feat_map)

    def encode_valid_slots(self, images: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        """Run the 2D backbone ONLY on present slots (`slot_mask > 0.5`) to save ~18% compute/VRAM.

        images:    (B, S, K, 3, H, W)
        slot_mask: (B, S)
        returns:   (B, S, K, D) with zeros in missing slots
        """
        B, S, K, C, H, W = images.shape
        valid_flat = (slot_mask > 0.5).reshape(B * S)

        if valid_flat.all():
            feats = self._extract_slice_vectors(images.reshape(B * S * K, C, H, W))
            return self.feat_proj(feats).reshape(B, S, K, self.embed_dim)

        if not valid_flat.any():
            return torch.zeros((B, S, K, self.embed_dim), device=images.device, dtype=images.dtype)

        valid_imgs = images.reshape(B * S, K, C, H, W)[valid_flat]  # (N_valid, K, C, H, W)
        n_valid = valid_imgs.shape[0]
        valid_feats = self.feat_proj(
            self._extract_slice_vectors(valid_imgs.reshape(n_valid * K, C, H, W))
        ).reshape(n_valid, K, self.embed_dim)

        out = torch.zeros((B * S, K, self.embed_dim), device=images.device, dtype=valid_feats.dtype)
        out[valid_flat] = valid_feats
        return out.reshape(B, S, K, self.embed_dim)

    def _apply_slot_dropout(self, slot_mask: torch.Tensor, slot_dropout_p: float) -> torch.Tensor:
        """Apply optional Scale Dropout (dual-scale) + Slot Dropout while guaranteeing >=1 slot survives."""
        if not self.training:
            return slot_mask

        eff = slot_mask
        # Dual-scale guardrail: occasionally drop an entire scale (180mm or 110mm) so neither dominates
        if self.use_dual_scale and self.scale_dropout_p > 0.0 and eff.shape[1] == self.n_slots * 2:
            B = eff.shape[0]
            rand = torch.rand((B, 1), device=eff.device)
            drop_global = (rand < (self.scale_dropout_p * 0.5)).to(eff.dtype)
            drop_roi = ((rand >= (self.scale_dropout_p * 0.5)) & (rand < self.scale_dropout_p)).to(eff.dtype)
            scale_keep = torch.cat(
                [
                    (1.0 - drop_global).expand(B, self.n_slots),
                    (1.0 - drop_roi).expand(B, self.n_slots),
                ],
                dim=1,
            )
            eff_scaled = eff * scale_keep
            eff = torch.where(eff_scaled.sum(dim=1, keepdim=True) == 0, eff, eff_scaled)

        if slot_dropout_p > 0.0:
            drop = (torch.rand_like(eff) < slot_dropout_p).to(eff.dtype)
            eff_slot = eff * (1.0 - drop)
            eff = torch.where(eff_slot.sum(dim=1, keepdim=True) == 0, eff, eff_slot)

        return eff

    def forward(
        self,
        images: torch.Tensor,
        slot_mask: torch.Tensor,
        slot_dropout_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning logits, aux_logit, attention map `(B, 12, 6, K)`, and study_embed."""
        B, S, K = images.shape[:3]

        # 1. Masked 2D backbone feature extraction + bottleneck projection -> (B, S, K, D)
        slice_feats = self.encode_valid_slots(images, slot_mask)

        # 2. Add slice positional embedding (+ optional BiGRU if enabled)
        x = slice_feats + self.slice_pos_embed[:, :, :K, :]
        if self.use_bigru and self.slice_gru is not None and self.gru_norm is not None and self.gru_drop is not None:
            x_flat = x.reshape(B * S, K, self.embed_dim)
            self.slice_gru.flatten_parameters()
            gru_out, _ = self.slice_gru(x_flat)
            x = self.gru_norm(x + self.gru_drop(gru_out.reshape(B, S, K, self.embed_dim)))

        # 3. Add anatomical slot embeddings (+ factorized 180mm vs 110mm scale embeddings if dual-scale)
        if self.use_dual_scale and self.scale_embed is not None and S == self.n_slots * 2:
            # Reshape (B, 2*n_slots, K, D) -> (B, 2, n_slots, K, D) so slot_embed & scale_embed broadcast cleanly
            x_2s = x.reshape(B, 2, self.n_slots, K, self.embed_dim)
            x_2s = x_2s + self.slot_embed.unsqueeze(1) + self.scale_embed
            x = x_2s.reshape(B, S, K, self.embed_dim)
        else:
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
# 4. Single Model-Construction Entry Point (Supports ViT+LoRA & CNN Fine-Tuning)
# ---------------------------------------------------------------------------

_CNN_HINTS = ("convnext", "resnet", "resnext", "seresnext", "densenet", "efficientnet", "regnet")


def _unfreeze_cnn_stages(backbone: nn.Module, unfreeze_stages: int = 2) -> int:
    """Unfreeze the last `unfreeze_stages` stages of a timm CNN (`-1` = unfreeze all)."""
    if unfreeze_stages < 0:
        for p in backbone.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    # ConvNeXt uses `stages` (0..3); ResNet/SEResNeXt uses `layer1..layer4`
    stage_prefixes: list[str] = []
    if hasattr(backbone, "stages"):
        n_stages = len(backbone.stages)
        stage_prefixes = [f"stages.{i}." for i in range(max(0, n_stages - unfreeze_stages), n_stages)]
        stage_prefixes.extend(["norm_pre.", "head."])
    elif hasattr(backbone, "layer4"):
        all_layers = ["layer1.", "layer2.", "layer3.", "layer4."]
        stage_prefixes = all_layers[max(0, 4 - unfreeze_stages) :]
    else:
        # Unknown CNN layout: unfreeze all parameters safely
        for p in backbone.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    for name, p in backbone.named_parameters():
        if any(name.startswith(pref) for pref in stage_prefixes):
            p.requires_grad = True
    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


def build_model(
    cfg: CFG,
    device: torch.device | str,
    pretrained: bool = True,
) -> tuple[KneeMRIModelV2, int]:
    """Construct `KneeMRIModelV2` with ViT+LoRA or CNN stage fine-tuning.

    Always use `build_model(cfg, device)` — never instantiate `KneeMRIModelV2` directly.
    Pass `pretrained=False` during offline inference before loading a checkpoint.
    """
    drop_path = float(getattr(cfg, "DROP_PATH_RATE", 0.0))
    create_kwargs = {"pretrained": pretrained, "num_classes": 0}
    if drop_path > 0.0:
        create_kwargs["drop_path_rate"] = drop_path
    try:
        backbone = timm.create_model(cfg.BACKBONE_NAME, **create_kwargs)
    except TypeError:
        create_kwargs.pop("drop_path_rate", None)
        backbone = timm.create_model(cfg.BACKBONE_NAME, **create_kwargs)
    embed_dim = int(backbone.num_features)

    for p in backbone.parameters():
        p.requires_grad = False

    mode = getattr(cfg, "BACKBONE_MODE", "auto")
    is_cnn = any(h in cfg.BACKBONE_NAME.lower() for h in _CNN_HINTS)
    use_cnn_finetune = (mode == "finetune") or (mode == "auto" and is_cnn)

    if use_cnn_finetune:
        unfreeze_stages = int(getattr(cfg, "CNN_UNFREEZE_STAGES", 2))
        backbone_trainable = _unfreeze_cnn_stages(backbone, unfreeze_stages=unfreeze_stages)
        adapt_desc = f"CNN-finetune(last {unfreeze_stages} stages, {backbone_trainable:,} params)"
    else:
        backbone, wrapped_names = inject_lora(
            backbone,
            r=cfg.LORA_R,
            alpha=cfg.LORA_ALPHA,
            dropout=cfg.LORA_DROPOUT,
        )
        assert len(wrapped_names) > 0, f"inject_lora wrapped 0 layers on {cfg.BACKBONE_NAME}"
        backbone_trainable = sum(
            p.numel() for n, p in backbone.named_parameters() if "lora" in n and p.requires_grad
        )
        assert backbone_trainable > 0, "Zero LoRA parameters are trainable!"
        adapt_desc = f"LoRA={backbone_trainable:,} ({len(wrapped_names)} layers)"

    if hasattr(backbone, "set_grad_checkpointing"):
        backbone.set_grad_checkpointing(enable=cfg.GRAD_CHECKPOINTING)

    model = KneeMRIModelV2(backbone=backbone, embed_dim=embed_dim, cfg=cfg).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(
        f"[build_model] {cfg.BACKBONE_NAME} | raw_dim={embed_dim} -> proj_dim={model.embed_dim} | "
        f"trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.2f}%) | "
        f"{adapt_desc} | dual_scale={model.use_dual_scale} | bigru={model.use_bigru} | "
        f"drop_path={drop_path} | contrastive={cfg.USE_CONTRASTIVE}"
    )
    return model, model.embed_dim
