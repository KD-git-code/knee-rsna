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
import torch.nn.functional as F
from torch import nn

from src.config import CFG

# ---------------------------------------------------------------------------
# 1. Custom Lightweight LoRA (No `peft` Dependency)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Frozen `nn.Linear` wrapped with a trainable low-rank residual adapter."""

    def __init__(
        self, base_linear: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.1
    ) -> None:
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
            inject_lora(
                child,
                r=r,
                alpha=alpha,
                dropout=dropout,
                target_substrings=target_substrings,
                _wrapped=_wrapped,
            )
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
            q,
            kv,
            kv,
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
# 3b. Hierarchical Per-Slot Pooling (Max + Gated Attention) + Concatenated Slot Fusion
# ---------------------------------------------------------------------------


class SlotMaxAttnPool(nn.Module):
    """Pools `K` slices within each slot via parallel Max + Gated-Attention (Ilse et al. 2018).

    Why this beats flat 72-96 token Cross-Attention on CNNs:
      - Max pooling routes sharp, undiluted gradients directly to the 1-2 slices showing a
        focal tear (ACL, menisci, fracture) instead of diluting by 1/72.
      - Gated Attention aggregates diffuse multi-slice findings (Effusion, Synovitis, OA).
      - Pooling *per slot first* prevents high-contrast `Coronal_fs` from stealing softmax
        mass and starving `Sagittal_std` / `Sagittal_fs`.
    """

    def __init__(
        self, in_dim: int, slot_dim: int = 128, attn_hidden: int = 128, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.attn_v = nn.Linear(in_dim, attn_hidden)
        self.attn_u = nn.Linear(in_dim, attn_hidden)
        self.attn_w = nn.Linear(attn_hidden, 1)
        self.fuse = nn.Sequential(
            nn.LayerNorm(in_dim * 2),
            nn.Linear(in_dim * 2, slot_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(slot_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `x: (B, S, K, D)` -> `slot_vecs: (B, S, slot_dim)` and `slice_weights: (B, S, K)`."""
        # Sharp focal evidence: max across K slices per slot
        max_pool = x.max(dim=2).values  # (B, S, D)

        # Diffuse multi-slice evidence: Ilse et al. gated attention across K slices per slot
        a = torch.tanh(self.attn_v(x)) * torch.sigmoid(self.attn_u(x))
        scores = self.attn_w(a).squeeze(-1)  # (B, S, K)
        slice_weights = F.softmax(scores, dim=-1)  # (B, S, K)
        attn_pool = (slice_weights.unsqueeze(-1) * x).sum(dim=2)  # (B, S, D)

        slot_vecs = self.fuse(torch.cat([max_pool, attn_pool], dim=-1))  # (B, S, slot_dim)
        return slot_vecs, slice_weights


class SlotConcatClassifier(nn.Module):
    """Non-competing per-label classification over concatenated `(S, slot_dim)` slot vectors.

    Every present MRI plane (`Sagittal_std`, `Coronal_fs`, etc., at both 180mm and 110mm)
    receives 100% direct gradient flow — no cross-slot softmax competition:
      1. Missing/dropped slots are replaced by learned `missing_slot_embed` tokens.
      2. Each finding applies a non-competing **sigmoid** slot gate (`[0, 1]` per slot,
         so e.g. ACL can simultaneously use `110_Sagittal_std` AND `110_Coronal_fs`).
      3. Concatenated gated slot features feed a compact independent linear classifier per
         finding PLUS a small shared cross-slot context residual for multi-plane interactions.
    """

    def __init__(
        self,
        n_total_slots: int,
        slot_dim: int,
        n_labels: int,
        head_drop: nn.Module,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_total_slots = n_total_slots
        self.slot_dim = slot_dim
        self.n_labels = n_labels
        self.concat_dim = n_total_slots * slot_dim

        # Learned replacement token when an MRI slot is missing or dropped during training
        self.missing_slot_embed = nn.Parameter(torch.randn(1, n_total_slots, slot_dim) * 0.02)

        # Non-competing sigmoid slot gate per finding: (B, S, slot_dim) -> (B, S, L) -> (B, L, S)
        self.slot_gate_proj = nn.Linear(slot_dim, n_labels)
        # Initialize gate bias slightly positive (+0.5 -> sigmoid ~0.62) so all planes start active
        nn.init.zeros_(self.slot_gate_proj.weight)
        nn.init.constant_(self.slot_gate_proj.bias, 0.5)

        # Compact shared cross-slot mixer captures multi-plane interactions (e.g. ACL + Contusion)
        self.cross_slot_mixer = nn.Sequential(
            nn.LayerNorm(self.concat_dim),
            nn.Linear(self.concat_dim, slot_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(slot_dim * 2, slot_dim),
            nn.GELU(),
        )
        self.mixer_norm = nn.LayerNorm(slot_dim)

        # Per-label independent linear classifier over [gated slot features (S*slot_dim) || mixer (slot_dim)]
        self.per_label_dim = self.concat_dim + slot_dim
        self.head_norm = nn.LayerNorm(self.per_label_dim)
        self.head_drop = head_drop
        self.head_weight = nn.Parameter(torch.randn(n_labels, self.per_label_dim) * 0.02)
        self.head_bias = nn.Parameter(torch.zeros(n_labels))

    def forward(
        self,
        slot_vecs: torch.Tensor,
        eff_slot_mask: torch.Tensor,
        slice_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Classify from `(B, S, slot_dim)` slot vectors.

        Returns:
          - `logits`: `(B, L)`
          - `attn_weights`: `(B, L, S, K)` interpretable per-label slot-gate x slice-attention map
          - `study_embed`: `(B, slot_dim)` masked mean-pooled study representation
        """
        B, S, D = slot_vecs.shape
        valid = (eff_slot_mask > 0.5).unsqueeze(-1)  # (B, S, 1)

        # Replace missing/dropped slots with learned missing-slot tokens
        slots_filled = torch.where(
            valid, slot_vecs, self.missing_slot_embed[:, :S, :].expand(B, -1, -1)
        )

        # Non-competing sigmoid gate per finding & slot: (B, L, S)
        raw_gates = torch.sigmoid(self.slot_gate_proj(slots_filled)).transpose(1, 2)  # (B, L, S)
        # Zero gate on missing/dropped slots for clean interpretability & gradient masking
        slot_gates = raw_gates * eff_slot_mask.unsqueeze(1)  # (B, L, S)

        # Shared cross-slot nonlinear context: (B, slot_dim)
        flat_slots = slots_filled.reshape(B, S * D)
        cross_ctx = self.mixer_norm(self.cross_slot_mixer(flat_slots))  # (B, D)

        # Per-label gated concatenated slot features: (B, L, S*D)
        gated_slots = (slots_filled.unsqueeze(1) * slot_gates.unsqueeze(-1)).reshape(
            B, self.n_labels, S * D
        )
        per_label_feats = torch.cat(
            [gated_slots, cross_ctx.unsqueeze(1).expand(B, self.n_labels, D)], dim=-1
        )
        per_label_feats = self.head_drop(self.head_norm(per_label_feats))

        logits = torch.einsum("bld,ld->bl", per_label_feats, self.head_weight) + self.head_bias

        # Interpretable (B, L, S, K) map: sum over K equals `slot_gates` (in [0, 1] per present slot)
        attn_weights = slot_gates.unsqueeze(-1) * slice_weights.unsqueeze(1)  # (B, L, S, K)

        # Study-level embedding for soft aux head & optional contrastive branch
        valid_f = eff_slot_mask.unsqueeze(-1)
        study_embed = (slot_vecs * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        return logits, attn_weights, study_embed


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
        self.pool_mode = getattr(
            cfg, "POOL_MODE", "slot_concat"
        )  # "slot_concat" (v4) | "cross_attn" (legacy v2/v3)
        self.input_channel_mode = getattr(cfg, "INPUT_CHANNEL_MODE", "gray3")
        self.n_total_slots = self.n_slots * (2 if self.use_dual_scale else 1)

        # Non-persistent ImageNet normalization buffers (so legacy checkpoints load with strict=True!)
        self.register_buffer(
            "_img_mean",
            torch.tensor(cfg.IMAGENET_MEAN, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_img_std",
            torch.tensor(cfg.IMAGENET_STD, dtype=torch.float32),
            persistent=False,
        )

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

        # Classifier dropout (per-class EDA priors or scalar fallback)
        class_drop_cfg = getattr(cfg, "CLASS_HEAD_DROPOUT", None)
        if isinstance(class_drop_cfg, dict) and len(class_drop_cfg) == self.n_labels:
            drop_list = [float(class_drop_cfg[lbl]) for lbl in cfg.LABEL_COLS]
            head_drop_mod: nn.Module = ClasswiseDropout(drop_list)
        else:
            head_drop_mod = nn.Dropout(cfg.HEAD_DROPOUT)

        if self.pool_mode == "slot_concat":
            # v4 Hierarchical Per-Slot Pooling (Max + Gated-Attn per slot -> Concatenated non-competing head)
            slot_dim = int(getattr(cfg, "SLOT_DIM", 128))
            self.slot_pool_v4: nn.Module | None = SlotMaxAttnPool(
                in_dim=self.embed_dim,
                slot_dim=slot_dim,
                attn_hidden=slot_dim,
                dropout=cfg.BIGRU_DROPOUT,
            )
            self.slot_concat_head: nn.Module | None = SlotConcatClassifier(
                n_total_slots=self.n_total_slots,
                slot_dim=slot_dim,
                n_labels=self.n_labels,
                head_drop=head_drop_mod,
                dropout=cfg.HEAD_DROPOUT,
            )
            self.label_queries = None
            self.label_cross_attn = None
            self.head_norm = None
            self.head_drop = None
            self.head_weight = None
            self.head_bias = self.slot_concat_head.head_bias
            study_dim = slot_dim
        else:
            # Legacy v2/v3 flat 12-Query Cross-Attention (kept for loading 02/05 checkpoints)
            self.slot_pool_v4 = None
            self.slot_concat_head = None
            self.label_queries = nn.Parameter(torch.randn(1, self.n_labels, self.embed_dim) * 0.02)
            self.label_cross_attn = LabelCrossAttentionBlock(
                embed_dim=self.embed_dim,
                num_heads=cfg.NUM_ATTN_HEADS,
                dropout=cfg.HEAD_DROPOUT,
                use_self_attn=getattr(cfg, "USE_QUERY_SELF_ATTN", False),
            )
            self.head_norm = nn.LayerNorm(self.embed_dim)
            self.head_drop = head_drop_mod
            self.head_weight = nn.Parameter(torch.randn(self.n_labels, self.embed_dim) * 0.02)
            self.head_bias = nn.Parameter(torch.zeros(self.n_labels))
            study_dim = self.embed_dim

        # Soft auxiliary "any abnormal finding" head (regularizes shared representation)
        self.aux_any_abnormal = nn.Sequential(
            nn.LayerNorm(study_dim),
            nn.Dropout(cfg.HEAD_DROPOUT),
            nn.Linear(study_dim, 1),
        )

        # Optional contrastive projection heads (only instantiated when toggled ON)
        self.use_greenrfm_shared_head = bool(
            self.use_contrastive and getattr(cfg, "USE_GREENRFM_SHARED_HEAD", False)
        )
        if self.use_contrastive:
            contra_dim = min(256, study_dim)
            self.img_proj = nn.Sequential(
                nn.LayerNorm(study_dim),
                nn.Linear(study_dim, contra_dim),
            )
            self.text_proj = nn.Sequential(
                nn.LayerNorm(cfg.TEXT_EMBED_DIM),
                nn.Linear(cfg.TEXT_EMBED_DIM, contra_dim),
            )
            # GreenRFM Principle U+T: shared 12-label diagnostic anchor WITHOUT L2-norm
            self.shared_cls_head: nn.Module | None = (
                nn.Linear(contra_dim, self.n_labels) if self.use_greenrfm_shared_head else None
            )
        else:
            self.img_proj = None
            self.text_proj = None
            self.shared_cls_head = None
        self.study_dim = study_dim

    @torch.no_grad()
    def init_head_bias_from_prevalence(self, prevalences: torch.Tensor) -> None:
        """Initialize classifier biases to `log(p / (1 - p))` so Epoch 1 Step 0 starts calibrated."""
        p = prevalences.float().clamp(min=1e-4, max=1.0 - 1e-4)
        prior_logits = torch.log(p / (1.0 - p))
        self.head_bias.data.copy_(
            prior_logits.to(device=self.head_bias.device, dtype=self.head_bias.dtype)
        )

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
        grid = int(round(num_patches**0.5))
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
            drop_roi = ((rand >= (self.scale_dropout_p * 0.5)) & (rand < self.scale_dropout_p)).to(
                eff.dtype
            )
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

    def _prepare_input_images(self, images: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        """Auto-convert 5D/6D `uint8` -> ImageNet-normalized 6D `(B, S, K, 3, H, W)` on GPU.

        When `images` is already 6D floating-point (e.g. from `CUDAPrefetcher` or legacy float32 loader),
        returns as-is.
        """
        if images.ndim == 6 and images.dtype != torch.uint8:
            return images

        from src.dataset import prepare_images_on_device

        target_dtype = (
            torch.float16 if (images.is_cuda and torch.is_autocast_enabled()) else torch.float32
        )
        return prepare_images_on_device(
            images=images,
            slot_mask=slot_mask,
            mean=self._img_mean,
            std=self._img_std,
            channel_mode=self.input_channel_mode,
            dtype=target_dtype,
        )

    def _interpolate_slice_pos_embed(
        self,
        K: int,
        slice_pos: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return `(1, 1, K, D)` or `(B, S, K, D)` slice depth embeddings via linear interpolation.

        When `slice_pos` (`(B, S, K)` in `[0, 1]`) is provided (e.g. stratified bin sampling or
        even/odd z-TTA), smoothly interpolates `self.slice_pos_embed` along K without adding new
        parameters — 100% compatible with existing checkpoints.
        """
        if slice_pos is None:
            return self.slice_pos_embed[:, :, :K, :].to(dtype=dtype)

        emb = self.slice_pos_embed[0, 0].to(dtype=dtype)  # (K_param, D)
        k_param = emb.shape[0]
        if k_param <= 1:
            return emb.view(1, 1, 1, -1).expand(slice_pos.shape[0], slice_pos.shape[1], K, -1)

        coords = slice_pos.to(device=emb.device, dtype=torch.float32).clamp(0.0, 1.0) * float(
            k_param - 1
        )
        idx_lo = coords.floor().long().clamp(0, k_param - 1)
        idx_hi = coords.ceil().long().clamp(0, k_param - 1)
        alpha = (coords - idx_lo.float()).to(dtype=dtype).unsqueeze(-1)  # (B, S, K, 1)

        emb_lo = emb[idx_lo]  # (B, S, K, D)
        emb_hi = emb[idx_hi]  # (B, S, K, D)
        return (1.0 - alpha) * emb_lo + alpha * emb_hi

    def forward(
        self,
        images: torch.Tensor,
        slot_mask: torch.Tensor,
        slot_dropout_p: float = 0.0,
        slice_pos: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning logits, aux_logit, attention map `(B, 12, S, K)`, and study_embed."""
        images = self._prepare_input_images(images, slot_mask)
        B, S, K = images.shape[:3]

        # 1. Masked 2D backbone feature extraction + bottleneck projection -> (B, S, K, D)
        slice_feats = self.encode_valid_slots(images, slot_mask)

        # 2. Add continuous/interpolated slice positional embedding (+ optional BiGRU if enabled)
        pos_emb = self._interpolate_slice_pos_embed(K, slice_pos, dtype=slice_feats.dtype)
        x = slice_feats + pos_emb
        if (
            self.use_bigru
            and self.slice_gru is not None
            and self.gru_norm is not None
            and self.gru_drop is not None
        ):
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

        eff_slot_mask = self._apply_slot_dropout(slot_mask, slot_dropout_p)

        if (
            self.pool_mode == "slot_concat"
            and self.slot_pool_v4 is not None
            and self.slot_concat_head is not None
        ):
            # v4 Hierarchical Per-Slot Max+Gated-Attn -> Non-competing Concatenated Slot Classifier
            slot_vecs, slice_weights = self.slot_pool_v4(x)  # (B, S, slot_dim), (B, S, K)
            logits, attn_map, study_embed = self.slot_concat_head(
                slot_vecs, eff_slot_mask, slice_weights
            )
        else:
            # Legacy v2/v3 flat Cross-Attention over all S*K tokens
            tokens = x.reshape(B, S * K, self.embed_dim)
            token_valid = eff_slot_mask.unsqueeze(-1).expand(B, S, K).reshape(B, S * K) > 0.5
            key_padding_mask = ~token_valid  # (B, S*K)

            queries = self.label_queries.expand(B, -1, -1)
            label_feats, attn_weights = self.label_cross_attn(
                queries, tokens, key_padding_mask=key_padding_mask
            )
            lf = self.head_drop(self.head_norm(label_feats))
            logits = torch.einsum("bld,ld->bl", lf, self.head_weight) + self.head_bias
            attn_map = attn_weights.reshape(B, self.n_labels, S, K)

            valid_f = token_valid.unsqueeze(-1).to(tokens.dtype)
            study_embed = (tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

        aux_logit = self.aux_any_abnormal(study_embed).squeeze(-1)

        out: dict[str, torch.Tensor] = {
            "logits": logits,  # (B, 12)
            "aux_logit": aux_logit,  # (B,)
            "attn_weights": attn_map,  # (B, 12, S, K)
            "study_embed": study_embed,  # (B, study_dim)
        }
        if self.use_contrastive and self.img_proj is not None:
            img_p = self.img_proj(study_embed)
            out["img_proj"] = img_p
            if self.use_greenrfm_shared_head and self.shared_cls_head is not None:
                out["shared_img_logits"] = self.shared_cls_head(img_p)
        return out

    def encode_text_greenrfm(
        self, text_embed: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Project report embeddings and (when GreenRFM shared head is ON) return shared diagnostic logits."""
        if not self.use_contrastive or self.text_proj is None:
            return None, None
        t_proj = self.text_proj(text_embed)
        t_logits = (
            self.shared_cls_head(t_proj)
            if (self.use_greenrfm_shared_head and self.shared_cls_head is not None)
            else None
        )
        return t_proj, t_logits


# ---------------------------------------------------------------------------
# 4. Single Model-Construction Entry Point (Supports ViT+LoRA & CNN/Swin Fine-Tuning)
# ---------------------------------------------------------------------------

_CNN_HINTS = (
    "convnext",
    "resnet",
    "resnext",
    "seresnext",
    "densenet",
    "efficientnet",
    "regnet",
    "swin",
    "caformer",
)


def _unfreeze_cnn_stages(backbone: nn.Module, unfreeze_stages: int = 2) -> int:
    """Unfreeze the last `unfreeze_stages` stages of a timm CNN / Swin (`-1` = unfreeze all)."""
    if unfreeze_stages < 0:
        for p in backbone.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    # ConvNeXt uses `stages` (0..3); Swin uses `layers` (0..3); ResNet/SEResNeXt uses `layer1..layer4`
    stage_prefixes: list[str] = []
    if hasattr(backbone, "stages"):
        n_stages = len(backbone.stages)
        stage_prefixes = [
            f"stages.{i}." for i in range(max(0, n_stages - unfreeze_stages), n_stages)
        ]
        stage_prefixes.extend(["norm_pre.", "head."])
    elif hasattr(backbone, "layers"):
        n_layers = len(backbone.layers)
        stage_prefixes = [
            f"layers.{i}." for i in range(max(0, n_layers - unfreeze_stages), n_layers)
        ]
        stage_prefixes.extend(["norm.", "head."])
    elif hasattr(backbone, "layer4"):
        all_layers = ["layer1.", "layer2.", "layer3.", "layer4."]
        stage_prefixes = all_layers[max(0, 4 - unfreeze_stages) :]
    else:
        # Unknown layout: unfreeze all parameters safely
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
        f"pool={model.pool_mode} | ch={getattr(cfg, 'INPUT_CHANNEL_MODE', 'gray3')} | "
        f"trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.2f}%) | "
        f"{adapt_desc} | dual_scale={model.use_dual_scale} | bigru={model.use_bigru} | "
        f"drop_path={drop_path} | contrastive={cfg.USE_CONTRASTIVE}"
    )
    return model, model.embed_dim
