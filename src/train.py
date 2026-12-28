"""Optimized v2 Training Loop: AMP, Grad Accumulation, EMA, Full Checkpointing, and W&B.

Speed & reliability features:
1. Trainable-only `ModelEMA` (tracks only ~3-4% trainable params -> negligible VRAM).
2. AMP (`fp16`) + `GradScaler` + gradient accumulation + gradient clipping.
3. Differential AdamW learning rates (`LORA_LR` vs `HEAD_LR`) with no weight decay on
   biases, LayerNorm, or positional/slot/query embeddings.
4. Full-state checkpointing (`model`, `ema`, `optimizer`, `scheduler`, `scaler`, `epoch`,
   `global_step`, `best_weak_auc`, `best_gold_auc`, `config`) + seamless resume.
5. Per-epoch I/O vs GPU timing profiler to verify the v1 37 min/epoch bottleneck is gone.
6. Dual validation (`gold_val` + 400-study `weak_val`) + W&B logging & artifact upload.
"""

from __future__ import annotations

import contextlib
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import CFG
from src.dataset import prepare_images_on_device
from src.eval import evaluate_loader
from src.losses import CompositeLoss

# ---------------------------------------------------------------------------
# 1. Lightweight Trainable-Only EMA
# ---------------------------------------------------------------------------


class ModelEMA:
    """Exponential Moving Average over trainable parameters AND floating-point buffers.

    Tracking buffers (`BatchNorm2d.running_mean` & `running_var`) fixes the ResNet50d
    eval mismatch where historical EMA conv weights were paired with live noisy BN stats.
    """

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.buffers: dict[str, torch.Tensor] = {
            name: b.detach().float().clone()
            for name, b in model.named_buffers()
            if b.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)
        for name, b in model.named_buffers():
            if name in self.buffers and b.is_floating_point():
                self.buffers[name].mul_(d).add_(b.detach().float(), alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module):
        """Temporarily swap EMA weights AND EMA buffers into `model` for evaluation, then restore."""
        backup_params: dict[str, torch.Tensor] = {}
        backup_buffers: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    backup_params[name] = p.detach().clone()
                    p.data.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
            for name, b in model.named_buffers():
                if name in self.buffers:
                    backup_buffers[name] = b.detach().clone()
                    b.data.copy_(self.buffers[name].to(dtype=b.dtype, device=b.device))
        try:
            yield model
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backup_params:
                        p.data.copy_(backup_params[name])
                for name, b in model.named_buffers():
                    if name in backup_buffers:
                        b.data.copy_(backup_buffers[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
            "buffers": {k: v.cpu() for k, v in self.buffers.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device | str) -> None:
        self.decay = float(state.get("decay", self.decay))
        for k, v in state.get("shadow", {}).items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=device, dtype=torch.float32)
        for k, v in state.get("buffers", {}).items():
            if k in self.buffers:
                self.buffers[k] = v.to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 2. Optimizer (3-Tier Layer-Wise LR Decay) & Warmup-Cosine Scheduler
# ---------------------------------------------------------------------------

_EARLY_CNN_PREFIXES = (
    "backbone.stem.",
    "backbone.conv1.",
    "backbone.bn1.",
    "backbone.patch_embed.",
    "backbone.stages.0.",
    "backbone.stages.1.",
    "backbone.layers.0.",
    "backbone.layers.1.",
    "backbone.layer1.",
    "backbone.layer2.",
)


def build_optimizer(model: nn.Module, cfg: CFG) -> torch.optim.AdamW:
    """3-tier Layer-Wise LR AdamW: early CNN stages < deep CNN/LoRA < head.

    Prevents jolting pretrained low-level filters without needing a sudden Epoch-2 unfreeze.
    """
    no_decay_keys = ("bias", "norm", "bn", "embed", "queries", "gamma")
    early_mult = float(getattr(cfg, "EARLY_BACKBONE_LR_MULT", 0.25))
    early_lr = cfg.LORA_LR * early_mult

    groups: dict[tuple[str, bool], list[nn.Parameter]] = {
        ("early_backbone", True): [],
        ("early_backbone", False): [],
        ("backbone", True): [],
        ("backbone", False): [],
        ("head", True): [],
        ("head", False): [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            tier = (
                "early_backbone"
                if (name.startswith(_EARLY_CNN_PREFIXES) and "lora" not in name)
                else "backbone"
            )
        else:
            tier = "head"
        use_decay = (p.ndim >= 2) and (not any(k in name.lower() for k in no_decay_keys))
        groups[(tier, use_decay)].append(p)

    param_groups = [
        {
            "params": groups[("early_backbone", True)],
            "lr": early_lr,
            "weight_decay": cfg.WEIGHT_DECAY,
            "name": "early_backbone_decay",
        },
        {
            "params": groups[("early_backbone", False)],
            "lr": early_lr,
            "weight_decay": 0.0,
            "name": "early_backbone_nodecay",
        },
        {
            "params": groups[("backbone", True)],
            "lr": cfg.LORA_LR,
            "weight_decay": cfg.WEIGHT_DECAY,
            "name": "backbone_decay",
        },
        {
            "params": groups[("backbone", False)],
            "lr": cfg.LORA_LR,
            "weight_decay": 0.0,
            "name": "backbone_nodecay",
        },
        {
            "params": groups[("head", True)],
            "lr": cfg.HEAD_LR,
            "weight_decay": cfg.WEIGHT_DECAY,
            "name": "head_decay",
        },
        {
            "params": groups[("head", False)],
            "lr": cfg.HEAD_LR,
            "weight_decay": 0.0,
            "name": "head_nodecay",
        },
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    return torch.optim.AdamW(param_groups)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# 3. Full-State Checkpointing (Model + EMA + Optimizer + Scheduler + Scaler)
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: nn.Module,
    ema: ModelEMA | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_weak_auc: float,
    best_gold_auc: float,
    cfg: CFG,
) -> None:
    """Atomically save full training state so interrupted Kaggle runs can resume cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.pt")
    payload = {
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_weak_auc": best_weak_auc,
        "best_gold_auc": best_gold_auc,
        "config": cfg.to_dict(),
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    device: torch.device | str,
    ema: ModelEMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    """Load full training checkpoint (uses `weights_only=False` for torch >= 2.6 compatibility)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        ema.load_state_dict(ckpt["ema_state_dict"], device=device)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt


def load_init_weights(
    path: Path | str,
    model: nn.Module,
    device: torch.device | str,
    prefer_ema: bool = True,
) -> tuple[list[str], list[str]]:
    """Weight-only transfer from a Stage-1 checkpoint (supports GreenRFM S2, K=6->12, Student).

    Automatically:
      - Applies EMA shadow weights & EMA BatchNorm buffers when `prefer_ema=True`.
      - Linearly interpolates `slice_pos_embed` along K if `K_SLICES` changed (e.g. K=6 -> K=12).
      - Loads with `strict=False` so new Stage-2 heads (`img_proj`, `text_proj`, `shared_cls_head`)
        initialize cleanly while preserving all Stage-1 vision weights.
    """
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    sd = dict(ckpt["model_state_dict"])
    ema_sd = ckpt.get("ema_state_dict")
    if prefer_ema and isinstance(ema_sd, dict):
        for k, v in ema_sd.get("shadow", {}).items():
            if k in sd:
                sd[k] = v.to(device=device, dtype=sd[k].dtype)
        for k, v in ema_sd.get("buffers", {}).items():
            if k in sd:
                sd[k] = v.to(device=device, dtype=sd[k].dtype)

    # Interpolate slice_pos_embed if K_SLICES changed (e.g. Progressive K=6 -> K=12 fine-tuning)
    if "slice_pos_embed" in sd and hasattr(model, "slice_pos_embed"):
        src_pe = sd["slice_pos_embed"]  # (1, 1, K_src, D)
        dst_k = model.slice_pos_embed.shape[2]
        if src_pe.shape[2] != dst_k and src_pe.shape[-1] == model.slice_pos_embed.shape[-1]:
            pe_1d = src_pe[0, 0].transpose(0, 1).unsqueeze(0).float()  # (1, D, K_src)
            pe_interp = torch.nn.functional.interpolate(
                pe_1d, size=dst_k, mode="linear", align_corners=True
            )
            sd["slice_pos_embed"] = (
                pe_interp.squeeze(0)
                .transpose(0, 1)
                .view(1, 1, dst_k, -1)
                .to(dtype=model.slice_pos_embed.dtype, device=device)
            )
            print(f"[init_weights] Interpolated slice_pos_embed: K={src_pe.shape[2]} -> K={dst_k}")

    incompatible = model.load_state_dict(sd, strict=False)
    print(
        f"[init_weights] Loaded Stage-1 weights from {Path(path).name} (prefer_ema={prefer_ema}) | "
        f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
    )
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


# ---------------------------------------------------------------------------
# 3b. Dedicated CUDA-Stream Prefetcher & 3D Study-Level MixUp
# ---------------------------------------------------------------------------


class CUDAPrefetcher:
    """Overlaps Batch N+1 H2D DMA + fp16 ImageNet normalization with Batch N GPU compute.

    On CPU (or when `USE_CUDA_PREFETCHER=False`), degrades cleanly to synchronous iteration
    while still running `prepare_images_on_device` so downstream training code is identical.
    """

    def __init__(
        self,
        loader: DataLoader,
        device: torch.device | str,
        cfg: CFG,
        use_amp: bool = True,
    ) -> None:
        self.loader = loader
        self.device = torch.device(device)
        self.cfg = cfg
        self.use_amp = use_amp
        self.channel_mode = getattr(cfg, "INPUT_CHANNEL_MODE", "gray3")
        self.use_cuda_stream = (
            torch.cuda.is_available()
            and self.device.type == "cuda"
            and bool(getattr(cfg, "USE_CUDA_PREFETCHER", True))
        )
        self._mean = torch.tensor(cfg.IMAGENET_MEAN, device=self.device, dtype=torch.float32)
        self._std = torch.tensor(cfg.IMAGENET_STD, device=self.device, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.loader)

    def _move_and_prepare(self, batch: dict[str, Any]) -> dict[str, Any]:
        non_blocking = self.device.type == "cuda"
        images = batch["images"].to(self.device, non_blocking=non_blocking)
        slot_mask = batch["slot_mask"].to(self.device, non_blocking=non_blocking)
        target_dtype = (
            torch.float16 if (self.use_amp and self.device.type == "cuda") else torch.float32
        )
        images = prepare_images_on_device(
            images=images,
            slot_mask=slot_mask,
            mean=self._mean,
            std=self._std,
            channel_mode=self.channel_mode,
            dtype=target_dtype,
        )
        out: dict[str, Any] = {
            "images": images,
            "slot_mask": slot_mask,
            "targets": batch["targets"].to(self.device, non_blocking=non_blocking),
            "label_mask": batch["label_mask"].to(self.device, non_blocking=non_blocking),
            "label_weight": batch["label_weight"].to(self.device, non_blocking=non_blocking),
        }
        if "slice_pos" in batch:
            out["slice_pos"] = batch["slice_pos"].to(self.device, non_blocking=non_blocking)
        if self.cfg.USE_CONTRASTIVE and "text_embed" in batch:
            out["text_embed"] = batch["text_embed"].to(self.device, non_blocking=non_blocking)
            out["has_text"] = batch["has_text"].to(self.device, non_blocking=non_blocking)
        return out

    def __iter__(self):
        data_iter = iter(self.loader)
        if not self.use_cuda_stream:
            while True:
                t0 = time.perf_counter()
                try:
                    raw_batch = next(data_iter)
                except StopIteration:
                    return
                data_dt = time.perf_counter() - t0
                yield self._move_and_prepare(raw_batch), data_dt
            return

        stream = torch.cuda.Stream(device=self.device)
        next_batch: dict[str, Any] | None = None
        next_data_dt = 0.0

        def _preload() -> None:
            nonlocal next_batch, next_data_dt
            t0 = time.perf_counter()
            try:
                raw = next(data_iter)
            except StopIteration:
                next_batch = None
                next_data_dt = 0.0
                return
            next_data_dt = time.perf_counter() - t0
            with torch.cuda.stream(stream):
                next_batch = self._move_and_prepare(raw)

        _preload()
        while next_batch is not None:
            cur_stream = torch.cuda.current_stream(device=self.device)
            cur_stream.wait_stream(stream)
            batch = next_batch
            data_dt = next_data_dt
            for v in batch.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur_stream)
            _preload()
            yield batch, data_dt


def _apply_study_mixup_gpu(
    images: torch.Tensor,
    slot_mask: torch.Tensor,
    slice_pos: torch.Tensor | None,
    batch_gpu: dict[str, torch.Tensor],
    alpha: float,
    prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor], bool]:
    """Apply 3D Study-Level MixUp on GPU with exact handling of missing slots & masked weak labels.

    Guarantees:
      - Derangement shift (no study is mixed with itself).
      - `lam = max(lam, 1 - lam) >= 0.5` so dominant anatomy is preserved.
      - Missing/uncertain labels (`label_mask == 0`) never inject fake zeros into valid targets.
    """
    B = images.shape[0]
    if alpha <= 0.0 or prob <= 0.0 or B < 2 or random.random() >= prob:
        return images, slot_mask, slice_pos, batch_gpu, False

    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    shift = random.randint(1, B - 1)
    perm = torch.roll(torch.arange(B, device=images.device), shifts=shift)

    images_mix = lam * images + (1.0 - lam) * images[perm]
    slot_mask_mix = torch.maximum(slot_mask, slot_mask[perm])
    slice_pos_mix = (
        lam * slice_pos + (1.0 - lam) * slice_pos[perm] if slice_pos is not None else None
    )

    m1 = batch_gpu["label_mask"]
    m2 = m1[perm]
    t1 = batch_gpu["targets"]
    t2 = t1[perm]
    w1 = batch_gpu["label_weight"]
    w2 = w1[perm]

    both = (m1 > 0.5) & (m2 > 0.5)
    only1 = (m1 > 0.5) & (m2 <= 0.5)
    only2 = (m1 <= 0.5) & (m2 > 0.5)

    t_mix = torch.where(
        both,
        lam * t1 + (1.0 - lam) * t2,
        torch.where(only1, t1, torch.where(only2, t2, torch.zeros_like(t1))),
    )
    w_mix = torch.where(
        both,
        lam * w1 + (1.0 - lam) * w2,
        torch.where(only1, lam * w1, torch.where(only2, (1.0 - lam) * w2, torch.zeros_like(w1))),
    )
    m_mix = torch.maximum(m1, m2)

    mixed_batch_gpu = dict(batch_gpu)
    mixed_batch_gpu["targets"] = t_mix
    mixed_batch_gpu["label_mask"] = m_mix
    mixed_batch_gpu["label_weight"] = w_mix
    return images_mix, slot_mask_mix, slice_pos_mix, mixed_batch_gpu, True


# ---------------------------------------------------------------------------
# 4. Main Fold Trainer
# ---------------------------------------------------------------------------


def train_fold(
    model: nn.Module,
    train_loader: DataLoader,
    gold_val_loader: DataLoader,
    weak_val_loader: DataLoader,
    pos_weight: torch.Tensor,
    cfg: CFG,
    device: torch.device | str,
    fold: int = 0,
    run_name: str | None = None,
    run_group: str | None = None,
    resume_path: Path | None = None,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Train one fold with AMP, grad accumulation, EMA, dual eval, and W&B artifacting."""
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    # Unwrap raw model so checkpoints, EMA, and optimizer never contain `module.` prefixes
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    if use_cuda and cfg.USE_DATA_PARALLEL and n_gpus > 1:
        exec_model: nn.Module = nn.DataParallel(raw_model)
        print(
            f"[train_fold] Using nn.DataParallel across {n_gpus} GPUs (batch_size={cfg.BATCH_SIZE})"
        )
    else:
        exec_model = raw_model

    # Configure pos_weight according to POS_WEIGHT_MODE ("none" | "sqrt" | "full")
    # Default "none" + prior-initialized head bias keeps BCE calibrated (~0.40) without 8x micro-batch spikes
    pw_mode = getattr(cfg, "POS_WEIGHT_MODE", "none")
    if pw_mode == "none":
        eff_pos_weight = None
    elif pw_mode == "sqrt":
        eff_pos_weight = torch.sqrt(pos_weight.float()).clamp(min=1.0, max=2.5).to(device)
    else:
        eff_pos_weight = pos_weight.to(device)

    # Optional Stage-1 -> Stage-2 weight-only transfer (GreenRFM S2, K=6->12, or Student)
    init_weights_path = getattr(cfg, "INIT_WEIGHTS_PATH", None)
    if resume_path is None and init_weights_path is not None and Path(init_weights_path).exists():
        load_init_weights(init_weights_path, raw_model, device=device, prefer_ema=True)
    elif resume_path is None and hasattr(raw_model, "init_head_bias_from_prevalence"):
        # Prior-initialize classifier head_bias from effective training prevalence (fresh run)
        est_prev = 1.0 / (1.0 + pos_weight.float().clamp(min=0.1))
        raw_model.init_head_bias_from_prevalence(est_prev)

    study_dim = getattr(raw_model, "study_dim", raw_model.embed_dim)
    proj_dim = min(256, study_dim)
    criterion = CompositeLoss(cfg=cfg, pos_weight=eff_pos_weight, proj_dim=proj_dim).to(device)
    optimizer = build_optimizer(raw_model, cfg)

    steps_per_epoch = math.ceil(len(train_loader) / cfg.GRAD_ACCUM_STEPS)
    total_opt_steps = max(1, steps_per_epoch * cfg.EPOCHS)
    warmup_steps = int(round(total_opt_steps * cfg.WARMUP_FRAC))
    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps, total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    ema = ModelEMA(raw_model, decay=cfg.EMA_DECAY) if cfg.USE_EMA else None

    ckpt_dir_name = f"checkpoints_{run_name}" if run_name else f"checkpoints_fold{fold}"
    ckpt_dir = cfg.WORKING_DIR / ckpt_dir_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last_ckpt.pt"
    best_weak_path = ckpt_dir / "best_weak_model.pt"
    best_gold_path = ckpt_dir / "best_gold_model.pt"
    val_preds_path = ckpt_dir / f"val_preds_fold{fold}.npz"

    start_epoch = 0
    global_step = 0
    best_weak_auc = -1.0
    best_gold_auc = -1.0

    if resume_path is not None and Path(resume_path).exists():
        ckpt = load_checkpoint(
            Path(resume_path), raw_model, device, ema, optimizer, scheduler, scaler
        )
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_weak_auc = float(ckpt.get("best_weak_auc", -1.0))
        best_gold_auc = float(ckpt.get("best_gold_auc", -1.0))
        print(f"[resume] Resumed from {resume_path} at epoch {start_epoch} (step {global_step})")

    wb_run = None
    if use_wandb:
        import wandb

        wb_run = wandb.init(
            project=cfg.WANDB_PROJECT,
            name=run_name or f"v2-{cfg.BACKBONE_NAME.split('_')[1]}-k{cfg.K_SLICES}-fold{fold}",
            group=run_group or f"v2-k{cfg.K_SLICES}",
            config={
                **cfg.to_dict(),
                "fold": fold,
                "n_gpus": n_gpus,
                "effective_batch_size": cfg.BATCH_SIZE * cfg.GRAD_ACCUM_STEPS,
            },
            reinit=True,
        )

    history: list[dict[str, Any]] = []
    # Snapshot which backbone params are intended to be trainable (for Epoch-1 head warmup freeze/unfreeze)
    backbone_trainable_params = [
        p for n, p in raw_model.named_parameters() if n.startswith("backbone.") and p.requires_grad
    ]
    freeze_backbone_epochs = int(getattr(cfg, "FREEZE_BACKBONE_EPOCHS", 0))
    tversky_warmup = int(getattr(cfg, "TVERSKY_WARMUP_EPOCHS", 3))
    tversky_ramp = max(1, int(getattr(cfg, "TVERSKY_RAMP_EPOCHS", 3)))
    contra_warmup = int(getattr(cfg, "CONTRASTIVE_WARMUP_EPOCHS", 1))

    for epoch in range(start_epoch, cfg.EPOCHS):
        # Guardrail for full CNN unfreezing: keep backbone frozen during initial warmup epoch(s)
        if freeze_backbone_epochs > 0 and backbone_trainable_params:
            should_train_backbone = epoch >= freeze_backbone_epochs
            for p in backbone_trainable_params:
                p.requires_grad = should_train_backbone
            if epoch == 0:
                print(
                    f"[warmup] Epoch 1/{freeze_backbone_epochs}: backbone frozen while new head settles"
                )
            elif epoch == freeze_backbone_epochs:
                print(
                    f"[warmup] Epoch {epoch + 1}: unfreezing full backbone ({sum(p.numel() for p in backbone_trainable_params):,} params)"
                )

        # Generous loss warmup curriculum:
        # - Focal Tversky: 0.0 for epochs 0..tversky_warmup-1, then linear ramp 0->1 over tversky_ramp epochs
        # - Contrastive:   0.0 during Epoch 1 head warmup, then 1.0 from Epoch 2+
        if epoch < tversky_warmup:
            tversky_scale = 0.0
        else:
            tversky_scale = min(1.0, float(epoch - tversky_warmup + 1) / float(tversky_ramp))
        contra_scale = 0.0 if epoch < contra_warmup else 1.0
        print(
            f"[curriculum] Epoch {epoch + 1}: tversky_scale={tversky_scale:.2f} | contra_scale={contra_scale:.2f}"
        )

        trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
        exec_model.train()
        # Keep BatchNorm running stats frozen whenever backbone weights are frozen!
        if freeze_backbone_epochs > 0 and epoch < freeze_backbone_epochs:
            raw_model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)

        epoch_losses: list[float] = []
        epoch_bce: list[float] = []
        epoch_aux: list[float] = []
        epoch_contra: list[float] = []
        epoch_per_label: list[np.ndarray] = []

        data_time_total = 0.0
        gpu_time_total = 0.0
        mixup_alpha = float(getattr(cfg, "MIXUP_ALPHA", 0.0))
        mixup_prob = float(getattr(cfg, "MIXUP_PROB", 0.0))
        prefetcher = CUDAPrefetcher(train_loader, device=device, cfg=cfg, use_amp=use_cuda)

        pbar = tqdm(
            prefetcher,
            total=len(train_loader),
            desc=f"Fold {fold} | Epoch {epoch + 1}/{cfg.EPOCHS}",
        )
        for batch_idx, (batch_gpu, data_dt) in enumerate(pbar):
            data_time_total += data_dt
            t_gpu_start = time.perf_counter()

            images = batch_gpu["images"]
            slot_mask = batch_gpu["slot_mask"]
            slice_pos = batch_gpu.get("slice_pos")

            images, slot_mask, slice_pos, batch_gpu, did_mixup = _apply_study_mixup_gpu(
                images, slot_mask, slice_pos, batch_gpu, alpha=mixup_alpha, prob=mixup_prob
            )
            eff_contra_scale = 0.0 if did_mixup else contra_scale

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                outputs = exec_model(
                    images, slot_mask, slot_dropout_p=cfg.SLOT_DROPOUT_P, slice_pos=slice_pos
                )
                if (
                    cfg.USE_CONTRASTIVE
                    and eff_contra_scale > 0.0
                    and raw_model.text_proj is not None
                    and "text_embed" in batch_gpu
                ):
                    text_proj, shared_text_logits = raw_model.encode_text_greenrfm(
                        batch_gpu["text_embed"]
                    )
                else:
                    text_proj, shared_text_logits = None, None
                loss, parts, per_label = criterion(
                    outputs,
                    batch_gpu,
                    text_proj=text_proj,
                    shared_text_logits=shared_text_logits,
                    tversky_scale=tversky_scale,
                    contra_scale=eff_contra_scale,
                )
                scaled_loss = loss / cfg.GRAD_ACCUM_STEPS

            scaler.scale(scaled_loss).backward()

            is_step_boundary = ((batch_idx + 1) % cfg.GRAD_ACCUM_STEPS == 0) or (
                (batch_idx + 1) == len(train_loader)
            )
            if is_step_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.GRAD_CLIP_NORM)
                scale_before = scaler.get_scale() if use_cuda else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not use_cuda) or (scaler.get_scale() >= scale_before):
                    scheduler.step()
                if ema is not None:
                    ema.update(raw_model)
                global_step += 1

                if cfg.CKPT_EVERY_STEPS > 0 and global_step % cfg.CKPT_EVERY_STEPS == 0:
                    save_checkpoint(
                        last_ckpt_path,
                        raw_model,
                        ema,
                        optimizer,
                        scheduler,
                        scaler,
                        epoch,
                        global_step,
                        best_weak_auc,
                        best_gold_auc,
                        cfg,
                    )

            gpu_time_total += time.perf_counter() - t_gpu_start
            epoch_losses.append(parts["total"])
            epoch_bce.append(parts["bce"])
            epoch_aux.append(parts["aux"])
            epoch_contra.append(parts["contrastive"])
            epoch_per_label.append(per_label.cpu().numpy())

            if is_step_boundary and wb_run is not None:
                lr_by_name = {
                    g.get("name", f"g{i}"): g["lr"] for i, g in enumerate(optimizer.param_groups)
                }
                lr_early = lr_by_name.get(
                    "early_backbone_decay", lr_by_name.get("early_backbone_nodecay", 0.0)
                )
                lr_bb = lr_by_name.get(
                    "backbone_decay", lr_by_name.get("backbone_nodecay", lr_early)
                )
                lr_hd = lr_by_name.get(
                    "head_decay", lr_by_name.get("head_nodecay", optimizer.param_groups[-1]["lr"])
                )
                wb_run.log(
                    {
                        "train/step_loss": parts["total"],
                        "train/bce": parts["bce"],
                        "train/tversky": parts.get("tversky", 0.0),
                        "train/aux": parts["aux"],
                        "train/contrastive": parts["contrastive"],
                        "train/lr_early": lr_early,
                        "train/lr_lora": lr_bb,
                        "train/lr_head": lr_hd,
                        "step": global_step,
                    }
                )

            pbar.set_postfix(loss=f"{parts['total']:.3f}", bce=f"{parts['bce']:.3f}")

        # Dual evaluation using EMA weights when enabled
        eval_ctx = ema.apply_to(raw_model) if ema is not None else contextlib.nullcontext(raw_model)
        with eval_ctx:
            gold_res = evaluate_loader(exec_model, gold_val_loader, device, cfg)
            weak_res = evaluate_loader(exec_model, weak_val_loader, device, cfg)

        epoch_wall_min = (data_time_total + gpu_time_total) / 60.0
        io_pct = 100.0 * data_time_total / max(data_time_total + gpu_time_total, 1e-6)
        mean_per_lbl = np.nanmean(np.stack(epoch_per_label, axis=0), axis=0)

        row = {
            "epoch": epoch + 1,
            "train/epoch_loss": float(np.mean(epoch_losses)),
            "train/epoch_bce": float(np.mean(epoch_bce)),
            "train/epoch_aux": float(np.mean(epoch_aux)),
            "train/tversky_scale": tversky_scale,
            "train/contra_scale": contra_scale,
            "val_gold/macro_auc": gold_res["macro_auc"],
            "val_gold/mean_brier": gold_res["mean_brier"],
            "val_weak/macro_auc": weak_res["macro_auc"],
            "val_weak/mean_brier": weak_res["mean_brier"],
            "perf/epoch_min": epoch_wall_min,
            "perf/data_io_pct": io_pct,
        }
        for lbl, v in zip(cfg.LABEL_COLS, mean_per_lbl):
            row[f"train/loss_{lbl}"] = float(v)
        for lbl, v in gold_res["per_label_auc"].items():
            row[f"val_gold/auc_{lbl}"] = v
        for lbl, v in weak_res["per_label_auc"].items():
            row[f"val_weak/auc_{lbl}"] = v

        history.append(row)
        if wb_run is not None:
            wb_run.log(row)

        print(
            f"Epoch {epoch + 1:02d}/{cfg.EPOCHS} | "
            f"loss={row['train/epoch_loss']:.4f} | "
            f"weak_val_AUC={weak_res['macro_auc']:.4f} | "
            f"gold_val_AUC={gold_res['macro_auc']:.4f} | "
            f"time={epoch_wall_min:.1f}m (IO {io_pct:.0f}%)"
        )

        # Save full resumable last checkpoint every epoch
        save_checkpoint(
            last_ckpt_path,
            raw_model,
            ema,
            optimizer,
            scheduler,
            scaler,
            epoch,
            global_step,
            best_weak_auc,
            best_gold_auc,
            cfg,
        )

        if weak_res["macro_auc"] > best_weak_auc:
            best_weak_auc = weak_res["macro_auc"]
            save_checkpoint(
                best_weak_path,
                raw_model,
                ema,
                optimizer,
                scheduler,
                scaler,
                epoch,
                global_step,
                best_weak_auc,
                best_gold_auc,
                cfg,
            )
            # Save OOF/val predictions for fast post-hoc class-wise ensemble weight & calibration tuning
            np.savez_compressed(
                val_preds_path,
                weak_probs=weak_res["probs"],
                weak_targets=weak_res["targets"],
                weak_masks=weak_res["masks"],
                weak_sids=np.array(weak_res["study_ids"]),
                gold_probs=gold_res["probs"],
                gold_targets=gold_res["targets"],
                gold_masks=gold_res["masks"],
                gold_sids=np.array(gold_res["study_ids"]),
            )
            print(
                f"  -> new best weak_val AUC ({best_weak_auc:.4f}) saved to {best_weak_path.name}"
            )

        if gold_res["macro_auc"] > best_gold_auc:
            best_gold_auc = gold_res["macro_auc"]
            save_checkpoint(
                best_gold_path,
                raw_model,
                ema,
                optimizer,
                scheduler,
                scaler,
                epoch,
                global_step,
                best_weak_auc,
                best_gold_auc,
                cfg,
            )
            print(
                f"  -> new best gold_val AUC ({best_gold_auc:.4f}) saved to {best_gold_path.name}"
            )

    # Upload best checkpoints + OOF val predictions as a W&B Artifact segregated by model type & fold
    if wb_run is not None:
        import wandb

        model_tag = cfg.BACKBONE_NAME.split(".")[0].replace("/", "_")
        scale_tag = (
            "dual"
            if getattr(cfg, "USE_DUAL_SCALE", False)
            else f"fov{int(round(cfg.TARGET_FOV_MM))}"
        )
        art_name = f"rsna-{model_tag}-{scale_tag}-fold{fold}-ckpts"
        art = wandb.Artifact(
            name=art_name,
            type="model",
            metadata={
                "run_name": run_name or wb_run.name,
                "backbone": cfg.BACKBONE_NAME,
                "scale": scale_tag,
                "fold": fold,
                "best_weak_auc": best_weak_auc,
                "best_gold_auc": best_gold_auc,
            },
        )
        for p in (best_weak_path, best_gold_path, val_preds_path):
            if p.exists():
                art.add_file(str(p))
        wb_run.log_artifact(art)
        print(f"[wandb] Logged artifact '{art_name}' (ckpts + val_preds_fold{fold}.npz)")
        wb_run.finish()

    return {
        "best_weak_auc": best_weak_auc,
        "best_gold_auc": best_gold_auc,
        "best_weak_path": best_weak_path,
        "best_gold_path": best_gold_path,
        "last_ckpt_path": last_ckpt_path,
        "val_preds_path": val_preds_path,
        "history": history,
    }
