"""Central configuration for RSNA 2026 Knee Abnormality Detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

KAGGLE_COMPETITION_ROOT = Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
KAGGLE_WORKING_ROOT = Path("/kaggle/working")
LOCAL_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _detect_is_kaggle() -> bool:
    """Return True when running inside a Kaggle runtime."""
    return KAGGLE_COMPETITION_ROOT.exists() or Path("/kaggle/working").exists()


def _default_label_cols() -> list[str]:
    return [
        "ACL",
        "MCL",
        "Medial Meniscus",
        "Lateral Meniscus",
        "Medial OA",
        "Lateral OA",
        "PF OA",
        "Effusion",
        "Synovitis",
        "Baker's",
        "Contusion",
        "Fracture",
    ]


def _default_canonical_slots() -> list[tuple[str, int]]:
    return [(plane, fs) for plane in ("Sagittal", "Coronal", "Axial") for fs in (0, 1)]


def _default_slot_names() -> list[str]:
    return [f"{plane}_{'fs' if fs else 'std'}" for plane, fs in _default_canonical_slots()]


def _default_class_head_dropout() -> dict[str, float]:
    # Initial EDA-derived priors to be refined after post-training error analysis.
    return {
        "ACL": 0.20,
        "MCL": 0.25,
        "Medial Meniscus": 0.20,
        "Lateral Meniscus": 0.25,
        "Medial OA": 0.20,
        "Lateral OA": 0.25,
        "PF OA": 0.30,
        "Effusion": 0.15,
        "Synovitis": 0.30,
        "Baker's": 0.25,
        "Contusion": 0.30,
        "Fracture": 0.25,
    }


def _default_class_loss_weights() -> dict[str, float]:
    # Initial EDA-derived priors to be refined after post-training error analysis.
    return {
        "ACL": 1.10,
        "MCL": 1.20,
        "Medial Meniscus": 1.00,
        "Lateral Meniscus": 1.25,
        "Medial OA": 1.00,
        "Lateral OA": 1.05,
        "PF OA": 0.90,
        "Effusion": 0.90,
        "Synovitis": 0.95,
        "Baker's": 1.15,
        "Contusion": 0.95,
        "Fracture": 1.25,
    }


@dataclass
class CFG:
    """Project-wide configuration for paths, preprocessing, and training.

    Automatically detects Kaggle vs. local execution environments to resolve
    dataset and working directories. Use ``to_dict()`` to export a
    JSON/W&B-serializable dictionary of configuration values.
    """

    # Environment & root paths
    IS_KAGGLE: bool = field(default_factory=_detect_is_kaggle)
    ROOT: Path = field(
        default_factory=lambda: (
            KAGGLE_COMPETITION_ROOT if _detect_is_kaggle() else LOCAL_PROJECT_ROOT / "data"
        )
    )
    WORKING_DIR: Path = field(
        default_factory=lambda: (
            KAGGLE_WORKING_ROOT if _detect_is_kaggle() else LOCAL_PROJECT_ROOT / "working"
        )
    )

    # Derived dataset & cache paths (populated in __post_init__ if None)
    TRAIN_CSV: Path | None = None
    TRAIN_SERIES_CSV: Path | None = None
    TEST_CSV: Path | None = None
    TEST_SERIES_CSV: Path | None = None
    SAMPLE_SUB_CSV: Path | None = None
    TRAIN_SERIES_DIR: Path | None = None
    TEST_SERIES_DIR: Path | None = None
    CACHE_DIR: Path | None = None
    PRECOMPUTED_CACHE_DIR: Path | None = None
    ROI110_CACHE_DIR: Path | None = None
    V3_CACHE_DIR: Path | None = None
    V3_ROI110_CACHE_DIR: Path | None = None
    INIT_WEIGHTS_PATH: Path | None = (
        None  # optional Stage-1 ckpt for weight-only transfer (GreenRFM S2 / K=12 / Student)
    )
    DISTILL_LABELS_PATH: Path | None = (
        None  # optional Round-2 soft-label parquet from Teacher ensemble
    )
    WEAK_LABELS_JSONL: Path | None = None
    TEXT_EMBED_PATH: Path | None = None

    # Target labels & canonical MRI series slots
    LABEL_COLS: list[str] = field(default_factory=_default_label_cols)
    CANONICAL_SLOTS: list[tuple[str, int]] = field(default_factory=_default_canonical_slots)
    SLOT_NAMES: list[str] = field(default_factory=_default_slot_names)

    # Preprocessing defaults
    K_CACHE: int = 12
    K_SLICES: int = 12
    TRIM_FRAC: float = 0.10
    INPUT_SIZE: int = 224
    TARGET_FOV_MM: float = 180.0
    INPUT_CHANNEL_MODE: str = (
        "gray3"  # "gray3" (pixel-aligned [c,c,c] for CNNs) | "triplet" (legacy [prev,c,next])
    )
    NORM_MODE: str = (
        "slice"  # "slice" (legacy v2) | "series" (v3 3D series-level [p1, p99] standardization)
    )
    PREPROC_25D_MODE: str = (
        "single"  # "single" (legacy 1-ch u8) | "adjacent" (v3 physical [raw-1, raw, raw+1] 3-ch u8)
    )
    SERIES_SELECT_MODE: str = (
        "max_slices"  # "max_slices" (legacy) | "diagnostic_2d" (v3 prefers 18-50 slice 2D TSE)
    )
    IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
    IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Training defaults
    SEED: int = 42
    WEAK_LABEL_BASE_WEIGHT: float = 0.25
    WEAK_POS_SMOOTH: float = 0.90
    WEAK_NEG_SMOOTH: float = 0.02
    N_GOLD_FOLDS: int = 5
    WEAK_VAL_SIZE: int = 400
    BACKBONE_NAME: str = "vit_small_patch16_dinov3.lvd1689m"  # 1-line swap: vit_base_patch16_dinov3.lvd1689m / convnext_small for ensembling
    BACKBONE_MODE: str = "auto"  # "auto" uses LoRA for ViT and stage fine-tuning for CNNs
    CNN_UNFREEZE_STAGES: int = (
        -1
    )  # -1 = full CNN fine-tuning (guarded by drop_path, Epoch-1 freeze, grad_ckpt)
    DROP_PATH_RATE: float = 0.0
    FREEZE_BACKBONE_EPOCHS: int = (
        0  # v4 uses smooth Step-0 Layer-Wise LR Decay (no sudden Epoch-2 unfreeze shock)
    )
    EARLY_BACKBONE_LR_MULT: float = (
        0.25  # early CNN stages (stem/layer1-2/stages0-1) run at 0.25x LORA_LR
    )
    POOL_MODE: str = "slot_concat"  # "slot_concat" (v4 Max+Gated-Attn per slot -> non-competing concat head) | "cross_attn" (legacy)
    SLOT_DIM: int = 128  # per-slot pooled vector dim before concatenation
    POS_WEIGHT_MODE: str = (
        "none"  # "none" (clean calibrated BCE + prior head_bias, no 8x spikes) | "sqrt" | "full"
    )
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.1
    LORA_LR: float = 1e-4
    HEAD_LR: float = 1e-3
    WEIGHT_DECAY: float = 0.01
    EPOCHS: int = 15
    BATCH_SIZE: int = 4  # micro-batch per step on 1xT4 (clean VRAM with grad checkpointing off)
    GRAD_ACCUM_STEPS: int = 2  # effective batch = 8
    GRAD_CHECKPOINTING: bool = False  # False for ViT-S (~30% faster); set True for ViT-B
    USE_DATA_PARALLEL: bool = (
        False  # DataParallel hits cuDNN/autocast thread bugs with ViT+GRU; use DDP for multi-GPU
    )
    WARMUP_FRAC: float = 0.10
    GRAD_CLIP_NORM: float = 1.0
    USE_EMA: bool = True
    EMA_DECAY: float = 0.995
    SLOT_DROPOUT_P: float = 0.15
    USE_DUAL_SCALE: bool = False
    SCALE_DROPOUT_P: float = 0.10
    AUX_WEIGHT: float = 0.15
    PROJ_DIM: int | None = (
        256  # bottleneck projection before Cross-Attention (keeps head <1M across ViT/ConvNeXt/ResNet50d)
    )
    USE_BIGRU: bool = False  # disabled in v3 to avoid slice smearing
    NUM_ATTN_HEADS: int = 8
    USE_MULTI_ROI: bool = (
        False  # default False for ViT (keeps DINOv3 CLS token); enabled explicitly for CNNs
    )
    USE_QUERY_SELF_ATTN: bool = False  # disabled permanently due to rank-1 query collapse
    HEAD_DROPOUT: float = 0.2
    # Initial EDA-derived priors to be refined after post-training error analysis.
    CLASS_HEAD_DROPOUT: dict[str, float] = field(default_factory=_default_class_head_dropout)
    CLASS_LOSS_WEIGHTS: dict[str, float] = field(default_factory=_default_class_loss_weights)
    BIGRU_DROPOUT: float = 0.1

    # Loss configuration: proven calibrated BCE + Aux + optional Contrastive
    LOSS_MODE: str = "bce"  # "bce" | "bce_tversky" | "asl_tversky"
    ASL_GAMMA_NEG: float = 1.5
    ASL_GAMMA_POS: float = 0.0
    ASL_CLIP: float = 0.05
    TVERSKY_WEIGHT: float = 0.15
    TVERSKY_ALPHA: float = 0.45
    TVERSKY_BETA: float = 0.55
    TVERSKY_GAMMA: float = 0.75
    TVERSKY_WARMUP_EPOCHS: int = 3  # pure BCE for Epochs 1-3 while head & CNN settle
    TVERSKY_RAMP_EPOCHS: int = 3  # linear ramp 0 -> 1 over Epochs 4-6
    NUM_WORKERS: int = 4
    VAL_NUM_WORKERS: int = 2  # non-persistent workers for weak_val (gold_val uses 0)
    RETURN_UINT8_IMAGES: bool = (
        True  # transfer 1-ch uint8 over IPC/PCIe (12x smaller) and normalize in fp16 on GPU
    )
    USE_CUDA_PREFETCHER: bool = True  # dedicated CUDA stream for async H2D DMA + compute overlap
    PREFETCH_FACTOR: int = 2
    PIN_MEMORY: bool = True
    PERSISTENT_WORKERS: bool = True
    CKPT_EVERY_STEPS: int = 300
    WANDB_PROJECT: str = "rsna-knee-abnormality"

    # Study-consistent augmentation defaults
    AUG_HFLIP_P: float = 0.5
    AUG_AFFINE_P: float = 0.7
    AUG_ROT_DEG: float = 10.0
    AUG_SHIFT_FRAC: float = 0.05
    AUG_SCALE_RANGE: tuple[float, float] = (0.9, 1.1)
    AUG_JITTER_P: float = 0.5
    AUG_BRIGHTNESS_CONTRAST: float = 0.10
    USE_STRATIFIED_SLICE_SAMPLING: bool = (
        True  # sample 1 random slice per bin when K_SLICES < K_CACHE
    )
    GOLD_OVERSAMPLE_FACTOR: int = 6  # oversample the 46 gold anchor studies in train_loader
    MIXUP_ALPHA: float = 0.2  # 3D study-level MixUp Beta(alpha, alpha) on GPU (0.0 disables)
    MIXUP_PROB: float = 0.5  # probability of applying MixUp per micro-batch
    USE_Z_TTA: bool = True  # 2-pass even/odd slice-bin TTA at inference when K_SLICES < K_CACHE

    # Contrastive learning defaults
    USE_CONTRASTIVE: bool = False
    CONTRASTIVE_WEIGHT: float = 0.1
    CONTRASTIVE_QUEUE_SIZE: int = 128
    CONTRASTIVE_WARMUP_EPOCHS: int = 1  # 0 during Epoch 1 head warmup, full from Epoch 2+
    TEXT_EMBED_DIM: int = 1024  # e.g. BGE-M3 / Qwen3-Embedding when toggled on
    USE_GREENRFM_SHARED_HEAD: bool = (
        False  # GreenRFM Principle U+T: shared unnormalized 12-label head on img_proj & text_proj
    )
    GREENRFM_SHARED_WEIGHT: float = 0.20  # auxiliary BCE weight on shared_cls_head(img_proj)
    GREENRFM_TEXT_WEIGHT: float = 0.20  # auxiliary BCE weight on shared_cls_head(text_proj)

    def __post_init__(self) -> None:
        self.ROOT = Path(self.ROOT)
        self.WORKING_DIR = Path(self.WORKING_DIR)

        if self.TRAIN_CSV is None:
            self.TRAIN_CSV = self.ROOT / "train.csv"
        if self.TRAIN_SERIES_CSV is None:
            self.TRAIN_SERIES_CSV = self.ROOT / "train_series.csv"
        if self.TEST_CSV is None:
            self.TEST_CSV = self.ROOT / "test.csv"
        if self.TEST_SERIES_CSV is None:
            self.TEST_SERIES_CSV = self.ROOT / "test_series.csv"
        if self.SAMPLE_SUB_CSV is None:
            self.SAMPLE_SUB_CSV = self.ROOT / "sample_submission.csv"
        if self.TRAIN_SERIES_DIR is None:
            self.TRAIN_SERIES_DIR = self.ROOT / "train_series"
        if self.TEST_SERIES_DIR is None:
            self.TEST_SERIES_DIR = self.ROOT / "test_series"
        if self.CACHE_DIR is None:
            self.CACHE_DIR = self.WORKING_DIR / "cache" if self.IS_KAGGLE else Path("D:/rsna_cache")
        if self.PRECOMPUTED_CACHE_DIR is None:
            kaggle_precomputed_cache = Path(
                "/kaggle/input/datasets/krishnealdutta/rsna-knee-cache-v2"
            )
            if self.IS_KAGGLE and kaggle_precomputed_cache.exists():
                nested_cache = kaggle_precomputed_cache / "cache"
                self.PRECOMPUTED_CACHE_DIR = (
                    nested_cache if nested_cache.is_dir() else kaggle_precomputed_cache
                )
            else:
                self.PRECOMPUTED_CACHE_DIR = self.CACHE_DIR
        if self.ROI110_CACHE_DIR is None:
            if self.IS_KAGGLE:
                roi110_candidates = [
                    Path("/kaggle/input/rsna-knee-cache-roi110"),
                    Path("/kaggle/input/datasets/krishnealdutta/rsna-knee-cache-roi110"),
                ]
                resolved_roi110: Path | None = None
                for cand in roi110_candidates:
                    if cand.exists():
                        if (cand / "cache_roi110" / "volumes").is_dir():
                            resolved_roi110 = cand / "cache_roi110"
                        elif (cand / "cache" / "volumes").is_dir():
                            resolved_roi110 = cand / "cache"
                        elif (cand / "volumes").is_dir():
                            resolved_roi110 = cand
                        elif (cand / "cache_roi110").is_dir():
                            resolved_roi110 = cand / "cache_roi110"
                        elif (cand / "cache").is_dir():
                            resolved_roi110 = cand / "cache"
                        else:
                            resolved_roi110 = cand
                        break
                self.ROI110_CACHE_DIR = (
                    resolved_roi110
                    if resolved_roi110 is not None
                    else self.WORKING_DIR / "cache_roi110"
                )
            else:
                self.ROI110_CACHE_DIR = Path("D:/rsna_cache_roi110")
        else:
            self.ROI110_CACHE_DIR = Path(self.ROI110_CACHE_DIR)
        if self.V3_CACHE_DIR is None:
            if self.IS_KAGGLE:
                v3_candidates = [
                    Path("/kaggle/input/rsna-knee-cache-v3"),
                    Path("/kaggle/input/datasets/krishnealdutta/rsna-knee-cache-v3"),
                ]
                resolved_v3: Path | None = None
                for cand in v3_candidates:
                    if cand.exists():
                        if (cand / "cache_v3_180" / "volumes").is_dir():
                            resolved_v3 = cand / "cache_v3_180"
                        elif (cand / "cache_v3" / "volumes").is_dir():
                            resolved_v3 = cand / "cache_v3"
                        elif (cand / "cache" / "volumes").is_dir():
                            resolved_v3 = cand / "cache"
                        elif (cand / "volumes").is_dir():
                            resolved_v3 = cand
                        elif (cand / "cache_v3_180").is_dir():
                            resolved_v3 = cand / "cache_v3_180"
                        elif (cand / "cache_v3").is_dir():
                            resolved_v3 = cand / "cache_v3"
                        elif (cand / "cache").is_dir():
                            resolved_v3 = cand / "cache"
                        else:
                            resolved_v3 = cand
                        break
                self.V3_CACHE_DIR = (
                    resolved_v3 if resolved_v3 is not None else self.WORKING_DIR / "cache_v3"
                )
            else:
                self.V3_CACHE_DIR = Path("D:/rsna_cache_v3")
        else:
            self.V3_CACHE_DIR = Path(self.V3_CACHE_DIR)
        if self.V3_ROI110_CACHE_DIR is None:
            if self.IS_KAGGLE:
                v3_roi_candidates = [
                    Path("/kaggle/input/rsna-knee-cache-v3-roi110"),
                    Path("/kaggle/input/datasets/krishnealdutta/rsna-knee-cache-v3-roi110"),
                ]
                resolved_v3_roi: Path | None = None
                for cand in v3_roi_candidates:
                    if cand.exists():
                        if (cand / "cache_v3_110" / "volumes").is_dir():
                            resolved_v3_roi = cand / "cache_v3_110"
                        elif (cand / "cache_v3" / "volumes").is_dir():
                            resolved_v3_roi = cand / "cache_v3"
                        elif (cand / "volumes").is_dir():
                            resolved_v3_roi = cand
                        elif (cand / "cache_v3_110").is_dir():
                            resolved_v3_roi = cand / "cache_v3_110"
                        elif (cand / "cache_v3").is_dir():
                            resolved_v3_roi = cand / "cache_v3"
                        else:
                            resolved_v3_roi = cand
                        break
                self.V3_ROI110_CACHE_DIR = (
                    resolved_v3_roi
                    if resolved_v3_roi is not None
                    else self.WORKING_DIR / "cache_v3_110"
                )
            else:
                self.V3_ROI110_CACHE_DIR = Path("D:/rsna_cache_v3_roi110")
        else:
            self.V3_ROI110_CACHE_DIR = Path(self.V3_ROI110_CACHE_DIR)
        if self.INIT_WEIGHTS_PATH is not None:
            self.INIT_WEIGHTS_PATH = Path(self.INIT_WEIGHTS_PATH)
        if self.DISTILL_LABELS_PATH is not None:
            self.DISTILL_LABELS_PATH = Path(self.DISTILL_LABELS_PATH)
        if self.WEAK_LABELS_JSONL is None:
            kaggle_weak_labels = Path("/kaggle/input/rsna-knee-code/data/weak_labels_raw.jsonl")
            if self.IS_KAGGLE and kaggle_weak_labels.exists():
                self.WEAK_LABELS_JSONL = kaggle_weak_labels
            else:
                self.WEAK_LABELS_JSONL = LOCAL_PROJECT_ROOT / "data" / "weak_labels_raw.jsonl"
        if self.TEXT_EMBED_PATH is None:
            if self.IS_KAGGLE:
                text_embed_candidates = [
                    Path("/kaggle/input/rsna-knee-text-embeds/report_embeddings_bge_m3.pt"),
                    Path(
                        "/kaggle/input/datasets/krishnealdutta/rsna-knee-text-embeds/report_embeddings_bge_m3.pt"
                    ),
                    self.WORKING_DIR / "report_embeddings_bge_m3.pt",
                ]
                self.TEXT_EMBED_PATH = next(
                    (p for p in text_embed_candidates if p.exists()),
                    self.WORKING_DIR / "report_embeddings_bge_m3.pt",
                )
            else:
                self.TEXT_EMBED_PATH = self.CACHE_DIR / "report_embeddings_bge_m3.pt"

    @property
    def active_slot_names(self) -> list[str]:
        """Return slot names for the active scale configuration (6 single-scale or 12 dual-scale)."""
        if self.USE_DUAL_SCALE:
            return [f"180_{s}" for s in self.SLOT_NAMES] + [f"110_{s}" for s in self.SLOT_NAMES]
        return list(self.SLOT_NAMES)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dict for W&B logging."""
        raw = asdict(self)
        return {key: str(val) if isinstance(val, Path) else val for key, val in raw.items()}
