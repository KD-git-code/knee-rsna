"""Central configuration for RSNA 2026 Knee Abnormality Detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


KAGGLE_COMPETITION_ROOT = Path(
    "/kaggle/input/competitions/rsna-knee-abnormality-detection"
)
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
    return [
        (plane, fs)
        for plane in ("Sagittal", "Coronal", "Axial")
        for fs in (0, 1)
    ]


def _default_slot_names() -> list[str]:
    return [
        f"{plane}_{'fs' if fs else 'std'}"
        for plane, fs in _default_canonical_slots()
    ]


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
            KAGGLE_COMPETITION_ROOT
            if _detect_is_kaggle()
            else LOCAL_PROJECT_ROOT / "data"
        )
    )
    WORKING_DIR: Path = field(
        default_factory=lambda: (
            KAGGLE_WORKING_ROOT
            if _detect_is_kaggle()
            else LOCAL_PROJECT_ROOT / "working"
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
    WEAK_LABELS_JSONL: Path | None = None

    # Target labels & canonical MRI series slots
    LABEL_COLS: list[str] = field(default_factory=_default_label_cols)
    CANONICAL_SLOTS: list[tuple[str, int]] = field(
        default_factory=_default_canonical_slots
    )
    SLOT_NAMES: list[str] = field(default_factory=_default_slot_names)

    # Preprocessing defaults
    K_CACHE: int = 12
    K_SLICES: int = 12
    TRIM_FRAC: float = 0.10
    INPUT_SIZE: int = 224
    TARGET_FOV_MM: float = 180.0
    IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
    IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Training defaults
    SEED: int = 42
    WEAK_LABEL_BASE_WEIGHT: float = 0.3
    N_GOLD_FOLDS: int = 5
    WEAK_VAL_SIZE: int = 400
    BACKBONE_NAME: str = "vit_base_patch16_dinov3.lvd1689m"
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.1
    LORA_LR: float = 1e-4
    HEAD_LR: float = 1e-3
    WEIGHT_DECAY: float = 0.01
    EPOCHS: int = 15
    BATCH_SIZE: int = 8
    NUM_WORKERS: int = 2
    PREFETCH_FACTOR: int = 2
    PIN_MEMORY: bool = True
    WANDB_PROJECT: str = "rsna-knee-abnormality"

    # Contrastive learning defaults
    USE_CONTRASTIVE: bool = False
    CONTRASTIVE_WEIGHT: float = 0.1
    CONTRASTIVE_QUEUE_SIZE: int = 256
    TEXT_EMBED_DIM: int = 1024  # e.g. BGE-M3 / Qwen3-Embedding when toggled on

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
            self.CACHE_DIR = (
                self.WORKING_DIR / "cache"
                if self.IS_KAGGLE
                else Path("D:/rsna_cache")
            )
        if self.WEAK_LABELS_JSONL is None:
            kaggle_weak_labels = Path(
                "/kaggle/input/rsna-knee-code/data/weak_labels_raw.jsonl"
            )
            if self.IS_KAGGLE and kaggle_weak_labels.exists():
                self.WEAK_LABELS_JSONL = kaggle_weak_labels
            else:
                self.WEAK_LABELS_JSONL = (
                    LOCAL_PROJECT_ROOT / "data" / "weak_labels_raw.jsonl"
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dict for W&B logging."""
        raw = asdict(self)
        return {
            key: str(val) if isinstance(val, Path) else val
            for key, val in raw.items()
        }
