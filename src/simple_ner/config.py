"""Shared configuration and validation for training and inference."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "xlm-roberta-base"
DEFAULT_DATASET = "Babelscape/wikineural"
DEFAULT_DATASET_CONFIG = "default"
DEFAULT_MAX_LENGTH = 256
DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path("artifacts/xlm_roberta_wikineural_en")


def require_positive(name: str, value: float) -> None:
    """Reject non-positive or non-finite numeric settings."""
    import math

    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and paths for one independent training run."""

    model_checkpoint: str = DEFAULT_MODEL
    output_dir: Path = DEFAULT_OUTPUT
    dataset_id: str = DEFAULT_DATASET
    dataset_config: str = DEFAULT_DATASET_CONFIG
    max_length: int = DEFAULT_MAX_LENGTH
    train_limit: int = 3000
    validation_limit: int = 0
    epochs: float = 3.0
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    seed: int = DEFAULT_SEED
    device: str = "auto"
    precision: str = "auto"
    checkpoint_steps: int = 500
    misc_loss_weight: float = 1.0
    focal_gamma: float = 0.0
    scheduler: str = "linear"
    warmup_ratio: float = 0.0
    weight_decay: float = 0.01
    early_stopping_patience: int = 0
    sampling: str = "random"
    sampling_entity: str = "MISC"
    sampling_boost: float = 2.0
    lora_rank: int = 0
    lora_alpha: int = 16
    sample_seed: int | None = None

    def __post_init__(self) -> None:
        """Validate settings before downloading data or allocating a model."""
        for name in (
            "max_length",
            "epochs",
            "train_batch_size",
            "eval_batch_size",
            "learning_rate",
        ):
            require_positive(name, getattr(self, name))
        require_positive("misc_loss_weight", self.misc_loss_weight)
        if self.misc_loss_weight < 1.0:
            raise ValueError("misc_loss_weight must be at least 1.0.")
        for name in ("train_limit", "validation_limit", "seed", "checkpoint_steps"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative.")
        import math

        for name in ("focal_gamma", "weight_decay", "warmup_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite.")
        if self.warmup_ratio >= 1:
            raise ValueError("warmup_ratio must be below 1.")
        if self.scheduler not in {
            "linear",
            "cosine",
            "constant",
            "constant_with_warmup",
        }:
            raise ValueError("Unsupported learning rate scheduler.")
        if self.focal_gamma and self.misc_loss_weight != 1.0:
            raise ValueError("Do not combine focal loss and MISC weighting.")
        for name in ("early_stopping_patience", "lora_rank"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if self.sample_seed is not None and (
            not isinstance(self.sample_seed, int)
            or isinstance(self.sample_seed, bool)
            or self.sample_seed < 0
        ):
            raise ValueError("sample_seed must be a nonnegative integer or None.")
        require_positive("lora_alpha", self.lora_alpha)
        require_positive("sampling_boost", self.sampling_boost)
        if self.sampling not in {"random", "entity", "deduplicated"}:
            raise ValueError("Unsupported sampling strategy.")
        if self.sampling_entity not in {"PER", "LOC", "ORG", "MISC"}:
            raise ValueError("Unsupported sampling entity.")
        if self.sampling_boost < 1:
            raise ValueError("sampling_boost must be at least 1.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda.")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision must be auto, fp32, fp16 or bf16.")
