"""Optional PEFT LoRA initialization and standalone model export."""

from pathlib import Path
from typing import Any

from .config import TrainConfig


def apply_lora(model: Any, config: TrainConfig, checkpoint: Path | None = None) -> Any:
    """Adapt XLM-R attention projections and keep the classifier trainable."""
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if model.config.model_type != "xlm-roberta":
        raise ValueError("The controlled LoRA profile supports XLM-R only.")
    if checkpoint is not None:
        return PeftModel.from_pretrained(model, str(checkpoint), is_trainable=True)
    return get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=0.0,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
            bias="none",
        ),
    )


def parameter_counts(model: Any) -> dict[str, int]:
    """Record total and trainable parameters before optimization."""
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
