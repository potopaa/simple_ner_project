"""Device, precision and saved-model configuration helpers."""

import json
from pathlib import Path
from typing import Any

from .config import DEFAULT_MAX_LENGTH

MANIFEST_NAME = "ner_config.json"


def resolve_device(requested: str = "auto") -> str:
    """Select CUDA when available, otherwise CPU; reject unavailable CUDA."""
    import torch

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    return (
        "cuda"
        if requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
        else "cpu"
    )


def resolve_precision(device: str, requested: str) -> str:
    """Choose a supported mixed-precision mode without using it on CPU."""
    import torch

    if requested not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("precision must be auto, fp32, fp16 or bf16.")
    if requested == "auto":
        if device == "cpu":
            return "fp32"
        return (
            "bf16"
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else "fp16"
        )
    if requested != "fp32" and device != "cuda":
        raise ValueError("Mixed precision is supported only on CUDA in this project.")
    if requested == "bf16" and not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise ValueError("BF16 was requested but is unavailable.")
    return requested


def load_fast_tokenizer(checkpoint: str | Path) -> Any:
    """Load the matching fast tokenizer without applying unrelated regex fixes."""
    from transformers import AutoConfig, AutoTokenizer

    path = Path(checkpoint)
    options: dict[str, Any] = {"use_fast": True}
    if path.is_dir():
        options["local_files_only"] = True
        config_path = path / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("model_type") == "xlm-roberta":
                # Transformers 4.57.x can misidentify local XLM-R tokenizers
                # as Mistral. Do not apply Mistral's unrelated regex patch.
                options["fix_mistral_regex"] = False
    config = (
        AutoConfig.from_pretrained(str(checkpoint))
        if not path.is_dir() or (path / "config.json").is_file()
        else None
    )
    if config is not None and config.model_type == "roberta":
        options["add_prefix_space"] = True
    return AutoTokenizer.from_pretrained(str(checkpoint), **options)


def validate_max_length(tokenizer: Any, max_length: int) -> None:
    """Validate the requested sequence length against tokenizer constraints."""
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for word-to-subtoken alignment.")
    if tokenizer.truncation_side != "right":
        raise ValueError(
            "Right-side truncation is required for ordered overflow windows."
        )
    if max_length <= tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError("max_length must leave room for at least one content token.")
    limit = tokenizer.model_max_length
    if max_length > limit:
        raise ValueError(f"max_length exceeds the tokenizer limit ({limit}).")


def validate_model_length(config: Any, max_length: int) -> None:
    """Ensure XLM-R's position embeddings can represent the selected window."""
    if config.model_type in {"xlm-roberta", "roberta"}:
        # RoBERTa-family position indices begin after the padding index.
        limit = config.max_position_embeddings - config.pad_token_id - 1
        if max_length > limit:
            raise ValueError(f"max_length exceeds XLM-R's position limit ({limit}).")


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Persist configuration alongside the saved tokenizer and model."""
    (path / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def saved_max_length(path: Path, override: int | None) -> int:
    """Use an explicit override, saved training length or the notebook default."""
    if override is not None:
        return override
    manifest = path / MANIFEST_NAME
    if manifest.exists():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        value = payload.get("max_length") if isinstance(payload, dict) else None
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Invalid max_length in {manifest}.")
        return value
    return DEFAULT_MAX_LENGTH
