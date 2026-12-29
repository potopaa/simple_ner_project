"""Persist run metadata and identify fully written, resumable Trainer checkpoints."""

import hashlib
import json
import math
import re
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from . import __version__
from .config import TrainConfig

RUN_CONFIG = "run_config.json"
RUN_COMPLETE = "run_complete.json"
CHECKPOINT_COMPLETE = "checkpoint_complete.json"
CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)")
DEPENDENCIES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "tokenizers",
    "numpy",
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish a JSON record only after writing its temporary sibling."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, rejecting invalid or incomplete metadata."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")  # noqa: TRY004
    return payload


def dependency_versions() -> dict[str, str]:
    """Record the libraries whose training and checkpoint behavior matters."""
    result = {
        "simple-ner": __version__,
        **{name: version(name) for name in DEPENDENCIES},
    }
    try:
        result["peft"] = version("peft")
    except PackageNotFoundError:
        pass
    return result


def source_digest() -> str:
    """Fingerprint the installed Python package independently of its location."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def dataset_digest(dataset: Any) -> dict[str, Any]:
    """Hash the actual ordered training rows, independent of cache location."""
    digest = hashlib.sha256()
    for row in dataset:
        content = json.dumps(
            [row["tokens"], row["ner_tags"]], ensure_ascii=False, separators=(",", ":")
        )
        digest.update(content.encode("utf-8"))
        digest.update(b"\n")
    return {"sentences": len(dataset), "sha256": digest.hexdigest()}


def run_metadata(
    config: TrainConfig,
    device: str,
    precision: str,
    train_raw: Any,
    val_raw: Any,
) -> dict[str, Any]:
    """Record resolved training settings and exact dataset membership for resumption."""
    return {
        "schema_version": 1,
        "config": {
            **asdict(config),
            "output_dir": str(Path(config.output_dir).resolve()),
            "device": device,
            "precision": precision,
        },
        "dependencies": dependency_versions(),
        "source_sha256": source_digest(),
        "train_data": dataset_digest(train_raw),
        "validation_data": dataset_digest(val_raw),
    }


def load_run(output_dir: Path) -> tuple[TrainConfig, dict[str, Any]]:
    """Restore immutable run settings; reject finished, legacy or moved runs."""
    output_dir = output_dir.resolve()
    if (output_dir / RUN_COMPLETE).exists():
        raise ValueError(
            "This run already completed. Evaluate its model or start a new run."
        )
    path = output_dir / RUN_CONFIG
    if not path.is_file():
        raise ValueError(
            f"No resumable run configuration at {path}. "
            "Only runs started by this version can be resumed."
        )
    payload = read_json(path)
    settings = payload.get("config")
    if payload.get("schema_version") != 1 or not isinstance(settings, dict):
        raise ValueError("Unsupported or invalid run configuration.")
    settings = dict(settings)
    saved_dir = settings.get("output_dir")
    if not isinstance(saved_dir, str) or Path(saved_dir).resolve() != output_dir:
        raise ValueError("The run directory moved. Restore its original absolute path.")
    settings["output_dir"] = output_dir
    try:
        config = TrainConfig(**settings)
    except TypeError as exc:
        raise ValueError("Invalid saved training configuration.") from exc
    if payload.get("dependencies") != dependency_versions():
        raise ValueError(
            "Training dependency versions changed. Restore versions from run_config.json "
            "before resuming; do not replace a working Colab CUDA PyTorch build blindly."
        )
    if payload.get("source_sha256") != source_digest():
        raise ValueError(
            "The training source code changed; reinstall the original project revision."
        )
    return config, payload


def required_checkpoint_files(precision: str, adapter: bool = False) -> tuple[str, ...]:
    """List the model and full single-process Trainer state needed to resume."""
    base = (
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "tokenizer.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "training_args.bin",
    )
    if adapter:
        base = ("adapter_config.json", "adapter_model.safetensors", *base[2:])
    return (*base, "scaler.pt") if precision == "fp16" else base


def checkpoint_sizes(path: Path, precision: str) -> dict[str, int]:
    """Check required files and capture their lengths for interruption detection."""
    sizes = {}
    for name in required_checkpoint_files(
        precision, (path / "adapter_config.json").is_file()
    ):
        file = path / name
        if not file.is_file() or file.stat().st_size <= 0:
            raise ValueError(f"Checkpoint lacks required non-empty file: {file}")
        sizes[name] = file.stat().st_size
    return sizes


def mark_checkpoint(path: Path, precision: str, step: int) -> None:
    """Mark a checkpoint only after Trainer successfully finishes writing it."""
    state = read_json(path / "trainer_state.json")
    if state.get("global_step") != step:
        raise ValueError(f"Checkpoint step mismatch: {path}")
    write_json(
        path / CHECKPOINT_COMPLETE,
        {
            "schema_version": 1,
            "global_step": step,
            "file_sizes": checkpoint_sizes(path, precision),
        },
    )


def complete_checkpoint_state(path: Path, precision: str) -> dict[str, Any]:
    """Validate checkpoint marker, required files and step identity."""
    match = CHECKPOINT_PATTERN.fullmatch(path.name)
    if match is None or not path.is_dir():
        raise ValueError(f"Invalid checkpoint directory: {path}")
    marker = read_json(path / CHECKPOINT_COMPLETE)
    state = read_json(path / "trainer_state.json")
    step = int(match.group(1))
    max_steps = state.get("max_steps")
    if (
        marker.get("schema_version") != 1
        or step <= 0
        or marker.get("global_step") != step
        or state.get("global_step") != step
        or not isinstance(max_steps, int)
        or max_steps < step
        or marker.get("file_sizes") != checkpoint_sizes(path, precision)
    ):
        raise ValueError(f"Incomplete or inconsistent checkpoint: {path}")
    return state


def latest_checkpoint(output_dir: Path, precision: str) -> tuple[Path, dict[str, Any]]:
    """Select the highest-step complete checkpoint with an available best model."""
    directory = output_dir / "checkpoints"
    candidates = []
    if directory.is_dir():
        candidates = [
            path
            for path in directory.iterdir()
            if path.is_dir() and CHECKPOINT_PATTERN.fullmatch(path.name)
        ]
    candidates.sort(key=lambda path: int(path.name.split("-")[-1]), reverse=True)
    for path in candidates:
        try:
            state = complete_checkpoint_state(path, precision)
            best_name = state.get("best_model_checkpoint")
            if best_name:
                best = Path(best_name).resolve()
                if best.parent != directory.resolve():
                    raise ValueError("Best checkpoint is outside the run directory.")
                complete_checkpoint_state(best, precision)
            return path, state
        except (OSError, ValueError, TypeError):
            continue
    raise ValueError(
        f"No fully written resumable checkpoint in {directory}. "
        "Start a new run if training stopped before the first completed checkpoint."
    )


def quarantine_incomplete_checkpoints(
    output_dir: Path,
    precision: str,
    resume_step: int | None = None,
) -> None:
    """Preserve partial or superseded snapshots outside Trainer's checkpoint rotation."""
    directory = output_dir / "checkpoints"
    for path in list(directory.iterdir()):
        if not path.is_dir() or CHECKPOINT_PATTERN.fullmatch(path.name) is None:
            continue
        try:
            state = complete_checkpoint_state(path, precision)
            if resume_step is not None and state["global_step"] > resume_step:
                raise ValueError("Checkpoint is newer than the safe resume point.")
        except (OSError, ValueError, TypeError):
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            path.rename(directory / f"interrupted-{path.name}-{suffix}")


def checkpoint_callback(interval: int, precision: str) -> Any:
    """Add mid-epoch snapshots without paying for full validation at each snapshot."""
    from transformers import TrainerCallback

    class ResumableCheckpoint(TrainerCallback):
        """Mark completed snapshots and reserve epoch-end evaluation for Trainer."""

        def on_step_end(self, args, state, control, **kwargs):
            epoch_end = state.epoch is not None and math.isclose(
                state.epoch, round(state.epoch), abs_tol=1e-9
            )
            if (
                interval > 0
                and state.global_step > 0
                and state.global_step % interval == 0
                and state.global_step < state.max_steps
                and not epoch_end
            ):
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if args.should_save:
                path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                mark_checkpoint(path, precision, state.global_step)
            return control

    return ResumableCheckpoint()
