"""Fine-tune XLM-RoBERTa and persist the best validation checkpoint."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .checkpoints import (
    RUN_COMPLETE,
    RUN_CONFIG,
    checkpoint_callback,
    latest_checkpoint,
    load_run,
    quarantine_incomplete_checkpoints,
    run_metadata,
    write_json,
)
from .config import TrainConfig
from .data import load_splits, select_subset
from .labels import ID2LABEL, IGNORE_INDEX, LABEL2ID, decode_label
from .metrics import span_metrics
from .runtime import (
    load_fast_tokenizer,
    resolve_device,
    resolve_precision,
    save_manifest,
    validate_max_length,
    validate_model_length,
)
from .tokenization import tokenize_split


def reconstruct_sequences(
    predictions: Any, labels: Any, sentence_ids: list[int], word_counts: list[int]
) -> tuple[list[list[str]], list[list[str]]]:
    """Reassemble masked window predictions into complete original sentences."""
    if len(predictions) != len(labels) or len(labels) != len(sentence_ids):
        raise ValueError("Prediction, label and window counts differ.")
    gold: list[list[str]] = [[] for _ in word_counts]
    predicted: list[list[str]] = [[] for _ in word_counts]
    for pred, lab, sentence_id in zip(predictions, labels, sentence_ids, strict=True):
        if not 0 <= sentence_id < len(word_counts):
            raise ValueError("Invalid validation sentence ID.")
        for p, label in zip(pred, lab, strict=True):
            if int(label) != IGNORE_INDEX:
                gold[sentence_id].append(decode_label(int(label)))
                predicted[sentence_id].append(decode_label(int(p)))
    if [len(sentence) for sentence in gold] != word_counts:
        raise ValueError("Validation alignment lost or duplicated at least one word.")
    return gold, predicted


def preprocess_logits(logits: Any, labels: Any) -> Any:
    """Reduce logits before Trainer stores them to limit evaluation memory."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def build_compute_metrics(sentence_ids: list[int], word_counts: list[int]) -> Any:
    """Create a Trainer callback that scores complete sentence-level entities."""

    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        """Unmask predictions and return micro precision, recall and F1."""
        predictions = eval_prediction.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        if predictions.ndim == 3:
            predictions = predictions.argmax(axis=-1)
        gold, predicted = reconstruct_sequences(
            predictions, eval_prediction.label_ids, sentence_ids, word_counts
        )
        scores = span_metrics(gold, predicted)
        return {name: float(scores[name]) for name in ("precision", "recall", "f1")}

    return compute_metrics


def train_model(
    config: TrainConfig,
    splits: dict[str, Any] | None = None,
    *,
    callbacks: tuple[Any, ...] = (),
) -> Path:
    """Start a new, resumable training run without overwriting previous artifacts."""
    output_dir = Path(config.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {output_dir}. Choose a new path."
        )
    return _train(config, splits, callbacks=callbacks)


def resume_training(
    output_dir: Path,
    splits: dict[str, Any] | None = None,
    *,
    callbacks: tuple[Any, ...] = (),
) -> Path:
    """Resume the newest fully saved checkpoint using its original run settings."""
    config, metadata = load_run(Path(output_dir))
    checkpoint, state = latest_checkpoint(Path(config.output_dir), config.precision)
    return _train(
        config,
        splits,
        resume=(checkpoint, state, metadata),
        callbacks=callbacks,
    )


def _train(
    config: TrainConfig,
    splits: dict[str, Any] | None = None,
    *,
    resume: tuple[Path, dict[str, Any], dict[str, Any]] | None = None,
    callbacks: tuple[Any, ...] = (),
) -> Path:
    """Train on the train split, select on validation F1, and save the model.

    The optional splits argument supports offline tests using injected datasets.
    The final test split is never used during checkpoint selection.
    """
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        EarlyStoppingCallback,
        Trainer,
        TrainerState,
        TrainingArguments,
        set_seed,
    )

    output_dir = Path(config.output_dir).resolve()
    device = resolve_device(config.device)
    precision = resolve_precision(device, config.precision)
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one visible CUDA GPU for resumable training.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Resumable training supports a single process only.")
    set_seed(config.seed)

    raw = (
        splits
        if splits is not None
        else load_splits(
            ("train", "validation"), config.dataset_id, config.dataset_config
        )
    )
    from .data_quality import select_training

    train_raw = select_training(raw["train"], config)
    val_raw = select_subset(
        raw["validation"],
        config.validation_limit,
        config.seed if config.sample_seed is None else config.sample_seed,
    )
    if not len(train_raw) or not len(val_raw):
        raise ValueError("Training and validation datasets must be non-empty.")
    metadata = run_metadata(config, device, precision, train_raw, val_raw)
    source = config.model_checkpoint
    completed_checkpoint = False
    resumed_step = 0
    if resume is not None:
        checkpoint, state, previous_metadata = resume
        if metadata != previous_metadata:
            raise ValueError(
                "Training settings, dependencies or ordered train/validation data changed."
            )
        resumed_step = state["global_step"]
        completed_checkpoint = resumed_step == state["max_steps"]
        # Early stopping callback state is persisted by Transformers. A resumed
        # checkpoint at patience exhaustion must export the best model instead
        # of taking more optimization steps.
        if config.early_stopping_patience:
            callback_state = state.get("stateful_callbacks", {}).get(
                "EarlyStoppingCallback", {}
            )
            if isinstance(callback_state, dict):
                counter = callback_state.get("attributes", {}).get(
                    "early_stopping_patience_counter", 0
                )
                completed_checkpoint = completed_checkpoint or (
                    counter >= config.early_stopping_patience
                )
        source = str(checkpoint)
        print(f"Resuming training from {checkpoint} (step {resumed_step}).")
        if completed_checkpoint:
            if not state.get("best_model_checkpoint"):
                raise ValueError(
                    "Final checkpoint has no validation-selected best model."
                )
            source = state["best_model_checkpoint"]
    # Adapter checkpoints do not contain a full encoder; restore the original
    # initialization and attach the saved adapter before Trainer restores state.
    adapter_source = Path(source) if config.lora_rank and resume is not None else None
    if config.lora_rank:
        source = config.model_checkpoint
    tokenizer = load_fast_tokenizer(source)
    validate_max_length(tokenizer, config.max_length)
    model = AutoModelForTokenClassification.from_pretrained(
        source,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    validate_model_length(model.config, config.max_length)
    from .adapters import apply_lora, parameter_counts

    if config.lora_rank:
        model = apply_lora(model, config, adapter_source)
    parameters = parameter_counts(model)
    train_encoded = tokenize_split(train_raw, tokenizer, config.max_length)
    val_encoded = tokenize_split(val_raw, tokenizer, config.max_length)
    compute_metrics = build_compute_metrics(
        list(val_encoded["sentence_id"]), [len(words) for words in val_raw["tokens"]]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume is None:
        write_json(output_dir / RUN_CONFIG, metadata)
    else:
        quarantine_incomplete_checkpoints(output_dir, precision, resumed_step)
    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        save_only_model=False,
        ignore_data_skip=False,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.epochs,
        weight_decay=config.weight_decay,
        lr_scheduler_type=config.scheduler,
        warmup_ratio=config.warmup_ratio,
        restore_callback_states_from_checkpoint=bool(config.early_stopping_patience),
        max_grad_norm=1.0,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        use_cpu=device == "cpu",
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        seed=config.seed,
        data_seed=config.seed,
        report_to="none",
        save_safetensors=True,
    )
    trainer_class = Trainer
    trainer_options = {}
    if config.misc_loss_weight != 1.0:
        from .losses import misc_weighted_trainer

        trainer_class = misc_weighted_trainer()
        trainer_options["misc_loss_weight"] = config.misc_loss_weight
    elif config.focal_gamma:
        from .losses import focal_trainer

        trainer_class = focal_trainer()
        trainer_options["focal_gamma"] = config.focal_gamma
    training_callbacks = [checkpoint_callback(config.checkpoint_steps, precision)]
    if config.early_stopping_patience:
        training_callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience
            )
        )
    trainer = trainer_class(
        **trainer_options,
        model=model,
        args=args,
        train_dataset=train_encoded.remove_columns("sentence_id"),
        eval_dataset=val_encoded.remove_columns("sentence_id"),
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits,
        callbacks=[*training_callbacks, *callbacks],
    )
    if completed_checkpoint:
        # A disconnect after the final checkpoint but before export needs no more updates.
        trainer.state = TrainerState.load_from_json(
            str(checkpoint / "trainer_state.json")
        )
    elif resume is not None:
        trainer.train(resume_from_checkpoint=str(checkpoint))
    else:
        trainer.train()
    model_dir = output_dir / "model"
    # Evaluate before merging adapters; the exported model is a normal
    # Transformers checkpoint and needs no PEFT dependency at inference time.
    if config.lora_rank:
        report = trainer.evaluate()
        model_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.merge_and_unload().save_pretrained(str(model_dir))
    else:
        trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    save_manifest(
        model_dir,
        {
            **asdict(config),
            "output_dir": str(output_dir),
            "device": device,
            "precision": precision,
            "language": "en",
            "train_sentences": len(train_raw),
            "validation_sentences": len(val_raw),
            "resumed_from_step": resumed_step,
            "parameter_counts": parameters,
        },
    )
    trainer.state.save_to_json(str(output_dir / "trainer_state.json"))
    if not config.lora_rank:
        report = trainer.evaluate()
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_json(
        output_dir / RUN_COMPLETE,
        {
            "global_step": trainer.state.global_step,
            "resumed_from_step": resumed_step,
            "model": str(model_dir),
        },
    )
    return model_dir
