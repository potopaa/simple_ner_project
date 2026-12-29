"""Independent command-line entry points for all notebook workflows."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_DATASET,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT,
    DEFAULT_SEED,
    TrainConfig,
)
from .data import load_splits, select_subset

MODEL_PATH = DEFAULT_OUTPUT / "model"


def _dataset_options(parser: argparse.ArgumentParser) -> None:
    """Add the common WikiNEuRal dataset settings."""
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--dataset-config", default=DEFAULT_DATASET_CONFIG)


def _model_options(parser: argparse.ArgumentParser) -> None:
    """Add saved-model, device and token-window settings."""
    parser.add_argument(
        "--model", type=Path, default=MODEL_PATH, help="Saved model directory."
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--max-length", type=int, help="Override the saved token window length."
    )
    parser.add_argument("--decoder", choices=("argmax", "bio", "crf"), default="argmax")
    parser.add_argument(
        "--crf-state", type=Path, help="Verified frozen-emission CRF JSON."
    )


def _sample_options(parser: argparse.ArgumentParser, default_limit: int) -> None:
    """Add subset and batch settings for repeatable test workflows."""
    parser.add_argument(
        "--limit", type=int, default=default_limit, help="Zero uses the full split."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=64)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI without importing heavyweight ML or API libraries."""
    parser = argparse.ArgumentParser(
        prog="simple-ner",
        description="Train and use XLM-RoBERTa for English WikiNEuRal NER.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="Inspect dataset counts and an annotated example."
    )
    _dataset_options(inspect)
    inspect.add_argument(
        "--split", choices=("train", "validation", "test"), default="train"
    )
    inspect.add_argument("--limit", type=int, default=0)
    inspect.add_argument("--seed", type=int, default=DEFAULT_SEED)

    tokenize = commands.add_parser(
        "tokenize", help="Inspect subword tokenization and BIO alignment."
    )
    tokenize.add_argument("--checkpoint", default=DEFAULT_MODEL)
    tokenize.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    tokenize.add_argument("--words", nargs="+", help="Custom pre-tokenized sentence.")
    tokenize.add_argument(
        "--labels", nargs="+", help="Optional BIO labels for custom words."
    )

    train = commands.add_parser(
        "train", help="Fine-tune and save the best validation model."
    )
    _dataset_options(train)
    train.add_argument("--checkpoint", default=DEFAULT_MODEL)
    train.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    train.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    train.add_argument(
        "--train-limit", type=int, default=3000, help="Zero uses all training rows."
    )
    train.add_argument(
        "--validation-limit", type=int, default=0, help="Zero uses all validation rows."
    )
    train.add_argument("--epochs", type=float, default=3.0)
    train.add_argument("--train-batch-size", type=int, default=16)
    train.add_argument("--eval-batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument(
        "--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto"
    )

    train.add_argument(
        "--checkpoint-steps",
        type=int,
        default=500,
        help="Save resumable state every N optimizer steps; zero saves only at epoch end.",
    )

    train.add_argument(
        "--misc-loss-weight",
        type=float,
        default=1.0,
        help="Training loss weight for B-MISC and I-MISC; 1.0 keeps standard loss.",
    )

    train.add_argument("--focal-gamma", type=float, default=0.0)
    train.add_argument("--scheduler", default="linear")
    train.add_argument("--warmup-ratio", type=float, default=0.0)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--early-stopping-patience", type=int, default=0)
    train.add_argument(
        "--sampling", choices=("random", "entity", "deduplicated"), default="random"
    )
    train.add_argument(
        "--sampling-entity", choices=("PER", "LOC", "ORG", "MISC"), default="MISC"
    )
    train.add_argument("--sampling-boost", type=float, default=2.0)
    train.add_argument("--lora-rank", type=int, default=0)
    train.add_argument("--lora-alpha", type=int, default=16)
    train.add_argument("--sample-seed", type=int)
    resume = commands.add_parser(
        "resume", help="Resume the latest complete checkpoint."
    )
    resume.add_argument("--output-dir", required=True, type=Path)

    evaluate = commands.add_parser(
        "evaluate", help="Evaluate the saved model on the test split."
    )
    _model_options(evaluate)
    _dataset_options(evaluate)
    _sample_options(evaluate, 0)

    analyze = commands.add_parser(
        "analyze-errors", help="Diagnose NER errors on labeled data without training."
    )
    _model_options(analyze)
    _dataset_options(analyze)
    _sample_options(analyze, 0)
    analyze.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Use validation for improvements; reserve test for final evaluation.",
    )
    analyze.add_argument(
        "--max-examples",
        type=int,
        default=3,
        help="Example cap per error category and focal type; zero omits text.",
    )

    predict = commands.add_parser(
        "predict", help="Extract entities from one or more texts."
    )
    _model_options(predict)
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--text", action="append", help="Repeat this option for multiple texts."
    )
    source.add_argument(
        "--file", type=Path, help="UTF-8 text file; one document per non-empty line."
    )

    benchmark = commands.add_parser(
        "benchmark", help="Measure FP32 and CUDA mixed-precision performance."
    )
    _model_options(benchmark)
    _dataset_options(benchmark)
    _sample_options(benchmark, 600)
    benchmark.add_argument("--repeats", type=int, default=3)

    compare = commands.add_parser(
        "compare", help="Score a fixed sample using a local NER model."
    )
    _model_options(compare)
    _dataset_options(compare)
    compare.add_argument("--sample-size", type=int, default=40)
    compare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    compare.add_argument("--batch-size", type=int, default=32)
    compare.add_argument(
        "--entities-only", action="store_true", help="Sample only gold-positive rows."
    )
    compare.add_argument(
        "--repeatability-runs",
        type=int,
        default=0,
        help="Zero disables; N >= 2 performs N extra local runs.",
    )

    cost = commands.add_parser(
        "cost", help="Estimate variable monthly costs using measured inputs."
    )
    cost.add_argument("--monthly-texts", type=int, default=1_000_000)
    for option in (
        "sentences-per-second",
        "compute-price-per-hour",
    ):
        cost.add_argument(f"--{option}", type=float, required=True)
    return parser


def _get_test(args: argparse.Namespace) -> Any:
    """Load the held-out English split for evaluation and comparisons."""
    return load_splits(("test",), args.dataset, args.dataset_config)["test"]


def _get_predictor(args: argparse.Namespace) -> Any:
    """Restore a predictor independently of training state."""
    from .inference import NERPredictor

    predictor = NERPredictor.load(args.model, args.device, args.max_length)
    state = None
    if args.decoder == "crf":
        from .artifacts import file_identity
        from .checkpoints import read_json

        if args.crf_state is None:
            raise ValueError("--decoder crf requires --crf-state.")
        state = read_json(args.crf_state)
        if state.get("model_weights") != file_identity(
            args.model / "model.safetensors"
        ):
            raise ValueError("CRF was trained for a different model.")
    elif args.crf_state is not None:
        raise ValueError("--crf-state requires --decoder crf.")
    predictor.set_decoder(args.decoder, state)
    return predictor


def dispatch(args: argparse.Namespace) -> Any:
    """Execute a selected workflow and return a JSON-serializable result."""
    if args.command == "cost":
        from .cost import estimate_costs

        return estimate_costs(**{k: v for k, v in vars(args).items() if k != "command"})
    if args.command == "inspect":
        from .data import inspect_split

        split = load_splits((args.split,), args.dataset, args.dataset_config)[
            args.split
        ]
        return inspect_split(select_subset(split, args.limit, args.seed))
    if args.command == "tokenize":
        from .runtime import load_fast_tokenizer
        from .tokenization import inspect_tokenization

        if args.words is None and args.labels is not None:
            raise ValueError("--labels requires --words.")
        words = args.words or [
            "Stratika",
            "opened",
            "an",
            "office",
            "in",
            "London",
            ".",
        ]
        labels = (
            args.labels
            if args.words is not None
            else [
                "B-ORG",
                "O",
                "O",
                "O",
                "O",
                "B-LOC",
                "O",
            ]
        )
        tokenizer = load_fast_tokenizer(args.checkpoint)
        return inspect_tokenization(tokenizer, words, labels, args.max_length)
    if args.command == "train":
        from .training import train_model

        config = TrainConfig(
            model_checkpoint=args.checkpoint,
            output_dir=args.output_dir,
            dataset_id=args.dataset,
            dataset_config=args.dataset_config,
            max_length=args.max_length,
            train_limit=args.train_limit,
            validation_limit=args.validation_limit,
            epochs=args.epochs,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device=args.device,
            precision=args.precision,
            checkpoint_steps=args.checkpoint_steps,
            misc_loss_weight=args.misc_loss_weight,
            focal_gamma=args.focal_gamma,
            scheduler=args.scheduler,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            early_stopping_patience=args.early_stopping_patience,
            sampling=args.sampling,
            sampling_entity=args.sampling_entity,
            sampling_boost=args.sampling_boost,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            sample_seed=args.sample_seed,
        )
        return {"saved_model": str(train_model(config))}
    if args.command == "resume":
        from .training import resume_training

        return {"saved_model": str(resume_training(args.output_dir))}
    if args.command == "compare":
        from .comparison import compare_models

        return compare_models(
            _get_predictor(args),
            _get_test(args),
            args.sample_size,
            args.seed,
            args.batch_size,
            args.entities_only,
            args.repeatability_runs,
        )
    predictor = _get_predictor(args)
    if args.command == "predict":
        texts = (
            args.text
            if args.text is not None
            else [
                line
                for line in args.file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        )
        return [
            {"text": text, "entities": predictor.extract_entities(text)}
            for text in texts
        ]
    if args.command == "analyze-errors":
        from .checkpoints import dataset_digest, source_digest
        from .error_analysis import analyze_model

        if args.max_examples < 0:
            raise ValueError("--max-examples cannot be negative.")
        dataset = load_splits((args.split,), args.dataset, args.dataset_config)[
            args.split
        ]
        selected = select_subset(dataset, args.limit, args.seed)
        result = analyze_model(predictor, selected, args.batch_size, args.max_examples)
        result["analysis_config"] = {
            "dataset_id": args.dataset,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "limit": args.limit,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "device": predictor.device,
            "precision": "fp32",
            "decoder": predictor.decoder,
            "max_length": predictor.max_length,
            "selected_data": dataset_digest(selected),
            "python_source_sha256": source_digest(),
        }
        return result
    test = select_subset(_get_test(args), args.limit, args.seed)
    if args.command == "evaluate":
        from .evaluation import evaluate_model

        return evaluate_model(predictor, test, args.batch_size)
    if args.command == "benchmark":
        from .benchmark import benchmark_modes

        return benchmark_modes(predictor, test["tokens"], args.batch_size, args.repeats)
    raise ValueError(f"Unknown command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI, emitting JSON results and readable configuration errors."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0
