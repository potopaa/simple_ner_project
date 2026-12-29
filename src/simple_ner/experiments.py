"""Run reproducible NER experiments; no notebook-specific business logic."""

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .artifacts import export_model, file_identity, report_archive, verify_files
from .checkpoints import (
    dataset_digest,
    dependency_versions,
    read_json,
    source_digest,
    write_json,
)
from .config import TrainConfig
from .data import gold_tags, load_splits, select_subset
from .data_quality import audit_dataset, select_training, training_overlap

GPU_KINDS = {"train", "decode", "crf", "optimize"}


def load_plan(path: Path) -> dict[str, Any]:
    """Load the versioned experiment registry and validate all training profiles."""
    plan = read_json(path)
    if plan.get("schema_version") != 1:
        raise ValueError("Unsupported experiment registry schema.")
    evidence = read_json(path.parent.parent / "results/improve_01.json")
    fields = {
        "reference_run": "model_run",
        "reference_config": "training_configuration",
        "reference_dependencies": "training_dependencies",
        "reference_train": "training_data",
        "reference_validation": "validation_data",
        "reference_metrics": "metrics",
    }
    if any(plan[key] != evidence[value] for key, value in fields.items()):
        raise ValueError(
            "Experiment registry control differs from historical evidence."
        )
    if (
        plan["reference_model_weights"]
        != evidence["model_export_manifest"]["files"]["model/model.safetensors"]
    ):
        raise ValueError(
            "Reference model fingerprint differs from historical evidence."
        )
    if plan["profiles"]["improve_02"]["changes"] != {"misc_loss_weight": 1.5}:
        raise ValueError("IMPROVE-02 must preserve the prespecified MISC-only change.")
    for name, profile in plan["profiles"].items():
        if not re.fullmatch(r"[a-z0-9_]+", name) or not re.fullmatch(
            r"[a-z0-9_]+", profile["run_name"]
        ):
            raise ValueError("Unsafe profile or run name.")
        if profile["kind"] not in GPU_KINDS | {"int8"}:
            raise ValueError("Unknown profile kind.")
        TrainConfig(**{**plan["reference_config"], **profile["changes"]})
    return plan


def config_for(
    plan: dict[str, Any], profile: dict[str, Any], output: Path
) -> TrainConfig:
    """Resolve one immutable candidate configuration from the fixed control."""
    return TrainConfig(
        **{**plan["reference_config"], **profile["changes"], "output_dir": output}
    )


def environment(plan: dict[str, Any], device: str, *, strict: bool) -> dict[str, Any]:
    """Record live hardware and reject non-comparable GPU setups before training."""
    import torch

    current = dependency_versions()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No GPU: select the Colab GPU runtime and retry later.")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    if strict:
        expected = {
            k: v for k, v in plan["reference_dependencies"].items() if k != "simple-ner"
        }
        if gpu != "Tesla T4" or any(current.get(k) != v for k, v in expected.items()):
            raise RuntimeError(
                "GPU/dependencies differ from IMPROVE-01. "
                "Recreate the reference runtime; do not replace CUDA torch."
            )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "gpu": gpu,
        "cuda": torch.version.cuda,
        "dependencies": current,
        "python_source_sha256": source_digest(),
    }


def preflight(project: Path, profile: dict[str, Any]) -> None:
    """Execute actual offline tests before a long run; fail on skipped required tests."""
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    targets = [
        "test_core",
        "test_checkpoints",
        "test_error_analysis",
        "test_weighted_loss",
        "test_experiments",
        "test_integration",
    ]
    # PEFT tests are separate and required only for the optional adapter profile.
    if profile["changes"].get("lora_rank"):
        targets.append("test_peft")
    if profile["kind"] == "int8":
        targets.append("test_int8")
    script = (
        "import sys, unittest; "
        "suite=unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:]); "
        "r=unittest.TextTestRunner(verbosity=1).run(suite); "
        "sys.exit(int(not r.wasSuccessful() or not r.testsRun or bool(r.skipped)))"
    )
    subprocess.run(
        [sys.executable, "-c", script, *targets],
        cwd=project / "tests",
        env=env,
        check=True,
    )


def load_data(
    plan: dict[str, Any], config: TrainConfig
) -> tuple[dict[str, Any], Any, Any]:
    """Verify the fixed reference rows and return candidate train/validation."""
    raw = load_splits(("train", "validation"), config.dataset_id, config.dataset_config)
    reference = select_subset(
        raw["train"],
        plan["reference_config"]["train_limit"],
        plan["reference_config"]["seed"],
    )
    if dataset_digest(reference) != plan["reference_train"]:
        raise ValueError("Reference training rows changed.")
    selected = select_training(raw["train"], config)
    validation = select_subset(
        raw["validation"],
        config.validation_limit,
        config.seed if config.sample_seed is None else config.sample_seed,
    )
    if dataset_digest(validation) != plan["reference_validation"]:
        raise ValueError("Validation rows changed; comparison is invalid.")
    return raw, selected, validation


def diagnostics(predictor: Any, validation: Any, batch_size: int) -> dict[str, Any]:
    """Use the existing exact-span diagnostic implementation on fixed rows."""
    from .error_analysis import analyze_model

    result = analyze_model(predictor, validation, batch_size, max_examples=0)
    result["analysis_config"] = {
        "split": "validation",
        "precision": "fp32",
        "decoder": predictor.decoder,
        "selected_data": dataset_digest(validation),
        "batch_size": batch_size,
        "device": predictor.device,
        "max_length": predictor.max_length,
        "python_source_sha256": source_digest(),
    }
    return result


def compare_validation(
    plan: dict[str, Any], candidate: dict[str, Any], profile_id: str
) -> dict[str, Any]:
    """Apply the original IMPROVE-02 thresholds or the ordinary quality target."""
    if candidate["analysis_config"]["selected_data"] != plan["reference_validation"]:
        raise ValueError("Candidate validation rows are not comparable.")
    reference = plan["reference_metrics"]
    scores = candidate["metrics"]
    delta = {
        kind: {
            metric: scores[kind][metric] - reference[kind][metric]
            for metric in ("precision", "recall", "f1")
        }
        for kind in reference
    }
    criteria = {
        "micro_f1_gain_at_least_0_5pp": delta["ALL"]["f1"] >= 0.005,
        "other_type_f1_drop_at_most_1pp": all(
            delta[k]["f1"] >= -0.01 for k in ("PER", "LOC", "ORG", "MISC")
        ),
    }
    if profile_id == "improve_09":
        # PEFT is a quality/efficiency trade-off, not an ordinary quality gain.
        criteria["micro_f1_within_1pp"] = delta["ALL"]["f1"] >= -0.01
        del criteria["micro_f1_gain_at_least_0_5pp"]
    if profile_id == "improve_02":
        criteria.update(
            misc_recall_gain_at_least_1pp=delta["MISC"]["recall"] >= 0.01,
            misc_precision_drop_at_most_1pp=delta["MISC"]["precision"] >= -0.01,
            misc_f1_not_lower=delta["MISC"]["f1"] >= 0,
            misc_to_loc_alignments_reduced=candidate["span_alignment_matrix"]["MISC"][
                "LOC"
            ]
            < 207,
        )
    return {
        "reference": reference,
        "candidate": scores,
        "delta": delta,
        "criteria": criteria,
        "all_passed": all(criteria.values()),
        "decision": "eligible_for_review"
        if all(criteria.values())
        else "retain_control",
    }


def report_session(
    destination: Path, records: dict[str, Any], extra: dict[str, Path] | None = None
) -> Path:
    """Persist aggregate evidence and package a unique, small report."""
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = destination / "reports" / session
    folder.mkdir(parents=True, exist_ok=False)
    files = dict(extra or {})
    for name, record in records.items():
        path = folder / f"{name}.json"
        write_json(path, record)
        files[path.name] = path
    return report_archive(
        folder, files, f"Simple_NER_Results_{destination.name}_{session}.zip"
    )


def run_experiment(
    args: argparse.Namespace, plan: dict[str, Any], profile: dict[str, Any]
) -> Path:
    """Execute a single ablation, export verified artifacts and diagnose validation."""
    from .benchmark import benchmark_modes
    from .inference import NERPredictor
    from .optimization import compare_predictions, dynamic_int8
    from .training import resume_training, train_model

    kind = profile["kind"]
    device = "cpu" if kind == "int8" else "cuda"
    hardware = environment(plan, device, strict=device == "cuda")
    destination = args.drive_runs / profile["run_name"]
    local = args.local_root / profile["run_name"]
    config = config_for(plan, profile, local)
    reference_dir = args.drive_runs / plan["reference_run"]
    reference_model = reference_dir / "model"
    if not (reference_model / "model.safetensors").is_file():
        raise FileNotFoundError(f"Preserve the IMPROVE-01 model: {reference_model}")
    if (
        file_identity(reference_model / "model.safetensors")
        != plan["reference_model_weights"]
    ):
        raise ValueError("IMPROVE-01 model differs from the measured reference.")
    if device == "cuda" and args.profile != "control_check":
        checks = sorted(
            (args.drive_runs / "_control_v140").glob("reports/*/control_check.json")
        )
        if not checks:
            raise ValueError(
                "Run control_check on the refactored FP32 evaluator first."
            )
        control = read_json(checks[-1])
        if (
            not control.get("passed")
            or control.get("source_sha256") != source_digest()
            or control.get("validation_data") != plan["reference_validation"]
            or control.get("reference_weights") != plan["reference_model_weights"]
        ):
            raise ValueError(
                "Control parity failed or source changed; rerun control_check in export mode."
            )
    if kind == "train":
        if not args.confirm_storage:
            raise ValueError(
                "Check Drive quota and confirm at least 2 GiB free for a model."
            )
        if args.mode in {"new", "resume"}:
            if (
                destination.exists()
                or destination.with_name(destination.name + ".partial").exists()
            ):
                raise FileExistsError(
                    "A Drive export exists; select export instead of retraining."
                )
            required_gib = 20 if args.mode == "new" else 10
            if shutil.disk_usage(args.local_root.parent).free < required_gib * 1024**3:
                raise OSError("Insufficient local disk for checkpoints and model.")
            if args.mode == "new" and local.exists() and any(local.iterdir()):
                raise FileExistsError(
                    "Local training already exists; use resume or export."
                )
        elif not (local / "run_complete.json").is_file() and not destination.exists():
            raise FileNotFoundError("No completed run to export.")
    elif args.mode == "resume":
        raise ValueError(
            "Non-training experiments have no encoder checkpoint; use export to retry."
        )
    elif destination.exists() and args.mode != "export":
        raise FileExistsError(
            f"Non-training report directory exists: {destination}; use export to retry."
        )

    preflight(args.project, profile)
    raw, train, validation = load_data(plan, config)
    inspection = {
        "selected_train": dataset_digest(train),
        "validation": dataset_digest(validation),
        "train_audit": audit_dataset(train),
        "validation_overlap": training_overlap(train, validation),
    }
    if (
        config.sampling == "random"
        and config.train_limit == 10000
        and (inspection["selected_train"] != plan["reference_train"])
    ):
        raise ValueError("Fixed control training data changed.")
    records = {
        "experiment": {
            "profile_id": args.profile,
            "profile": profile,
            "resolved_config": {**asdict(config), "output_dir": str(local)},
            "environment": hardware,
            "preflight": "passed",
        },
        "data_inspection": inspection,
    }
    extra = {}
    if kind == "train":
        if args.mode == "new":
            train_model(config, raw)
        elif args.mode == "resume":
            saved = read_json(local / "run_config.json")
            expected = {**asdict(config), "output_dir": str(local.resolve())}
            if saved["config"] != expected:
                raise ValueError(
                    "Resume configuration differs from the selected profile."
                )
            resume_training(local, raw)
        if (local / "run_complete.json").is_file():
            metadata = read_json(local / "run_config.json")
            if metadata["train_data"] != inspection["selected_train"] or (
                metadata["validation_data"] != plan["reference_validation"]
            ):
                raise ValueError("Training fingerprints disagree.")
            if metadata["config"] != {
                **asdict(config),
                "output_dir": str(local.resolve()),
            }:
                raise ValueError(
                    "Completed local configuration differs from the profile."
                )
            state = read_json(local / "trainer_state.json")
            if args.profile == "improve_02" and not (
                state["global_step"] == state["max_steps"] == 3753
            ):
                raise ValueError(
                    "IMPROVE-02 must complete the prespecified 3,753 steps."
                )
            export_model(local, destination)
        else:
            manifest = read_json(destination / "export_manifest.json")
            verify_files(destination, manifest["files"])
            metadata = read_json(destination / "run_config.json")
            if metadata["config"] != {
                **asdict(config),
                "output_dir": str(local.resolve()),
            }:
                raise ValueError("Exported configuration differs from the profile.")
            if metadata["train_data"] != inspection["selected_train"] or (
                metadata["validation_data"] != plan["reference_validation"]
            ):
                raise ValueError("Saved training fingerprints disagree.")
        for name in (
            "run_config.json",
            "run_complete.json",
            "trainer_state.json",
            "validation_metrics.json",
            "export_manifest.json",
        ):
            extra[name] = destination / name
        extra["ner_config.json"] = destination / "model/ner_config.json"
        model_path = destination / "model"
    else:
        destination.mkdir(parents=True, exist_ok=args.mode == "export")
        model_path = reference_model
    # Release any training model/optimizer objects before loading the exported encoder.
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
    predictor = NERPredictor.load(model_path, device)
    records["experiment"]["model"] = str(model_path)
    records["experiment"]["model_weights"] = file_identity(
        model_path / "model.safetensors"
    )
    if kind == "decode":
        predictor.set_decoder(profile["decoder"])
    elif kind == "crf":
        from .decoding import fit_crf

        crf_path = destination / "crf.json"
        if crf_path.is_file():
            crf = read_json(crf_path)
            if (
                crf["model_weights"] != records["experiment"]["model_weights"]
                or crf["training_data"] != inspection["selected_train"]
            ):
                raise ValueError("Existing CRF is incompatible with this experiment.")
        else:
            scores = predictor.predict_word_scores(
                train["tokens"], config.eval_batch_size
            )
            crf = fit_crf(scores, gold_tags(train), seed=config.seed, **profile["crf"])
            crf["model_weights"] = records["experiment"]["model_weights"]
            crf["training_data"] = inspection["selected_train"]
            write_json(crf_path, crf)
        extra["crf.json"] = destination / "crf.json"
        predictor.set_decoder("crf", crf)
    if kind in {"optimize", "int8"}:
        from .benchmark import run_benchmark

        sample = select_subset(validation, 600, 42)
        candidate = dynamic_int8(predictor) if kind == "int8" else predictor
        precision = "fp32" if kind == "int8" else "fp16"
        records["parity"] = compare_predictions(
            predictor, candidate, sample, 16, precision
        )
        records["benchmark"] = (
            {
                "reference": run_benchmark(predictor, sample["tokens"], 16, 3),
                "candidate": run_benchmark(candidate, sample["tokens"], 16, 3),
            }
            if kind == "int8"
            else benchmark_modes(predictor, sample["tokens"], 16, 3)
        )
        records["benchmark"]["selected_data"] = dataset_digest(sample)
        parity = records["parity"]
        if kind == "int8":
            speedup = (
                records["benchmark"]["candidate"]["sentences_per_second"]
                / records["benchmark"]["reference"]["sentences_per_second"]
            )
        else:
            speedup = records["benchmark"]["mixed_precision_speedup"]
        records["optimization_decision"] = {
            "f1_delta": parity["candidate"]["ALL"]["f1"]
            - parity["reference"]["ALL"]["f1"],
            "throughput_speedup": speedup,
            "criteria": {
                "f1_drop_at_most_0_5pp": parity["candidate"]["ALL"]["f1"]
                >= parity["reference"]["ALL"]["f1"] - 0.005,
                "speedup_at_least_10pct": speedup >= 1.1,
            },
        }
    else:
        analysis = diagnostics(predictor, validation, config.eval_batch_size)
        records["error_analysis"] = analysis
        if args.profile == "control_check":
            differences = [
                abs(analysis["metrics"][kind][metric] - scores[metric])
                for kind, scores in plan["reference_metrics"].items()
                for metric in ("precision", "recall", "f1")
            ]
            records["control_check"] = {
                "passed": max(differences) <= 0.0001,
                "maximum_absolute_difference": max(differences),
                "tolerance": 0.0001,
                "source_sha256": source_digest(),
                "validation_data": dataset_digest(validation),
                "reference_weights": records["experiment"]["model_weights"],
            }
            print(json.dumps(records["control_check"], indent=2))
            return report_session(destination, records, extra)
        records["comparison"] = compare_validation(plan, analysis, args.profile)
        if config.lora_rank:
            counts = read_json(model_path / "ner_config.json")["parameter_counts"]
            criteria = records["comparison"]["criteria"]
            criteria["trainable_fraction_at_most_10pct"] = (
                counts["trainable"] / counts["total"] <= 0.10
            )
            records["comparison"]["parameter_counts"] = counts
            records["comparison"]["all_passed"] = all(criteria.values())
            records["comparison"]["decision"] = (
                "eligible_for_review" if all(criteria.values()) else "retain_control"
            )
        print(json.dumps(records["comparison"], indent=2))
    return report_session(destination, records, extra)


def audit(args: argparse.Namespace, plan: dict[str, Any]) -> Path:
    """Inspect train/validation data without GPU or model downloads."""
    config = TrainConfig(**plan["reference_config"])
    _, train, validation = load_data(plan, config)
    records = {
        "audit": {
            "train": audit_dataset(train),
            "validation": audit_dataset(validation),
            "overlap": training_overlap(train, validation),
            "train_identity": dataset_digest(train),
            "validation_identity": dataset_digest(validation),
        }
    }
    return report_session(args.drive_runs / "_data_audit", records)


def summarize(root: Path, plan: dict[str, Any]) -> Path:
    """Aggregate saved validation results and seed replicates; never load test."""
    rows = [
        {
            "profile_id": "improve_01",
            "run_name": plan["reference_run"],
            "seed": 42,
            "metrics": plan["reference_metrics"],
            "status": "measured_control",
        }
    ]
    groups: dict[str, list[float]] = {}
    for folder in sorted(root.glob("*/reports/*")):
        if (
            not (folder / "comparison.json").is_file()
            or not (folder / "experiment.json").is_file()
        ):
            continue
        experiment = read_json(folder / "experiment.json")
        comparison = read_json(folder / "comparison.json")
        analysis = read_json(folder / "error_analysis.json")
        if analysis["analysis_config"]["selected_data"] != plan["reference_validation"]:
            raise ValueError(f"Non-comparable result: {folder}")
        config = experiment["resolved_config"]
        row = {
            "profile_id": experiment["profile_id"],
            "run_name": folder.parent.parent.name,
            "seed": config["seed"],
            "metrics": comparison["candidate"],
            "criteria": comparison["criteria"],
            "decision": comparison["decision"],
            "report_directory": str(folder),
            "training_data": read_json(folder / "data_inspection.json")[
                "selected_train"
            ],
        }
        # Multiple reports of one completed run are retries, not independent seeds.
        rows = [r for r in rows if r["run_name"] != row["run_name"]]
        rows.append(row)
    for row in rows:
        if row.get("profile_id") == "improve_01":
            continue
        key = row["profile_id"] + ":" + row["training_data"]["sha256"]
        groups.setdefault(key, []).append(row["metrics"]["ALL"]["f1"])
    variability = {
        key: {
            "n_runs": len(values),
            "mean_f1": mean(values),
            "sample_sd_f1": stdev(values) if len(values) > 1 else None,
        }
        for key, values in groups.items()
    }
    return report_session(
        root / "_summary", {"summary": {"rows": rows, "seed_groups": variability}}
    )


def freeze_candidate(args: argparse.Namespace, plan: dict[str, Any]) -> Path:
    """Draft an immutable-model selection for explicit review before held-out test."""
    if not args.selected_run or not re.fullmatch(r"[a-zA-Z0-9_]+", args.selected_run):
        raise ValueError("Specify a valid --selected-run model directory.")
    decoder = args.selected_decoder
    root = args.drive_runs
    models = []
    for label, name in (
        ("baseline", "xlmr_wikineural_baseline_recovered_01"),
        ("improve_01", plan["reference_run"]),
        ("selected", args.selected_run),
    ):
        if any(
            item["run_name"] == name
            and item["decoder"] == (decoder if label == "selected" else "argmax")
            for item in models
        ):
            continue
        item = {
            "label": label,
            "run_name": name,
            "weights": file_identity(root / name / "model/model.safetensors"),
            "decoder": decoder if label == "selected" else "argmax",
        }
        if item["decoder"] == "crf":
            if not args.selected_crf_run or not re.fullmatch(
                r"[a-zA-Z0-9_]+", args.selected_crf_run
            ):
                raise ValueError("Specify --selected-crf-run.")
            path = root / args.selected_crf_run / "crf.json"
            if read_json(path)["model_weights"] != item["weights"]:
                raise ValueError("CRF is not fitted to the selected encoder.")
            item.update(crf_run=args.selected_crf_run, crf_identity=file_identity(path))
        models.append(item)
    freeze = {
        "approved": False,
        "models": models,
        "selection_note": "Review validation reports and set approved to true only after selection.",
    }
    destination = root / "_final"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "freeze.json"
    if path.exists():
        raise FileExistsError(f"Existing freeze is not overwritten: {path}")
    write_json(path, freeze)
    return path


def final_evaluation(args: argparse.Namespace, plan: dict[str, Any]) -> Path:
    """Evaluate explicitly frozen models on test; no hyperparameter selection here."""
    from .benchmark import benchmark_modes
    from .evaluation import evaluate_model
    from .inference import NERPredictor

    if not args.freeze_file:
        raise ValueError("Final evaluation requires a reviewed freeze JSON.")
    freeze = read_json(args.freeze_file)
    if freeze.get("approved") is not True or not freeze.get("models"):
        raise ValueError("Freeze must be approved and contain selected models.")
    hardware = environment(plan, "cuda", strict=True)
    freeze_digest = hashlib.sha256(args.freeze_file.read_bytes()).hexdigest()
    completion = args.drive_runs / "_final" / f"completed-{freeze_digest}.json"
    if completion.exists():
        raise ValueError(
            "This frozen comparison already completed; use the existing report."
        )
    models = freeze["models"]
    if len({item["label"] for item in models}) != len(models):
        raise ValueError("Frozen labels must be unique.")
    if "xlmr_wikineural_baseline_recovered_01" not in {
        item["run_name"] for item in models
    }:
        raise ValueError("Include the recovered baseline in the final comparison.")
    if len(models) < 2:
        raise ValueError("Freeze at least baseline and selected candidate.")
    for item in models:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", item["run_name"]) or item[
            "run_name"
        ] in {".", ".."}:
            raise ValueError("Unsafe frozen run name.")
        model = args.drive_runs / item["run_name"] / "model"
        if file_identity(model / "model.safetensors") != item["weights"]:
            raise ValueError("Frozen model identity differs.")
        if item.get("decoder", "argmax") == "crf":
            crf_run = item["crf_run"]
            if not re.fullmatch(r"[a-zA-Z0-9_]+", crf_run):
                raise ValueError("Unsafe frozen CRF run name.")
            state = read_json(args.drive_runs / crf_run / "crf.json")
            if state["model_weights"] != item["weights"] or (
                file_identity(args.drive_runs / item["crf_run"] / "crf.json")
                != item["crf_identity"]
            ):
                raise ValueError("Frozen CRF identity differs.")
    config = TrainConfig(**plan["reference_config"])
    data = load_splits(("test",), config.dataset_id, config.dataset_config)["test"]
    sample = select_subset(data, 600, 42)
    results = {}
    for item in models:
        predictor = NERPredictor.load(
            args.drive_runs / item["run_name"] / "model", "cuda"
        )
        decoder = item.get("decoder", "argmax")
        state = (
            read_json(args.drive_runs / item["crf_run"] / "crf.json")
            if decoder == "crf"
            else None
        )
        predictor.set_decoder(decoder, state)
        name = item["label"]
        if name in results:
            raise ValueError("Frozen model labels must be unique.")
        results[name] = {
            "test": evaluate_model(predictor, data, 16),
            "benchmark": benchmark_modes(predictor, sample["tokens"], 16, 3),
        }
        del predictor
    report = report_session(
        args.drive_runs / "_final",
        {
            "freeze": freeze,
            "environment": hardware,
            "evaluation": {
                "test_data": dataset_digest(data),
                "benchmark_data": dataset_digest(sample),
                "models": results,
            },
        },
    )
    write_json(completion, {"report": str(report), "freeze_sha256": freeze_digest})
    return report


def main() -> int:
    """CLI shared by Colab and ordinary shells."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "audit", "run", "summarize", "freeze", "final")
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--drive-runs", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--profile", default="improve_02")
    parser.add_argument("--mode", choices=("new", "resume", "export"), default="new")
    parser.add_argument("--confirm-storage", action="store_true")
    parser.add_argument("--freeze-file", type=Path)
    parser.add_argument(
        "--selected-run", help="Candidate model directory name on Drive."
    )
    parser.add_argument(
        "--selected-decoder", choices=("argmax", "bio", "crf"), default="argmax"
    )
    parser.add_argument("--selected-crf-run")
    parser.add_argument(
        "--robustness-seed",
        type=int,
        choices=(43, 44),
        help="Repeat a frozen training profile with fixed data membership.",
    )
    args = parser.parse_args()
    args.project = args.project.resolve()
    args.drive_runs = args.drive_runs.resolve()
    args.local_root = args.local_root.resolve()
    plan = load_plan(args.project / "configs/experiments.json")
    if args.action == "plan":
        print(json.dumps(plan["profiles"], indent=2))
        return 0
    if args.action == "audit":
        result = audit(args, plan)
    elif args.action == "final":
        result = final_evaluation(args, plan)
    elif args.action == "summarize":
        result = summarize(args.drive_runs, plan)
    elif args.action == "freeze":
        result = freeze_candidate(args, plan)
    else:
        if args.profile not in plan["profiles"]:
            raise ValueError(f"Unknown experiment: {args.profile}")
        profile = plan["profiles"][args.profile]
        if args.robustness_seed is not None:
            if profile["kind"] != "train":
                raise ValueError("Seed repeats are supported for training profiles.")
            profile = {
                **profile,
                "run_name": f"{profile['run_name']}_seed{args.robustness_seed}",
                "changes": {
                    **profile["changes"],
                    "seed": args.robustness_seed,
                    "sample_seed": plan["reference_config"]["seed"],
                },
            }
        result = run_experiment(args, plan, profile)
    print(f"RESULT_PATH={result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
