"""Launch independent reproduction or inference using the current package."""

import argparse
import gc
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from colab import setup, source_digest
from verify_release import verify

PROFILE_ID = "improve_10_deberta"


def reproduce(project: Path, work: Path, destination: Path, mode: str) -> None:
    """Train on the fixed membership, or resume/export a local completed run."""
    from simple_ner.artifacts import export_model, verify_files
    from simple_ner.checkpoints import dataset_digest, read_json
    from simple_ner.experiments import (
        config_for,
        diagnostics,
        environment,
        load_data,
        load_plan,
        preflight,
        report_session,
    )
    from simple_ner.inference import NERPredictor
    from simple_ner.training import resume_training, train_model

    plan = load_plan(project / "configs/experiments.json")
    profile = plan["profiles"][PROFILE_ID]
    local = work / "reproduction_runs" / destination.name
    local.parent.mkdir(parents=True, exist_ok=True)
    config = config_for(plan, profile, local)
    expected = {**asdict(config), "output_dir": str(local)}
    hardware = environment(plan, "cuda", strict=True)
    if hardware["python_source_sha256"] != source_digest(project):
        raise ValueError("Installed source differs from the current package.")
    stage = destination.with_name(destination.name + ".partial")
    if mode != "export":
        if destination.exists() or stage.exists():
            raise FileExistsError(
                "An export already exists; choose export or a new run."
            )
        required_gib = 20 if mode == "new" else 10
        if shutil.disk_usage(local.parent).free < required_gib * 1024**3:
            raise OSError("Insufficient local checkpoint storage.")
        if mode == "new" and local.exists() and any(local.iterdir()):
            raise FileExistsError("Local run exists; use resume or export.")
        if mode == "resume":
            saved = read_json(local / "run_config.json")
            if saved["config"] != expected:
                raise ValueError("Saved configuration differs from selected profile.")
    preflight(project, profile)
    raw, train, validation = load_data(plan, config)
    if dataset_digest(train) != plan["reference_train"]:
        raise ValueError("Fixed training membership differs.")
    if mode == "new":
        train_model(config, raw)
    elif mode == "resume":
        resume_training(local, raw)
    source = local if (local / "run_complete.json").is_file() else destination
    metadata = read_json(source / "run_config.json")
    if (
        metadata["config"] != expected
        or metadata["source_sha256"] != hardware["python_source_sha256"]
        or metadata["train_data"] != plan["reference_train"]
        or metadata["validation_data"] != plan["reference_validation"]
    ):
        raise ValueError("Run provenance differs from the selected profile.")
    if source == local:
        manifest = export_model(local, destination)
    else:
        manifest = read_json(destination / "export_manifest.json")
        verify_files(destination, manifest["files"])
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    predictor = NERPredictor.load(destination / "model", "cuda")
    result = diagnostics(predictor, validation, config.eval_batch_size)
    report = report_session(
        destination,
        {
            "reproduction": {
                "profile_id": PROFILE_ID,
                "environment": hardware,
                "model_export_manifest": manifest,
                "note": "Independent run; not the original frozen weights.",
            },
            "diagnosis": result,
        },
    )
    print(f"Model: {destination / 'model'}")
    print(f"Report: {report}")
    print(json.dumps(result["metrics"]["ALL"], indent=2))


def main() -> None:
    """Bootstrap Colab once and dispatch the user-selected workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reproduce", "predict"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--mode", choices=("new", "resume", "export"), default="new")
    parser.add_argument("--confirm-storage", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    project, work = args.project.resolve(), args.work.resolve()
    if args.action == "reproduce":
        if not args.destination or not args.confirm_storage:
            parser.error(
                "Reproduction requires a new destination and --confirm-storage."
            )
        destination = args.destination.resolve()
        # Keep the original experiment directory and independent runs separate.
        if destination.parent.name != "simple_ner_reproductions":
            parser.error("Destination must be inside simple_ner_reproductions.")
        if destination.is_relative_to(project) or destination.is_relative_to(work):
            parser.error(
                "Destination must be separate from source and local checkpoints."
            )
    else:
        if not args.model or not args.text:
            parser.error("Prediction requires --model and --text.")
        if not (args.model / "ner_config.json").is_file():
            parser.error("Provide a complete exported model directory.")
    if args.worker:
        if args.action != "reproduce":
            parser.error("Internal worker is only for reproduction.")
        reproduce(project, work, destination, args.mode)
        return
    verify(project)
    registry = json.loads((project / "configs/experiments.json").read_text())
    profile = registry["profiles"][PROFILE_ID]
    python, env = setup(
        project, work, profile, "run" if args.action == "reproduce" else "predict"
    )
    # Do not let a caller's PYTHONPATH shadow the freshly installed package.
    env.pop("PYTHONPATH", None)
    if args.action == "reproduce":
        command = [
            str(python),
            "-u",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--worker",
        ]
    else:
        command = [
            str(python),
            "-u",
            "-m",
            "simple_ner",
            "predict",
            "--model",
            str(args.model.resolve()),
            "--device",
            args.device,
            "--text",
            args.text,
        ]
        if args.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(command, cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()
