"""Check the current package and archived experiment evidence without downloads."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path


def read_json(path: Path) -> dict:
    """Read one JSON evidence file."""
    return json.loads(path.read_text(encoding="utf-8"))


def identity(path: Path) -> dict:
    """Return the size and SHA-256 of a file, streaming large weights."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def require(condition: bool, message: str) -> None:
    """Raise an explicit error even when Python optimization is enabled."""
    if not condition:
        raise ValueError(message)


def source_hash(files: dict) -> str:
    """Combine the recorded SHA-256 values in package filename order."""
    digest = hashlib.sha256()
    for name, value in sorted(files.items()):
        digest.update(Path(name).name.encode())
        digest.update(bytes.fromhex(value["sha256"]))
    return digest.hexdigest()


def verify(project: Path, models_root: Path | None = None) -> int:
    """Verify immutable evidence and optionally the three frozen weight files."""
    project = project.resolve()
    manifest = read_json(project / "results/release_manifest.json")
    for name, expected in manifest["files"].items():
        path = project / name
        require(path.resolve().is_relative_to(project), f"Unsafe manifest path: {name}")
        require(path.is_file(), f"Missing file: {name}")
        require(identity(path) == expected, f"Changed file: {name}")
    require(manifest["version"] == "1.5.0", "Unexpected release version")
    sources = {
        path.relative_to(project).as_posix(): identity(path)
        for path in (project / "src/simple_ner").glob("*.py")
    }
    expected_sources = {
        name: value
        for name, value in manifest["files"].items()
        if name.startswith("src/simple_ner/") and name.endswith(".py")
    }
    require(sources == expected_sources, "Current package files differ")
    require(source_hash(sources) == manifest["source_sha256"], "Current source differs")
    historical = read_json(project / manifest["historical_manifest"])
    historical_sources = {
        name: value
        for name, value in historical["files"].items()
        if name.startswith("src/simple_ner/") and name.endswith(".py")
    }
    for name, expected in historical["files"].items():
        if name.startswith(("results/", "configs/")):
            require(
                manifest["files"].get(name) == expected,
                f"Changed historical evidence: {name}",
            )
    final = project / "results/final"
    recorded = read_json(final / "environment.json")["python_source_sha256"]
    require(
        source_hash(historical_sources) == recorded,
        "Historical source identity differs",
    )
    require(
        manifest["historical_source_sha256"] == recorded, "Historical digest differs"
    )
    freeze = read_json(final / "freeze.json")
    draft = read_json(final / "freeze_draft.json")
    require(freeze["approved"] is True, "Final freeze is not approved")
    require(draft["approved"] is False, "Invalid draft")
    require({**draft, "approved": True} == freeze, "Freeze differs from reviewed draft")
    verification = read_json(final / "verification.json")
    for filename, key in (
        ("freeze.json", "approved_freeze_sha256"),
        ("freeze_draft.json", "reviewed_draft_sha256"),
    ):
        require(identity(final / filename)["sha256"] == verification[key], key)
    evaluation = read_json(final / "evaluation.json")
    for label, record in evaluation["models"].items():
        counts = verification["test_counts_reconstructed_from_report"][label]["ALL"]
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        expected = {
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }
        for metric, value in expected.items():
            actual = record["test"]["metrics"]["ALL"][metric]
            require(math.isclose(value, actual, abs_tol=1e-12), f"{label}: {metric}")
        require(
            record["test"]["metrics"]["ALL"]["support"] == tp + fn,
            f"{label}: entity count",
        )
        for run in record["benchmark"]["runs"]:
            rate = run["sentences_processed"] / run["seconds"]
            require(
                math.isclose(rate, run["sentences_per_second"], abs_tol=1e-9),
                f"{label}: throughput",
            )
    if models_root is not None:
        for model in freeze["models"]:
            path = models_root / model["run_name"] / "model/model.safetensors"
            require(path.is_file(), f"Missing frozen weights: {path}")
            require(
                identity(path) == model["weights"], f"Changed frozen weights: {path}"
            )
            print(f"PASS frozen weights: {model['run_name']}")
    print(f"PASS {len(manifest['files'])} current files and report arithmetic")
    print(f"Current package SHA-256: {manifest['source_sha256']}")
    print(f"Historical v1.4.0 package SHA-256: {recorded}")
    print("Historical results were not remeasured with the current package.")
    if models_root is None:
        print("Frozen weight bytes not checked (not bundled).")
    print("No inference, data download or GPU evaluation was performed.")
    return len(manifest["files"])


def verify_notebooks(project: Path, require_clean: bool = False) -> int:
    """Validate notebook source; require cleared outputs only for publication."""
    notebooks = sorted((project / "notebooks").glob("*.ipynb"))
    require(len(notebooks) == 3, "Expected three release notebooks")
    for path in notebooks:
        document = read_json(path)
        require(document["nbformat"] == 4, f"Invalid notebook format: {path}")
        for index, cell in enumerate(document["cells"]):
            if cell["cell_type"] != "code":
                continue
            label = f"{path.name}, cell {index + 1}"
            source = "".join(cell["source"])
            ast.parse(source, filename=label)
            require("--format-source" not in source, f"Unsafe option: {label}")
            if require_clean:
                require(cell["execution_count"] is None, f"Executed cell: {label}")
                require(cell["outputs"] == [], f"Stored cell output: {label}")
    status = "source and cleared outputs" if require_clean else "source"
    print(f"PASS {len(notebooks)} notebooks ({status})")
    return len(notebooks)


def main() -> None:
    """Expose offline verification as a command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--models-root", type=Path)
    parser.add_argument(
        "--require-clean-notebooks",
        action="store_true",
        help="Also verify saved notebooks are ready for publication.",
    )
    args = parser.parse_args()
    verify(args.project, args.models_root)
    if args.require_clean_notebooks:
        verify_notebooks(args.project, require_clean=True)


if __name__ == "__main__":
    main()
