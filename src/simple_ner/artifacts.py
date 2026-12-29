"""Verified, non-destructive experiment export and compact report archives."""

import hashlib
import shutil
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from .checkpoints import read_json, write_json


def file_identity(path: Path) -> dict[str, Any]:
    """Hash a large file incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def verify_files(root: Path, identities: dict[str, Any]) -> None:
    """Reject missing, changed or out-of-root artifact entries."""
    for name, expected in identities.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid export entry: {name}")
        if not path.is_file() or file_identity(path) != expected:
            raise ValueError(f"Artifact verification failed: {path}")


def export_model(source: Path, destination: Path) -> dict[str, Any]:
    """Copy only the finished model and run records; never copy checkpoints."""
    required = (
        "run_config.json",
        "run_complete.json",
        "validation_metrics.json",
        "trainer_state.json",
    )
    for name in required:
        read_json(source / name)
    for name in (
        "model/config.json",
        "model/model.safetensors",
        "model/ner_config.json",
        "model/tokenizer.json",
    ):
        if not (source / name).is_file() or not (source / name).stat().st_size:
            raise ValueError(f"Missing final model artifact: {name}")
    paths = sorted(p for p in (source / "model").rglob("*") if p.is_file())
    paths.extend(sorted(source.glob("*.json")))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Model export does not support symbolic links.")
    identities = {p.relative_to(source).as_posix(): file_identity(p) for p in paths}
    record = {"run_name": destination.name, "files": identities}
    stage = destination.with_name(destination.name + ".partial")
    if destination.exists():
        if read_json(destination / "export_manifest.json") != record:
            raise FileExistsError(f"Existing model differs: {destination}")
        verify_files(destination, identities)
        return record
    if stage.exists():
        if read_json(stage / "export_manifest.json") != record:
            raise FileExistsError(f"Existing staging directory differs: {stage}")
    else:
        stage.mkdir(parents=True)
        write_json(stage / "export_manifest.json", record)
    for name, identity in identities.items():
        target = stage / name
        if target.is_file() and file_identity(target) == identity:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
        if file_identity(target) != identity:
            raise OSError(f"Incomplete artifact copy: {target}")
    verify_files(stage, identities)
    if destination.exists():
        raise FileExistsError(destination)
    stage.rename(destination)
    verify_files(destination, identities)
    return record


def report_archive(report_dir: Path, files: dict[str, Path], filename: str) -> Path:
    """Pack named JSON reports, verify archive CRC and preserve original files."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / filename
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_suffix(".zip.partial")
    with ZipFile(stage, "x", ZIP_DEFLATED) as archive:
        for name, source in files.items():
            if Path(name).name != name:
                raise ValueError("Report entries must be plain filenames.")
            # Parse JSON before exporting so a truncated write is not reported as success.
            read_json(source)
            archive.write(source, arcname=name)
    with ZipFile(stage) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt results archive.")
    stage.rename(path)
    return path
