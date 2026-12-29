"""Bootstrap a local isolated Colab environment and invoke project workflows.

The notebook only mounts Drive, sets paths and delegates to this script.
This script deliberately never replaces the runtime's PyTorch build.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def source_digest(path: Path) -> str:
    """Fingerprint the project package using the same rule as checkpoints."""
    digest = hashlib.sha256()
    for file in sorted((path / "src/simple_ner").glob("*.py")):
        digest.update(file.name.encode())
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def setup(project: Path, work: Path, profile: dict, action: str) -> tuple[Path, dict]:
    """Install from a local copy and preserve the existing CUDA/CPU torch."""
    from packaging.specifiers import SpecifierSet

    if not (project / "pyproject.toml").is_file():
        raise FileNotFoundError(f"Project not found: {project}")
    if ".".join(map(str, sys.version_info[:3])) not in SpecifierSet(">=3.10,<3.14"):
        raise RuntimeError("Use Python 3.10–3.13.")
    host_torch = version("torch")
    peft = action == "check" or bool(profile.get("changes", {}).get("lora_rank"))
    gpu = action == "final" or (action == "run" and profile["kind"] != "int8")
    plan = json.loads((project / "configs/experiments.json").read_text())
    pins = {
        k: v for k, v in plan["reference_dependencies"].items() if k != "simple-ner"
    }
    if gpu:
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import torch; assert torch.cuda.is_available(), 'No CUDA GPU'; "
                    "assert torch.cuda.get_device_name(0) == 'Tesla T4', 'Select Tesla T4'"
                ),
            ],
            check=True,
        )
        if host_torch != pins["torch"]:
            raise RuntimeError(
                f"Expected {pins['torch']}, found {host_torch}; do not replace torch."
            )
    else:
        pins["torch"] = host_torch
    work.mkdir(parents=True, exist_ok=True)
    # Separate adapter/check environment avoids changing an ongoing base run.
    directory = work / ("venv-peft" if peft else "venv-base")
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(directory)
    python = directory / "bin/python"
    env = os.environ.copy()
    env.update(
        HF_HOME=str(work / "hf_cache"),
        HF_DATASETS_CACHE=str(work / "hf_cache/datasets"),
        HF_HUB_OFFLINE="0",
        HF_DATASETS_OFFLINE="0",
        TRANSFORMERS_OFFLINE="0",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with tempfile.TemporaryDirectory(dir=work) as temp:
        root = Path(temp)
        staging = root / "project"
        staging.mkdir()
        for name in ("pyproject.toml", "LICENSE", "README.md"):
            shutil.copyfile(project / name, staging / name)
        shutil.copytree(
            project / "src",
            staging / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
        )
        constraint = root / "constraints.txt"
        constraint.write_text(
            "\n".join(f"{k}=={v}" for k, v in sorted(pins.items())) + "\n"
        )
        extras = []
        if peft:
            extras.append("peft")
        if action == "check":
            extras.append("dev")
        requirement = str(staging) + ("[" + ",".join(extras) + "]" if extras else "")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "--python",
                str(python),
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--constraint",
                str(constraint),
                requirement,
            ],
            env=env,
            check=True,
        )
    # Check what is actually installed; do not import the Drive source accidentally.
    probe = (
        "import json, torch; from simple_ner.checkpoints import source_digest, dependency_versions; "
        "print(json.dumps({'source': source_digest(), 'dependencies': dependency_versions(), "
        "'cuda': torch.cuda.is_available()}))"
    )
    result = subprocess.run(
        [str(python), "-c", probe],
        cwd=work,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    actual = json.loads(result.stdout)
    if actual["source"] != source_digest(project):
        raise RuntimeError("Installed package source differs from Drive.")
    if any(actual["dependencies"].get(k) != v for k, v in pins.items()):
        raise RuntimeError("Installed dependencies differ from the pinned environment.")
    if gpu and not actual["cuda"]:
        raise RuntimeError("Installed environment lost CUDA support.")
    print(json.dumps(actual, indent=2))
    return python, env


def check(project: Path, python: Path, env: dict) -> None:
    """Run every offline test plus lint and formatting checks before publication."""
    env = {
        **env,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    script = (
        "import sys, unittest; s=unittest.defaultTestLoader.discover('tests'); "
        "r=unittest.TextTestRunner(verbosity=2).run(s); "
        "sys.exit(int(not r.wasSuccessful() or not r.testsRun or bool(r.skipped)))"
    )
    subprocess.run([str(python), "-c", script], cwd=project, env=env, check=True)
    subprocess.run(
        [str(python), "-m", "ruff", "check", "src", "tests", "scripts"],
        cwd=project,
        env=env,
        check=True,
    )
    subprocess.run(
        [str(python), "-m", "ruff", "format", "--check", "src", "tests", "scripts"],
        cwd=project,
        env=env,
        check=True,
    )


def main() -> int:
    """Run bootstrap and one workflow; write the exact resulting report path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("check", "audit", "audit_full", "run", "summarize", "freeze", "final"),
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--drive-runs", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/content/simple_ner_v150"))
    parser.add_argument("--profile", default="improve_02")
    parser.add_argument("--mode", choices=("new", "resume", "export"), default="new")
    parser.add_argument("--confirm-storage", action="store_true")
    parser.add_argument(
        "--format-source",
        action="store_true",
        help="Only with check: format Drive source before any new training.",
    )
    parser.add_argument("--robustness-seed", type=int, choices=(43, 44))
    parser.add_argument("--freeze-file", type=Path)
    parser.add_argument("--selected-run")
    parser.add_argument("--selected-decoder", default="argmax")
    parser.add_argument("--selected-crf-run")
    args = parser.parse_args()
    project, work = args.project.resolve(), args.work.resolve()
    plan = json.loads((project / "configs/experiments.json").read_text())
    profile = plan["profiles"][args.profile]
    pointer = work / "last_result.json"
    pointer.unlink(missing_ok=True)
    if args.action in {"summarize", "freeze"}:
        # These workflows only manipulate JSON and file hashes.
        python = Path(sys.executable)
        env = {**os.environ, "PYTHONPATH": str(project / "src")}
    else:
        python, env = setup(project, work, profile, args.action)
    if args.format_source and args.action != "check":
        raise ValueError(
            "--format-source is permitted only for the pre-training check."
        )
    if args.action == "check":
        if args.format_source:
            subprocess.run(
                [str(python), "-m", "ruff", "format", "src", "tests", "scripts"],
                cwd=project,
                env=env,
                check=True,
            )
            # Reinstall exact formatted source before running tests.
            python, env = setup(project, work, profile, args.action)
        check(project, python, env)
        check_dir = args.drive_runs / "_checks"
        check_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        receipt = check_dir / f"cpu_check_{now}.json"
        receipt.write_text(
            json.dumps(
                {
                    "status": "passed",
                    "source_sha256": source_digest(project),
                    "tests": "all discovered tests passed, none skipped",
                    "ruff_check": "passed",
                    "ruff_format_check": "passed",
                    "formatted_before_check": args.format_source,
                },
                indent=2,
            )
            + "\n"
        )
        pointer.write_text(json.dumps({"path": str(receipt)}, indent=2))
        return 0
    command = [
        str(python),
        "-u",
        "-m",
        "simple_ner.experiments",
        args.action,
        "--project",
        str(project),
        "--drive-runs",
        str(args.drive_runs),
        "--local-root",
        str(work / "runs"),
        "--profile",
        args.profile,
        "--mode",
        args.mode,
    ]
    if args.confirm_storage:
        command.append("--confirm-storage")
    for name in (
        "robustness_seed",
        "freeze_file",
        "selected_run",
        "selected_decoder",
        "selected_crf_run",
    ):
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    if args.action == "audit_full":
        command = [
            str(python),
            "-u",
            str(project / "scripts/audit_full_pool.py"),
            "--project",
            str(project),
            "--drive-runs",
            str(args.drive_runs),
        ]
    work.mkdir(parents=True, exist_ok=True)
    log = work / "latest_run.log"
    result_path = None
    with (
        log.open("w", encoding="utf-8") as stream,
        subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as process,
    ):
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
                if line.startswith("RESULT_PATH="):
                    result_path = Path(line.strip().split("=", 1)[1])
        except KeyboardInterrupt:
            process.terminate()
            raise
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    if result_path is None or not result_path.is_file():
        raise RuntimeError("Workflow completed without a verified result path.")
    pointer.write_text(json.dumps({"path": str(result_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
