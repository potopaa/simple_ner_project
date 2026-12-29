"""Offline integrity and notebook checks for the release package."""

import contextlib
import io
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.verify_release import identity, verify, verify_notebooks

PROJECT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    """Check archived evidence and executable notebook source without Colab."""

    def test_original_evidence(self):
        """Verify current source and historical arithmetic without model downloads."""
        with contextlib.redirect_stdout(io.StringIO()):
            count = verify(PROJECT)
        manifest = json.loads((PROJECT / "results/release_manifest.json").read_text())
        historical = json.loads((PROJECT / manifest["historical_manifest"]).read_text())
        self.assertEqual(count, len(manifest["files"]))
        self.assertEqual(len(historical["files"]), 237)
        self.assertNotEqual(
            manifest["source_sha256"], manifest["historical_source_sha256"]
        )

    def test_mutation_and_missing_evidence_rejected(self):
        """Ensure modified and absent evidence cannot pass the release check."""
        with TemporaryDirectory() as temporary:
            destination = Path(temporary)
            manifest = PROJECT / "results/release_manifest.json"
            paths = json.loads(manifest.read_text())["files"]
            for name in [*paths, "results/release_manifest.json"]:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT / name, target)
            changed = destination / "results/final/freeze.json"
            changed.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed file"):
                verify(destination)
            changed.unlink()
            with self.assertRaisesRegex(ValueError, "Missing file"):
                verify(destination)

    def test_file_identity(self):
        """Verify the stable size/hash representation using a known input."""
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "test.txt"
            path.write_bytes(b"abc")
            self.assertEqual(
                identity(path),
                {
                    "bytes": 3,
                    "sha256": (
                        "ba7816bf8f01cfea414140de5dae2223"
                        "b00361a396177a9cb410ff61f20015ad"
                    ),
                },
            )

    def test_notebook_source_parses(self):
        """Validate live Colab notebooks without requiring cleared outputs."""
        with contextlib.redirect_stdout(io.StringIO()):
            count = verify_notebooks(PROJECT)
        self.assertEqual(count, 3)

    def test_notebook_publication_check_is_strict(self):
        """Accept executed notebooks at runtime but reject them for publication."""
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            directory = project / "notebooks"
            directory.mkdir()
            cell = {
                "cell_type": "code",
                "source": ["print('demo')"],
                "execution_count": None,
                "outputs": [],
            }
            notebook = {"nbformat": 4, "cells": [cell]}
            for index in range(3):
                path = directory / f"notebook_{index}.ipynb"
                path.write_text(json.dumps(notebook))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(verify_notebooks(project, require_clean=True), 3)
                cell["execution_count"] = 1
                cell["outputs"] = [
                    {"output_type": "stream", "name": "stdout", "text": "demo"}
                ]
                path.write_text(json.dumps(notebook))
                self.assertEqual(verify_notebooks(project), 3)
                with self.assertRaisesRegex(ValueError, "Executed cell"):
                    verify_notebooks(project, require_clean=True)
                cell["execution_count"] = None
                path.write_text(json.dumps(notebook))
                with self.assertRaisesRegex(ValueError, "Stored cell output"):
                    verify_notebooks(project, require_clean=True)
                cell["source"] = ["def invalid("]
                path.write_text(json.dumps(notebook))
                with self.assertRaises(SyntaxError):
                    verify_notebooks(project)

    def test_reproduction_requires_confirmation_and_new_directory(self):
        """Reject unsafe training requests before dependency setup."""
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            base = [
                sys.executable,
                str(PROJECT / "scripts/colab_release.py"),
                "reproduce",
                "--project",
                str(PROJECT),
                "--work",
                str(work),
                "--destination",
                str(work / "simple_ner_runs" / "historic"),
            ]
            for arguments, expected in (
                (base, "--confirm-storage"),
                ([*base, "--confirm-storage"], "simple_ner_reproductions"),
            ):
                result = subprocess.run(
                    arguments, check=False, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stderr)

    def test_missing_model_fails_before_bootstrap(self):
        """Reject missing inference model without touching packages or CUDA."""
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT / "scripts/colab_release.py"),
                    "predict",
                    "--project",
                    str(PROJECT),
                    "--work",
                    str(work),
                    "--model",
                    str(work / "missing"),
                    "--text",
                    "Example text.",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("complete exported model", result.stderr)
