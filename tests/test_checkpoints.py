"""Dependency-light regression tests for checkpoint selection and metadata."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simple_ner.checkpoints import (
    CHECKPOINT_COMPLETE,
    RUN_CONFIG,
    latest_checkpoint,
    load_run,
    mark_checkpoint,
    quarantine_incomplete_checkpoints,
    required_checkpoint_files,
)
from simple_ner.cli import build_parser
from simple_ner.config import TrainConfig


class CheckpointTests(unittest.TestCase):
    """Reject incomplete, truncated and incompatible saved training runs."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "checkpoints").mkdir()

    def checkpoint(self, step, *, marked=True, best=None):
        """Construct a small checkpoint-shaped test fixture."""
        path = self.root / "checkpoints" / f"checkpoint-{step}"
        path.mkdir()
        for name in required_checkpoint_files("fp32"):
            (path / name).write_bytes(b"fixture")
        (path / "trainer_state.json").write_text(
            json.dumps(
                {
                    "global_step": step,
                    "max_steps": 10,
                    "best_model_checkpoint": best,
                }
            )
        )
        if marked:
            mark_checkpoint(path, "fp32", step)
        return path

    def test_newest_complete_not_newest_directory(self):
        older = self.checkpoint(2)
        newest = self.checkpoint(4, marked=False)
        selected, state = latest_checkpoint(self.root, "fp32")
        self.assertEqual(selected, older)
        self.assertEqual(state["global_step"], 2)
        quarantine_incomplete_checkpoints(self.root, "fp32")
        self.assertFalse(newest.exists())
        self.assertEqual(
            len(list((self.root / "checkpoints").glob("interrupted-*"))), 1
        )

    def test_truncated_marked_checkpoint_is_rejected(self):
        first = self.checkpoint(1)
        later = self.checkpoint(5)
        self.assertTrue((later / CHECKPOINT_COMPLETE).exists())
        (later / "optimizer.pt").write_bytes(b"x")
        self.assertEqual(latest_checkpoint(self.root, "fp32")[0], first)

    def test_missing_best_checkpoint_falls_back(self):
        first = self.checkpoint(1)
        self.checkpoint(3, best=str(self.root / "checkpoints" / "checkpoint-2"))
        self.assertEqual(latest_checkpoint(self.root, "fp32")[0], first)

    def test_no_checkpoint_reports_error(self):
        self.checkpoint(1, marked=False)
        with self.assertRaisesRegex(
            ValueError, "No fully written resumable checkpoint"
        ):
            latest_checkpoint(self.root, "fp32")

    def test_saved_configuration_rejects_changed_dependencies(self):
        from dataclasses import asdict

        config = TrainConfig(output_dir=self.root, device="cpu", precision="fp32")
        payload = {
            "schema_version": 1,
            "config": {**asdict(config), "output_dir": str(self.root)},
            "dependencies": {"torch": "old"},
        }
        (self.root / RUN_CONFIG).write_text(json.dumps(payload))
        with (
            patch(
                "simple_ner.checkpoints.dependency_versions",
                return_value={"torch": "new"},
            ),
            self.assertRaisesRegex(ValueError, "dependency versions changed"),
        ):
            load_run(self.root)

    def test_cli_resume_has_no_training_parameter_overrides(self):
        args = build_parser().parse_args(["resume", "--output-dir", str(self.root)])
        self.assertEqual(args.output_dir, self.root)
        self.assertEqual(args.command, "resume")
        self.assertFalse(hasattr(args, "epochs"))
        with self.assertRaises(ValueError):
            TrainConfig(checkpoint_steps=-1)


if __name__ == "__main__":
    unittest.main()
