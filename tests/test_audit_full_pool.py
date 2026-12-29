"""Offline tests for the full-pool CPU audit and its report semantics."""

import json
import random
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from scripts import colab
from scripts.audit_full_pool import audit_pool, overlap, scan
from simple_ner.checkpoints import dataset_digest
from simple_ner.config import TrainConfig
from simple_ner.experiments import report_session


def row(tokens, labels):
    """Build a synthetic annotated sentence."""
    return {"tokens": tokens, "ner_tags": labels}


class FixtureDataset(list):
    """Minimal deterministic dataset interface for offline policy tests."""

    def shuffle(self, seed):
        """Return a shuffled copy without changing original input."""
        result = FixtureDataset(self)
        random.Random(seed).shuffle(result)
        return result

    def select(self, indices):
        """Return rows at the requested positions."""
        return FixtureDataset(self[i] for i in indices)


class FullPoolAuditTests(unittest.TestCase):
    """Exercise exact duplicate, BIO, overlap and policy-preview accounting."""

    def setUp(self):
        self.train = FixtureDataset(
            [
                row(["A", "B"], [1, 2]),
                row(["A", "B"], [1, 2]),
                row(["A", "B"], [3, 4]),
                row(["C"], [8]),
                row(["D"], [0]),
            ]
        )
        self.validation = FixtureDataset(
            [
                row(["A", "B"], [1, 2]),
                row(["A", "B"], [1, 2]),
                row(["A", "B"], [5, 6]),
                row(["C"], [8]),
                row(["Z"], [0]),
            ]
        )

    def test_counts_and_digest(self):
        stats, _ = scan(self.train)
        self.assertEqual(stats["identity"], dataset_digest(self.train))
        self.assertEqual(stats["sentences"], 5)
        self.assertEqual(stats["words"], 8)
        self.assertEqual(stats["unique_token_sequences"], 3)
        self.assertEqual(stats["unique_annotated_rows"], 4)
        self.assertEqual(stats["exact_duplicate_rows"], 1)
        self.assertEqual(stats["conflicting_label_groups"], 1)
        self.assertEqual(stats["rows_in_conflicting_label_groups"], 3)
        self.assertEqual(stats["invalid_bio_transitions"], 1)
        self.assertEqual(stats["rows_with_invalid_bio"], 1)
        self.assertEqual(stats["rows_without_entities"], 1)
        self.assertEqual(
            stats["entity_span_counts"], {"PER": 2, "ORG": 1, "LOC": 0, "MISC": 1}
        )
        self.assertEqual(stats["rows_with_entity_type"], stats["entity_span_counts"])
        self.assertEqual(stats["word_length"]["p50"], 2)
        self.assertEqual(stats["word_length"]["p95"], 2)

    def test_overlap_counts_validation_rows_not_unique_groups(self):
        _, train = scan(self.train)
        _, validation = scan(self.validation)
        self.assertEqual(
            overlap(train, validation),
            {
                "validation_rows_with_matching_tokens": 4,
                "validation_rows_with_matching_annotation": 3,
                "validation_rows_with_conflicting_training_annotation": 3,
            },
        )

    def test_invalid_rows_rejected(self):
        with self.assertRaises(ValueError):
            scan(FixtureDataset())
        with self.assertRaises(ValueError):
            scan(FixtureDataset([row(["X"], [99])]))
        with self.assertRaises(ValueError):
            scan(FixtureDataset([row(["X"], [])]))

    def plan(self):
        """Build a small registry matching the production policy shapes."""
        config = TrainConfig(train_limit=3, seed=42)
        return {
            "reference_config": asdict(config),
            "reference_train": dataset_digest(self.train.shuffle(42).select(range(3))),
            "reference_validation": dataset_digest(self.validation),
            "profiles": {
                "improve_06_scale": {"changes": {"train_limit": 5}},
                "improve_06_sampling": {
                    "changes": {"sampling": "entity", "sampling_boost": 2.0}
                },
                "improve_06_dedup": {"changes": {"sampling": "deduplicated"}},
            },
        }

    def test_registered_previews_and_read_only_report(self):
        original = json.dumps(self.train)
        with patch("builtins.print"):
            result = audit_pool(
                self.plan(), {"train": self.train, "validation": self.validation}
            )
        self.assertEqual(json.dumps(self.train), original)
        self.assertTrue(result["reference_identities_verified"])
        self.assertEqual(result["full_train"]["sentences"], 5)
        self.assertEqual(result["reference_train"]["sentences"], 3)
        preview = result["registered_policy_previews"]
        self.assertEqual(preview["improve_06_scale"]["data"]["sentences"], 5)
        self.assertEqual(preview["improve_06_sampling"]["data"]["sentences"], 3)
        self.assertEqual(preview["improve_06_dedup"]["data"]["exact_duplicate_rows"], 0)
        self.assertFalse(result["method"]["held_out_test_requested"])
        self.assertFalse(result["method"]["gold_labels_modified"])
        with TemporaryDirectory() as directory:
            archive = report_session(Path(directory), {"full_pool_audit": result})
            with ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(json.loads(z.read("full_pool_audit.json")), result)

    def test_colab_dispatch_and_download_pointer(self):
        """Verify the notebook launcher uses the separate script and report path."""
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            work = Path(directory)
            report = work / "verified.zip"
            report.touch()
            argv = [
                "colab.py",
                "audit_full",
                "--project",
                str(project),
                "--drive-runs",
                str(work / "drive"),
                "--work",
                str(work),
                "--profile",
                "improve_05",
            ]
            process = MagicMock()
            process.__enter__.return_value = process
            process.stdout = [f"RESULT_PATH={report}\n"]
            process.wait.return_value = 0
            with (
                patch.object(sys, "argv", argv),
                patch.object(colab, "setup", return_value=(Path(sys.executable), {})),
                patch.object(colab.subprocess, "Popen", return_value=process) as launch,
                patch("builtins.print"),
            ):
                self.assertEqual(colab.main(), 0)
            command = launch.call_args.args[0]
            self.assertEqual(command[2], str(project / "scripts/audit_full_pool.py"))
            self.assertNotIn("simple_ner.experiments", command)
            self.assertEqual(
                json.loads((work / "last_result.json").read_text()),
                {"path": str(report)},
            )

    def test_changed_reference_stops_before_full_scan(self):
        plan = self.plan()
        plan["reference_train"]["sha256"] = "not-the-original"
        with patch("builtins.print"), self.assertRaisesRegex(ValueError, "Reference"):
            audit_pool(plan, {"train": self.train, "validation": self.validation})

    def test_changed_validation_rejected(self):
        plan = self.plan()
        plan["reference_validation"]["sha256"] = "not-the-original"
        with patch("builtins.print"), self.assertRaisesRegex(ValueError, "Validation"):
            audit_pool(plan, {"train": self.train, "validation": self.validation})


if __name__ == "__main__":
    unittest.main()
