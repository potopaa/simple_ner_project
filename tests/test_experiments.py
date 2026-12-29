"""Offline behavior tests for ablations, sampling, decoder and artifact safety."""

import itertools
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from simple_ner.artifacts import export_model, file_identity, report_archive
from simple_ner.checkpoints import write_json
from simple_ner.config import TrainConfig
from simple_ner.data_quality import audit_dataset, select_training, training_overlap
from simple_ner.decoding import crf_nll, fit_crf, legal_transition, viterbi_decode
from simple_ner.experiments import (
    compare_validation,
    config_for,
    freeze_candidate,
    load_plan,
    summarize,
)
from simple_ner.labels import LABEL2ID, LABELS
from simple_ner.losses import focal_loss


class Rows(list):
    """Dependency-light equivalent of the subset operations used by datasets."""

    def select(self, indices):
        """Select rows in explicit index order."""
        return Rows(self[i] for i in indices)

    def shuffle(self, seed):
        """Return a reproducibly shuffled copy."""
        rows = Rows(self)
        random.Random(seed).shuffle(rows)
        return rows


class ExperimentTests(unittest.TestCase):
    """Validate options, fixed experiment definitions, decoding and data handling."""

    def test_registry_preserves_original_experiment(self):
        plan = load_plan(
            Path(__file__).resolve().parents[1] / "configs/experiments.json"
        )
        config = config_for(plan, plan["profiles"]["improve_02"], Path("run"))
        self.assertEqual(
            (config.train_limit, config.epochs, config.misc_loss_weight),
            (10000, 3, 1.5),
        )
        self.assertEqual(
            (config.focal_gamma, config.lora_rank, config.scheduler), (0, 0, "linear")
        )
        self.assertEqual(len(plan["reference_validation"]["sha256"]), 64)

    def test_invalid_configuration(self):
        for kwargs in (
            {"focal_gamma": -1},
            {"focal_gamma": 2, "misc_loss_weight": 1.5},
            {"warmup_ratio": 1},
            {"early_stopping_patience": -1},
            {"sampling": "unknown"},
            {"lora_rank": -2},
            {"scheduler": "unknown"},
            {"sample_seed": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs)

    def test_sampling_audit_and_duplicate_conflicts(self):
        rows = Rows(
            [
                {"tokens": ["A"], "ner_tags": [7]},
                {"tokens": ["A"], "ner_tags": [7]},
                {"tokens": ["A"], "ner_tags": [5]},
                {"tokens": ["B"], "ner_tags": [8]},
                {"tokens": ["C"], "ner_tags": [0]},
            ]
        )
        report = audit_dataset(rows)
        self.assertEqual(report["exact_duplicate_rows"], 1)
        self.assertEqual(report["conflicting_label_groups"], 1)
        self.assertEqual(report["invalid_bio_transitions"], 1)
        self.assertEqual(training_overlap(rows, rows[:3]), 3)
        selected = select_training(
            rows, TrainConfig(sampling="deduplicated", train_limit=0)
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual(len(rows), 5)
        config = TrainConfig(sampling="entity", train_limit=3, sampling_boost=4)
        self.assertEqual(select_training(rows, config), select_training(rows, config))
        self.assertEqual(len(select_training(rows, config)), 3)
        a = TrainConfig(train_limit=3, seed=42)
        b = TrainConfig(train_limit=3, seed=43, sample_seed=42)
        self.assertEqual(select_training(rows, a), select_training(rows, b))

    def test_viterbi_matches_brute_force(self):
        rng = random.Random(42)
        n = len(LABELS)
        scores = [[rng.random() for _ in LABELS] for _ in range(3)]
        transitions = [[rng.random() for _ in LABELS] for _ in LABELS]
        start = [rng.random() for _ in LABELS]
        end = [rng.random() for _ in LABELS]

        def total(path):
            return (
                start[path[0]]
                + end[path[-1]]
                + sum(scores[i][j] for i, j in enumerate(path))
                + sum(transitions[a][b] for a, b in itertools.pairwise(path))
            )

        paths = [
            p
            for p in itertools.product(range(n), repeat=3)
            if legal_transition(None, LABELS[p[0]])
            and all(
                legal_transition(LABELS[a], LABELS[b]) for a, b in itertools.pairwise(p)
            )
        ]
        self.assertEqual(
            viterbi_decode(scores, transitions, start, end), list(max(paths, key=total))
        )
        self.assertEqual(viterbi_decode([]), [])
        with self.assertRaises(ValueError):
            viterbi_decode([[0.0]])

    def test_improve_02_gate_and_fingerprint(self):
        plan = load_plan(
            Path(__file__).resolve().parents[1] / "configs/experiments.json"
        )
        candidate = {
            "metrics": plan["reference_metrics"],
            "analysis_config": {"selected_data": plan["reference_validation"]},
            "span_alignment_matrix": {"MISC": {"LOC": 207}},
        }
        self.assertFalse(
            compare_validation(plan, candidate, "improve_02")["all_passed"]
        )
        candidate["analysis_config"]["selected_data"] = {}
        with self.assertRaises(ValueError):
            compare_validation(plan, candidate, "improve_02")

    def test_summary_on_empty_runs_is_historical_only(self):
        """A fresh summary does not invent scores for planned runs."""
        plan = load_plan(
            Path(__file__).resolve().parents[1] / "configs/experiments.json"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = summarize(root, plan)
            with ZipFile(report) as archive:
                summary = json.loads(archive.read("summary.json"))
            self.assertEqual(len(summary["rows"]), 1)
            self.assertEqual(summary["rows"][0]["profile_id"], "improve_01")
            self.assertEqual(summary["seed_groups"], {})

    def test_freeze_requires_later_human_approval(self):
        """Freeze stores actual model hashes and never overwrites an existing freeze."""
        plan = load_plan(
            Path(__file__).resolve().parents[1] / "configs/experiments.json"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = (
                "xlmr_wikineural_baseline_recovered_01",
                plan["reference_run"],
                "candidate",
            )
            for name in names:
                model = root / name / "model"
                model.mkdir(parents=True)
                (model / "model.safetensors").write_bytes(name.encode())
            args = SimpleNamespace(
                drive_runs=root,
                selected_run="candidate",
                selected_decoder="argmax",
                selected_crf_run=None,
            )
            path = freeze_candidate(args, plan)
            payload = json.loads(path.read_text())
            self.assertFalse(payload["approved"])
            self.assertEqual(len(payload["models"]), 3)
            self.assertEqual(
                payload["models"][-1]["weights"],
                file_identity(root / "candidate/model/model.safetensors"),
            )
            with self.assertRaises(FileExistsError):
                freeze_candidate(args, plan)

    def test_model_export_is_idempotent_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "local"
            model = source / "model"
            model.mkdir(parents=True)
            for name in (
                "run_config.json",
                "run_complete.json",
                "validation_metrics.json",
                "trainer_state.json",
            ):
                write_json(source / name, {"fixture": True})
            for name in ("config.json", "ner_config.json", "tokenizer.json"):
                write_json(model / name, {"fixture": True})
            (model / "model.safetensors").write_bytes(b"fixture")
            checkpoint = source / "checkpoints"
            checkpoint.mkdir()
            (checkpoint / "optimizer.pt").write_bytes(b"not exported")
            destination = root / "drive" / "run"
            first = export_model(source, destination)
            self.assertEqual(first, export_model(source, destination))
            self.assertFalse((destination / "checkpoints").exists())
            self.assertEqual(
                first["files"]["model/model.safetensors"],
                file_identity(destination / "model/model.safetensors"),
            )
            (model / "model.safetensors").write_bytes(b"changed")
            with self.assertRaises(FileExistsError):
                export_model(source, destination)
            archive = report_archive(
                root, {"run.json": source / "run_config.json"}, "report.zip"
            )
            self.assertTrue(archive.is_file())


class TensorTests(unittest.TestCase):
    """Check numerical objectives on actual small CPU tensors."""

    def test_focal_gamma_zero_and_gradient_mask(self):
        import torch
        from torch.nn import functional

        logits = torch.randn(2, 3, len(LABELS), requires_grad=True)
        tags = torch.tensor([[0, 1, -100], [3, 4, -100]])
        expected = functional.cross_entropy(
            logits.reshape(-1, len(LABELS)), tags.reshape(-1)
        )
        torch.testing.assert_close(focal_loss(logits, tags, 0), expected)
        loss = focal_loss(logits, tags, 2)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertEqual(logits.grad[:, 2].abs().sum().item(), 0)

    def test_crf_nll_matches_enumeration_with_padding(self):
        import torch

        scores = torch.tensor([[[0.1, 0.3], [0.9, -0.1], [99.0, 99.0]]])
        tags = torch.tensor([[0, 1, -100]])
        trans = torch.tensor([[0.3, -0.2], [0.1, 0.5]], requires_grad=True)
        start = torch.tensor([0.2, -0.4])
        end = torch.tensor([0.1, 0.0])
        all_scores = torch.stack(
            [
                start[a] + scores[0, 0, a] + trans[a, b] + scores[0, 1, b] + end[b]
                for a, b in itertools.product(range(2), repeat=2)
            ]
        )
        expected = torch.logsumexp(all_scores, dim=0) - all_scores[1]
        actual = crf_nll(scores, tags, tags.ne(-100), trans, start, end)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(trans.grad).all().item())

    def test_frozen_crf_fit_and_serialization(self):
        scores = [[[0.0] * len(LABELS)] * 2, [[0.0] * len(LABELS)]]
        state = fit_crf(scores, [["B-PER", "I-PER"], ["O"]], epochs=2)
        self.assertTrue(all(math.isfinite(x) for x in state["loss_history"]))
        self.assertTrue(state["encoder_frozen"])
        json.dumps(state, allow_nan=False)
        path = viterbi_decode(
            scores[0], state["transitions"], state["start"], state["end"]
        )
        self.assertTrue(legal_transition(None, LABELS[path[0]]))
        self.assertIn(LABEL2ID["O"], range(len(LABELS)))
