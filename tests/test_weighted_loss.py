"""Regression checks for the optional MISC training objective."""

import math
import unittest

from simple_ner.cli import build_parser
from simple_ner.config import TrainConfig
from simple_ner.labels import IGNORE_INDEX, LABEL2ID, LABELS
from simple_ner.losses import misc_class_weights, weighted_misc_loss


class WeightConfigurationTests(unittest.TestCase):
    """Check public configuration without loading ML dependencies."""

    def test_default_and_explicit_cli_weight(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["train"]).misc_loss_weight, 1.0)
        self.assertEqual(
            parser.parse_args(["train", "--misc-loss-weight", "1.5"]).misc_loss_weight,
            1.5,
        )
        self.assertEqual(TrainConfig().misc_loss_weight, 1.0)

    def test_weight_mapping_and_invalid_values(self):
        weights = misc_class_weights(1.5)
        for label, weight in zip(LABELS, weights, strict=True):
            expected = 1.5 if label in {"B-MISC", "I-MISC"} else 1.0
            self.assertEqual(weight, expected)
        for invalid in (0.0, 0.5, -1.0, math.nan, math.inf):
            with self.subTest(weight=invalid), self.assertRaises(ValueError):
                TrainConfig(misc_loss_weight=invalid)
            with self.subTest(weight=invalid), self.assertRaises(ValueError):
                misc_class_weights(invalid)


class WeightedLossTests(unittest.TestCase):
    """Check numerical loss, gradients and masking with real CPU tensors."""

    def test_weighted_mean_and_ignored_gradients(self):
        import torch
        from torch.nn import functional

        torch.manual_seed(42)
        logits = torch.randn(1, 4, len(LABELS), requires_grad=True)
        labels = torch.tensor(
            [[LABEL2ID["B-LOC"], LABEL2ID["B-MISC"], LABEL2ID["I-MISC"], IGNORE_INDEX]]
        )
        individual = functional.cross_entropy(
            logits.reshape(-1, len(LABELS)),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        )
        expected = (individual[0] + 1.5 * individual[1] + 1.5 * individual[2]) / 4.0
        actual = weighted_misc_loss(logits, labels, 1.5)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            weighted_misc_loss(logits, labels, 1.0),
            functional.cross_entropy(
                logits.reshape(-1, len(LABELS)), labels.reshape(-1)
            ),
        )
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertEqual(logits.grad[0, 3].abs().sum().item(), 0.0)
        self.assertGreater(logits.grad[0, 1].abs().sum().item(), 0.0)

    def test_all_ignored_and_shape_error(self):
        import torch

        logits = torch.zeros(1, 2, len(LABELS), requires_grad=True)
        labels = torch.full((1, 2), IGNORE_INDEX)
        loss = weighted_misc_loss(logits, labels, 1.5)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertEqual(logits.grad.abs().sum().item(), 0.0)
        with self.assertRaisesRegex(ValueError, "shape"):
            weighted_misc_loss(logits, labels[:, :1], 1.5)

    def test_weighting_increases_relative_misc_gradient(self):
        import torch

        labels = torch.tensor([[LABEL2ID["B-LOC"], LABEL2ID["B-MISC"]]])
        regular = torch.zeros(1, 2, len(LABELS), requires_grad=True)
        weighted = torch.zeros_like(regular, requires_grad=True)
        weighted_misc_loss(regular, labels, 1.0).backward()
        weighted_misc_loss(weighted, labels, 1.5).backward()
        self.assertGreater(
            weighted.grad[0, 1].abs().sum().item(),
            regular.grad[0, 1].abs().sum().item(),
        )
        self.assertLess(
            weighted.grad[0, 0].abs().sum().item(),
            regular.grad[0, 0].abs().sum().item(),
        )

    def test_trainer_uses_standard_loss_for_evaluation(self):
        import tempfile

        import torch
        from transformers import (
            TrainingArguments,
            XLMRobertaConfig,
            XLMRobertaForTokenClassification,
        )

        from simple_ner.losses import misc_weighted_trainer

        model = XLMRobertaForTokenClassification(
            XLMRobertaConfig(
                vocab_size=20,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=20,
                num_labels=len(LABELS),
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
                classifier_dropout=0.0,
            )
        )
        inputs = {
            "input_ids": torch.tensor([[2, 3, 4]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "labels": torch.tensor([[0, LABEL2ID["B-MISC"], LABEL2ID["B-LOC"]]]),
        }
        with tempfile.TemporaryDirectory() as directory:
            trainer = misc_weighted_trainer()(
                model=model,
                args=TrainingArguments(
                    output_dir=directory, use_cpu=True, report_to="none"
                ),
                misc_loss_weight=1.5,
            )
            model.eval()
            with torch.no_grad():
                expected = model(**inputs).loss
                actual = trainer.compute_loss(model, dict(inputs))
            torch.testing.assert_close(actual, expected)
            model.train()
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            expected = weighted_misc_loss(outputs.logits, inputs["labels"], 1.5)
            actual = trainer.compute_loss(model, dict(inputs))
            torch.testing.assert_close(actual, expected)
