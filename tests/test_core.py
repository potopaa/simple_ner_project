"""Dependency-light regression tests for NER logic and user-facing workflows."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO

from simple_ner.benchmark import percentile
from simple_ner.cli import main
from simple_ner.comparison import sample_indices
from simple_ner.config import TrainConfig
from simple_ner.cost import estimate_costs
from simple_ner.inference import entities_from_tags, simple_tokenize
from simple_ner.labels import bio_to_spans, decode_label, validate_example
from simple_ner.metrics import classification_report, span_metrics
from simple_ner.training import reconstruct_sequences


class LabelsAndMetricsTests(unittest.TestCase):
    """Exercise BIO decoding, exact spans and shape validation."""

    def test_bio_orphan_and_type_change(self):
        self.assertEqual(
            bio_to_spans(["I-ORG", "I-ORG", "I-PER", "O", "B-LOC"]),
            [("ORG", 0, 1), ("PER", 2, 2), ("LOC", 4, 4)],
        )

    def test_wrong_span_is_not_a_partial_match(self):
        self.assertEqual(
            span_metrics([["B-ORG", "I-ORG", "I-ORG"]], [["B-ORG", "I-ORG", "O"]])[
                "f1"
            ],
            0.0,
        )

    def test_sentence_identity_and_report(self):
        gold = [["B-PER", "O"], ["O", "B-LOC"]]
        predicted = [["B-PER", "O"], ["B-LOC", "O"]]
        result = classification_report(gold, predicted)
        self.assertEqual(result["ALL"]["f1"], 0.5)
        self.assertEqual(result["PER"]["f1"], 1.0)
        self.assertEqual(result["LOC"]["support"], 1)
        self.assertEqual(result["MISC"]["support"], 0)

    def test_empty_gold_and_prediction(self):
        self.assertEqual(span_metrics([["O"]], [["O"]])["f1"], 0.0)

    def test_invalid_shapes_and_labels(self):
        for call in (
            lambda: span_metrics([["O"]], []),
            lambda: span_metrics([["O"]], [["O", "O"]]),
            lambda: bio_to_spans(["B-OTHER"]),
            lambda: decode_label(-1),
            lambda: decode_label(9),
            lambda: validate_example(["a", "b"], [0]),
            lambda: validate_example([""], [0]),
        ):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()

    def test_reassembly_across_window_boundary(self):
        gold, pred = reconstruct_sequences(
            [[-100, 3, 4, -100], [-100, 4, 0, -100], [-100, 5, -100, -100]],
            [[-100, 3, 4, -100], [-100, 4, 0, -100], [-100, 5, -100, -100]],
            [0, 0, 1],
            [4, 1],
        )
        self.assertEqual(gold, [["B-ORG", "I-ORG", "I-ORG", "O"], ["B-LOC"]])
        self.assertEqual(span_metrics(gold, pred)["f1"], 1.0)
        with self.assertRaises(ValueError):
            reconstruct_sequences([[1]], [[1]], [0], [2])


class ExtractionTests(unittest.TestCase):
    """Check exact raw-text offsets."""

    def test_offsets_with_unicode_and_extra_spaces(self):
        text = "  Tim  Cook visited L’viv."
        self.assertEqual(
            simple_tokenize(text), ["Tim", "Cook", "visited", "L’viv", "."]
        )
        entities = entities_from_tags(
            text, ["B-PER", "I-PER", "O", "B-LOC", "O"], [0.9, 0.7, 1, 0.8, 1]
        )
        self.assertEqual(entities[0]["text"], "Tim  Cook")
        self.assertEqual(entities[0]["confidence"], 0.8)
        for entity in entities:
            self.assertEqual(text[entity["start"] : entity["end"]], entity["text"])

    def test_empty_text(self):
        self.assertEqual(entities_from_tags("  ", [], []), [])

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            entities_from_tags("London", [], [])


class WorkflowTests(unittest.TestCase):
    """Cover sampling, cost arithmetic, CLI output and numeric edge cases."""

    def test_sampling_is_reproducible_and_includes_negative_rows(self):
        class FakeDataset:
            def __len__(self):
                return 3

            def __getitem__(self, key):
                self.assert_key(key)
                return [[0], [1], [5]]

            @staticmethod
            def assert_key(key):
                if key != "ner_tags":
                    raise AssertionError(key)

        dataset = FakeDataset()
        self.assertEqual(sample_indices(dataset, 2, 42), sample_indices(dataset, 2, 42))
        self.assertEqual(set(sample_indices(dataset, 99, 42)), {0, 1, 2})
        self.assertEqual(set(sample_indices(dataset, 99, 42, True)), {1, 2})

    def test_cost_formulas_and_validation(self):
        result = estimate_costs(1_000_000, 100, 0.5)
        self.assertAlmostEqual(result["local_variable_cost_usd"], 1.3888888889)
        self.assertAlmostEqual(result["local_compute_hours"], 2.7777777778)
        with self.assertRaises(ValueError):
            estimate_costs(1, 0, 1)
        with self.assertRaises(ValueError):
            estimate_costs(1, 1, float("nan"))

    def test_percentile(self):
        self.assertEqual(percentile([1, 3, 2], 50), 2)
        self.assertAlmostEqual(percentile([1, 3], 95), 2.9)
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_invalid_training_configuration(self):
        for kwargs in ({"max_length": 0}, {"train_limit": -1}, {"epochs": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs)

    def test_cost_cli_output(self):
        output = StringIO()
        with redirect_stdout(output):
            code = main(
                [
                    "cost",
                    "--monthly-texts",
                    "1000",
                    "--sentences-per-second",
                    "10",
                    "--compute-price-per-hour",
                    "1",
                ]
            )
        self.assertEqual(code, 0)
        self.assertAlmostEqual(
            json.loads(output.getvalue())["local_variable_cost_usd"], 1 / 36
        )


if __name__ == "__main__":
    unittest.main()
