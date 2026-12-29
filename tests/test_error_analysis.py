"""Regression tests for deterministic entity error accounting and CLI reports."""

import unittest
from unittest.mock import Mock, patch

from simple_ner.cli import build_parser, dispatch
from simple_ner.error_analysis import align_spans, analyze_model, analyze_predictions
from simple_ner.metrics import classification_report


class ErrorAnalysisTests(unittest.TestCase):
    """Exercise exact metrics, diagnostic categories, and bounded examples."""

    def setUp(self):
        self.words = [
            ["Alice", "met", "New", "York", "and", "Acme", "Labs", "in", "Paris", "."]
        ]
        self.gold = [
            ["B-PER", "O", "B-LOC", "I-LOC", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"]
        ]
        self.pred = [
            ["B-PER", "O", "B-ORG", "I-ORG", "O", "B-ORG", "O", "B-MISC", "O", "O"]
        ]

    def test_exact_counts_and_mixed_errors(self):
        report = analyze_predictions(self.words, self.gold, self.pred)
        self.assertEqual(report["metrics"], classification_report(self.gold, self.pred))
        self.assertEqual(
            report["exact_counts"],
            {
                "true_positive": 1,
                "false_positive": 3,
                "false_negative": 3,
                "gold_support": 4,
                "predicted_count": 4,
            },
        )
        self.assertEqual(
            report["alignment_counts"],
            {
                "exact": 1,
                "wrong_type": 1,
                "wrong_boundary": 1,
                "wrong_boundary_and_type": 0,
                "missed": 1,
                "spurious": 1,
            },
        )
        matrix = report["span_alignment_matrix"]
        self.assertEqual(matrix["PER"]["PER"], 1)
        self.assertEqual(matrix["LOC"]["ORG"], 1)
        self.assertEqual(matrix["LOC"]["NONE"], 1)
        self.assertEqual(matrix["NONE"]["MISC"], 1)
        self.assertEqual(report["per_type_counts"]["LOC"]["false_negative"], 2)
        self.assertEqual(report["per_type_counts"]["ORG"]["false_positive"], 2)
        self.assertEqual(report["sentences_with_entity_errors"], 1)
        self.assertEqual(
            sum(
                sum(row.values())
                for row in report["bio_word_confusion_matrix"].values()
            ),
            10,
        )

    def test_boundary_and_type_mismatch(self):
        report = analyze_predictions(
            [["New", "York", "University"]],
            [["B-ORG", "I-ORG", "I-ORG"]],
            [["B-LOC", "I-LOC", "O"]],
        )
        self.assertEqual(report["alignment_counts"]["wrong_boundary_and_type"], 1)
        self.assertEqual(report["exact_counts"]["false_positive"], 1)
        self.assertEqual(report["exact_counts"]["false_negative"], 1)
        example = report["examples"]["wrong_boundary_and_type"]["ORG"][0]
        self.assertEqual(example["gold"]["text"], "New York University")
        self.assertEqual(example["predicted"]["last_word"], 1)
        self.assertEqual(example["predicted"]["type"], "LOC")

    def test_split_merge_and_stable_tie_breaking(self):
        gold = [("LOC", 0, 3)]
        pred = [("LOC", 0, 1), ("LOC", 2, 3)]
        split = align_spans(gold, pred)
        self.assertEqual(split[0].predicted, ("LOC", 0, 1))
        self.assertEqual(split[1].category, "spurious")
        merged = align_spans(pred, gold)
        self.assertEqual(merged[0].gold, ("LOC", 0, 1))
        self.assertEqual(merged[1].category, "missed")
        self.assertEqual(split, align_spans(gold, list(reversed(pred))))

    def test_distinct_non_overlapping_neighbors(self):
        items = align_spans([("PER", 0, 0)], [("PER", 1, 1)])
        self.assertEqual([item.category for item in items], ["missed", "spurious"])

    def test_examples_are_bounded_per_focal_type(self):
        report = analyze_predictions(
            self.words * 4, self.gold * 4, self.pred * 4, max_examples=1
        )
        self.assertEqual(report["alignment_counts"]["wrong_type"], 4)
        self.assertEqual(len(report["examples"]["wrong_type"]["LOC"]), 1)
        self.assertEqual(
            report["examples"]["wrong_type"]["LOC"][0]["selected_row_index"], 0
        )
        private = analyze_predictions(self.words, self.gold, self.pred, max_examples=0)
        self.assertTrue(
            all(
                not bucket
                for row in private["examples"].values()
                for bucket in row.values()
            )
        )

    def test_all_outside_and_exact_sentences(self):
        report = analyze_predictions(
            [["hello"], ["Alice"]], [["O"], ["B-PER"]], [["O"], ["B-PER"]]
        )
        self.assertEqual(report["sentences_with_entity_errors"], 0)
        self.assertEqual(report["alignment_counts"]["exact"], 1)
        self.assertEqual(report["exact_counts"]["true_positive"], 1)
        self.assertEqual(report["bio_word_confusion_matrix"]["O"]["O"], 1)

    def test_invalid_inputs(self):
        for args in (
            ([], [], []),
            (self.words, [], self.pred),
            (self.words, [["O"]], self.pred),
            ([[]], [[]], [[]]),
            ([["x"]], [["BAD"]], [["O"]]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                analyze_predictions(*args)
        with self.assertRaises(ValueError):
            analyze_predictions(self.words, self.gold, self.pred, -1)

    def test_model_adapter_preserves_fp32_and_shared_metrics(self):
        class FakeDataset(list):
            def __getitem__(self, key):
                if isinstance(key, str):
                    return [row[key] for row in self]
                return super().__getitem__(key)

        dataset = FakeDataset([{"tokens": ["Alice"], "ner_tags": [1]}])
        predictor = Mock()
        predictor.predict_word_tags.return_value = [(["B-PER"], [0.9])]
        result = analyze_model(predictor, dataset, 8)
        predictor.predict_word_tags.assert_called_once_with([["Alice"]], 8, "fp32")
        self.assertEqual(result["metrics"]["ALL"]["f1"], 1.0)

    def test_cli_default_validation_and_explicit_test(self):
        parser = build_parser()
        default = parser.parse_args(["analyze-errors"])
        self.assertEqual(
            (default.split, default.limit, default.max_examples), ("validation", 0, 3)
        )
        args = parser.parse_args(
            ["analyze-errors", "--split", "test", "--max-examples", "0"]
        )
        self.assertEqual((args.split, args.max_examples), ("test", 0))
        predictor = Mock(device="cpu", max_length=256)
        data = [{"tokens": ["Alice"], "ner_tags": [1]}]
        with (
            patch("simple_ner.cli._get_predictor", return_value=predictor),
            patch("simple_ner.cli.load_splits", return_value={"test": data}) as load,
            patch(
                "simple_ner.error_analysis.analyze_model", return_value={"metrics": {}}
            ) as analysis,
        ):
            report = dispatch(args)
        load.assert_called_once_with(("test",), args.dataset, args.dataset_config)
        analysis.assert_called_once_with(predictor, data, args.batch_size, 0)
        self.assertEqual(report["analysis_config"]["split"], "test")
        self.assertEqual(report["analysis_config"]["selected_data"]["sentences"], 1)
