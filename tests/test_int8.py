"""Real CPU-only dynamic quantization integration test."""

import unittest

import test_integration as fixtures

from simple_ner.inference import NERPredictor
from simple_ner.optimization import compare_predictions, dynamic_int8


class Int8Tests(unittest.TestCase):
    """Check that the quantized model preserves the word prediction contract."""

    @classmethod
    def setUpClass(cls):
        """Create the shared tiny local model fixture."""
        fixtures.IntegrationTests.setUpClass.__func__(cls)

    def test_dynamic_int8_parity_report(self):
        """Keep an independent FP32 reference and score identical examples."""
        reference = NERPredictor.load(self.base, "cpu", max_length=16)
        candidate = dynamic_int8(reference)
        result = compare_predictions(reference, candidate, self.dataset, 2)
        self.assertIn("ALL", result["reference"])
        self.assertIn("ALL", result["candidate"])
        self.assertGreaterEqual(result["word_agreement"], 0.0)
        self.assertLessEqual(result["word_agreement"], 1.0)
        self.assertIsNot(reference.model, candidate.model)
