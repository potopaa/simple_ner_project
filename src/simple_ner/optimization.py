"""Optional inference optimizations and quality parity checks."""

from copy import deepcopy
from typing import Any

from .data import gold_tags
from .inference import NERPredictor
from .metrics import classification_report


def dynamic_int8(predictor: NERPredictor) -> NERPredictor:
    """Create a separate CPU-only dynamically quantized Linear model."""
    import torch

    if predictor.device != "cpu":
        raise ValueError("Dynamic INT8 comparison is CPU-only.")
    clone = deepcopy(predictor)
    clone.model = torch.ao.quantization.quantize_dynamic(
        clone.model.eval(), {torch.nn.Linear}, dtype=torch.qint8
    )
    return clone


def compare_predictions(
    reference: NERPredictor,
    candidate: NERPredictor,
    dataset: Any,
    batch_size: int = 16,
    candidate_precision: str = "fp32",
) -> dict[str, Any]:
    """Report exact entity scores, sentence/tag agreement on identical rows."""
    gold = gold_tags(dataset)
    if not gold:
        raise ValueError("Comparison requires labeled rows.")
    original = [
        tags for tags, _ in reference.predict_word_tags(dataset["tokens"], batch_size)
    ]
    changed = [
        tags
        for tags, _ in candidate.predict_word_tags(
            dataset["tokens"], batch_size, candidate_precision
        )
    ]
    return {
        "reference": classification_report(gold, original),
        "candidate": classification_report(gold, changed),
        "sentence_agreement": sum(
            a == b for a, b in zip(original, changed, strict=True)
        )
        / len(gold),
        "word_agreement": sum(
            x == y
            for a, b in zip(original, changed, strict=True)
            for x, y in zip(a, b, strict=True)
        )
        / sum(map(len, gold)),
    }
