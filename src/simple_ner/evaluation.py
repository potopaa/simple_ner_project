"""Evaluate a saved model on an independently loaded labeled test split."""

from typing import Any

from .data import gold_tags
from .inference import NERPredictor
from .metrics import classification_report


def evaluate_model(
    predictor: NERPredictor, dataset: Any, batch_size: int = 64
) -> dict[str, Any]:
    """Compute full-sentence exact-match metrics over the supplied test rows."""
    gold = gold_tags(dataset)
    if not gold:
        raise ValueError("Evaluation requires at least one labeled sentence.")
    predicted = [
        tags for tags, _ in predictor.predict_word_tags(dataset["tokens"], batch_size)
    ]
    return {
        "sentences": len(gold),
        "words": sum(map(len, gold)),
        "metrics": classification_report(gold, predicted),
    }
