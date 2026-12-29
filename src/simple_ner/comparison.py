"""Evaluate local NER predictions on a fixed sample."""

import random
from time import perf_counter
from typing import Any

from .benchmark import synchronize
from .config import require_positive
from .data import gold_tags
from .inference import NERPredictor
from .metrics import classification_report


def sample_indices(
    dataset: Any, size: int, seed: int, entities_only: bool = False
) -> list[int]:
    """Select a reproducible sample, including negative examples by default."""
    require_positive("sample_size", size)
    if seed < 0:
        raise ValueError("seed cannot be negative.")
    candidates = (
        [i for i, tags in enumerate(dataset["ner_tags"]) if any(tags)]
        if entities_only
        else list(range(len(dataset)))
    )
    if not candidates:
        raise ValueError("No eligible test sentences.")
    return random.Random(seed).sample(candidates, min(size, len(candidates)))


def compare_models(
    predictor: NERPredictor,
    dataset: Any,
    sample_size: int = 40,
    seed: int = 42,
    batch_size: int = 32,
    entities_only: bool = False,
    repeatability_runs: int = 0,
) -> dict[str, Any]:
    """Report sample quality, batch throughput and prediction repeatability."""
    require_positive("batch_size", batch_size)
    if repeatability_runs != 0 and repeatability_runs < 2:
        raise ValueError("repeatability_runs must be zero or at least two.")
    indices = sample_indices(dataset, sample_size, seed, entities_only)
    selected = dataset.select(indices)
    gold = gold_tags(selected)
    sentences = list(selected["tokens"])
    predictor.predict_word_tags(sentences[:batch_size], batch_size)
    synchronize(predictor.device)
    start = perf_counter()
    local = [tags for tags, _ in predictor.predict_word_tags(sentences, batch_size)]
    synchronize(predictor.device)
    duration = perf_counter() - start
    if duration <= 0:
        raise RuntimeError("Comparison timer did not advance.")
    result: dict[str, Any] = {
        "seed": seed,
        "sample_indices": indices,
        "sentences": len(sentences),
        "entities_only": entities_only,
        "local": {
            "device": predictor.device,
            "precision": "fp32",
            "batch_size": batch_size,
            "metrics": classification_report(gold, local),
            "sentences_per_second": len(sentences) / duration,
            "amortized_ms_per_sentence": 1000 * duration / len(sentences),
        },
    }
    if repeatability_runs:
        # Compare independent results against a single fixed baseline.
        probe = sentences[0]
        local_runs = [
            predictor.predict_word_tags([probe])[0][0]
            for _ in range(repeatability_runs)
        ]
        repeatability: dict[str, Any] = {
            "runs": repeatability_runs,
            "local_same_tags": all(tags == local_runs[0] for tags in local_runs),
        }
        result["repeatability"] = repeatability
    return result
