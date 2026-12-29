"""Consistent exact-match, entity-level metrics for every NER approach."""

from collections.abc import Sequence

from .labels import ENTITY_TYPES, bio_to_spans

EntityKey = tuple[int, str, int, int]


def _entity_sets(
    gold: Sequence[Sequence[str]], predicted: Sequence[Sequence[str]]
) -> tuple[set[EntityKey], set[EntityKey]]:
    """Build sentence-aware entity sets after validating sequence lengths."""
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted sentence counts differ.")
    for index, (expected, actual) in enumerate(zip(gold, predicted, strict=True)):
        if len(expected) != len(actual):
            raise ValueError(f"Word counts differ in sentence {index}.")
    true = {(i, *span) for i, tags in enumerate(gold) for span in bio_to_spans(tags)}
    pred = {
        (i, *span) for i, tags in enumerate(predicted) for span in bio_to_spans(tags)
    }
    return true, pred


def _scores(true: set[EntityKey], pred: set[EntityKey]) -> dict[str, float | int]:
    """Calculate micro precision, recall, F1 and gold support."""
    tp = len(true & pred)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": len(true)}


def span_metrics(
    gold: Sequence[Sequence[str]], predicted: Sequence[Sequence[str]]
) -> dict[str, float | int]:
    """Return micro metrics for entities with exactly matching type and span."""
    return _scores(*_entity_sets(gold, predicted))


def classification_report(
    gold: Sequence[Sequence[str]], predicted: Sequence[Sequence[str]]
) -> dict[str, dict[str, float | int]]:
    """Report each entity type and one overall micro-average."""
    true, pred = _entity_sets(gold, predicted)
    report = {
        kind: _scores(
            {item for item in true if item[1] == kind},
            {item for item in pred if item[1] == kind},
        )
        for kind in sorted(ENTITY_TYPES)
    }
    report["ALL"] = _scores(true, pred)
    return report
