"""Diagnose NER errors without changing exact-match evaluation semantics."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .data import gold_tags
from .inference import NERPredictor
from .labels import ENTITY_TYPES, LABELS, Span, bio_to_spans
from .metrics import classification_report

KINDS = tuple(sorted(ENTITY_TYPES))
ERROR_TYPES = (
    "wrong_type",
    "wrong_boundary",
    "wrong_boundary_and_type",
    "missed",
    "spurious",
)
NO_ENTITY = "NONE"


@dataclass(frozen=True)
class Alignment:
    """A diagnostic pair of inclusive word spans; either side may be absent."""

    category: str
    gold: Span | None
    predicted: Span | None


def align_spans(gold: Sequence[Span], predicted: Sequence[Span]) -> list[Alignment]:
    """Pair exact matches, same-boundary type errors, then overlapping spans.

    For remaining overlaps, greedily choose the largest intersection over union,
    then the largest intersection, then matching type and stable word order.
    Pair each span at most once. Unpaired gold/predicted spans are missed/spurious.
    This heuristic is diagnostic only; partial matches never become true positives.
    """
    remaining_gold = set(gold)
    remaining_pred = set(predicted)
    result = []

    def pair(category: str, g: Span, p: Span) -> None:
        """Record and consume one gold span and one predicted span."""
        result.append(Alignment(category, g, p))
        remaining_gold.remove(g)
        remaining_pred.remove(p)

    for span in sorted(
        remaining_gold & remaining_pred, key=lambda s: (s[1], s[2], s[0])
    ):
        pair("exact", span, span)

    pred_by_bounds = {(p[1], p[2]): p for p in remaining_pred}
    for g in sorted(remaining_gold, key=lambda s: (s[1], s[2], s[0])):
        p = pred_by_bounds.get((g[1], g[2]))
        if p is not None:
            pair("wrong_type", g, p)

    candidates = []
    for g in remaining_gold:
        for p in remaining_pred:
            overlap = min(g[2], p[2]) - max(g[1], p[1]) + 1
            if overlap > 0:
                union = max(g[2], p[2]) - min(g[1], p[1]) + 1
                key = (
                    -overlap / union,
                    -overlap,
                    g[0] != p[0],
                    g[1],
                    g[2],
                    g[0],
                    p[1],
                    p[2],
                    p[0],
                )
                candidates.append((key, g, p))
    for _, g, p in sorted(candidates):
        if g in remaining_gold and p in remaining_pred:
            kind = "wrong_boundary" if g[0] == p[0] else "wrong_boundary_and_type"
            pair(kind, g, p)
    result.extend(
        Alignment("missed", g, None)
        for g in sorted(remaining_gold, key=lambda s: (s[1], s[2], s[0]))
    )
    result.extend(
        Alignment("spurious", None, p)
        for p in sorted(remaining_pred, key=lambda s: (s[1], s[2], s[0]))
    )
    return result


def _span_detail(span: Span | None, words: Sequence[str]) -> dict[str, Any] | None:
    """Describe an entity using inclusive original-word offsets and text."""
    if span is None:
        return None
    kind, first, last = span
    return {
        "type": kind,
        "first_word": first,
        "last_word": last,
        "text": " ".join(words[first : last + 1]),
    }


def analyze_predictions(
    sentences: Sequence[Sequence[str]],
    gold: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[str]],
    max_examples: int = 3,
) -> dict[str, Any]:
    """Count exact errors, align spans and retain bounded diagnostic examples.

    Examples are the first errors per category and focal entity type in the
    selected row order. They illustrate failure modes, not a random sample.
    For a spurious entity the focal type is its predicted type; otherwise gold.
    Set max_examples=0 to omit all sentence text and tag arrays.
    """
    if max_examples < 0:
        raise ValueError("max_examples cannot be negative.")
    if not sentences:
        raise ValueError("Error analysis requires at least one labeled sentence.")
    if len(sentences) != len(gold) or len(sentences) != len(predicted):
        raise ValueError("Sentence counts differ among tokens, gold and predictions.")
    for i, (words, expected, actual) in enumerate(
        zip(sentences, gold, predicted, strict=True)
    ):
        if not words or len(words) != len(expected) or len(words) != len(actual):
            raise ValueError(f"Word and tag counts differ or sentence {i} is empty.")
    # Shared metric implementation checks BIO validity and supplies exact scores.
    metrics = classification_report(gold, predicted)
    categories = {category: 0 for category in ("exact", *ERROR_TYPES)}
    types = {
        kind: {
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
            "gold_errors": {category: 0 for category in ERROR_TYPES},
            "predicted_errors": {category: 0 for category in ERROR_TYPES},
        }
        for kind in KINDS
    }
    matrix = {g: {p: 0 for p in (*KINDS, NO_ENTITY)} for g in (*KINDS, NO_ENTITY)}
    bio_matrix = {g: {p: 0 for p in LABELS} for g in LABELS}
    examples: dict[str, dict[str, list[dict[str, Any]]]] = {
        category: {kind: [] for kind in KINDS} for category in ERROR_TYPES
    }
    incorrect_sentences = 0
    for i, (words, expected, actual) in enumerate(
        zip(sentences, gold, predicted, strict=True)
    ):
        for g, p in zip(expected, actual, strict=True):
            bio_matrix[g][p] += 1
        alignments = align_spans(bio_to_spans(expected), bio_to_spans(actual))
        incorrect_sentences += any(item.category != "exact" for item in alignments)
        for item in alignments:
            categories[item.category] += 1
            gold_kind = item.gold[0] if item.gold is not None else NO_ENTITY
            pred_kind = item.predicted[0] if item.predicted is not None else NO_ENTITY
            matrix[gold_kind][pred_kind] += 1
            if item.category == "exact":
                types[gold_kind]["true_positive"] += 1
                continue
            if item.gold is not None:
                types[gold_kind]["false_negative"] += 1
                types[gold_kind]["gold_errors"][item.category] += 1
            if item.predicted is not None:
                types[pred_kind]["false_positive"] += 1
                types[pred_kind]["predicted_errors"][item.category] += 1
            focal_kind = gold_kind if item.gold is not None else pred_kind
            bucket = examples[item.category][focal_kind]
            if len(bucket) < max_examples:
                bucket.append(
                    {
                        "selected_row_index": i,
                        "tokens": list(words),
                        "gold_tags": list(expected),
                        "predicted_tags": list(actual),
                        "gold": _span_detail(item.gold, words),
                        "predicted": _span_detail(item.predicted, words),
                    }
                )
    totals = {
        key: sum(row[key] for row in types.values())
        for key in ("true_positive", "false_positive", "false_negative")
    }
    # Exact counts are independent of the diagnostic pairing.
    for kind, counts in types.items():
        counts["gold_support"] = counts["true_positive"] + counts["false_negative"]
        counts["predicted_count"] = counts["true_positive"] + counts["false_positive"]
        if counts["gold_support"] != metrics[kind]["support"]:
            raise RuntimeError(
                "Diagnostic accounting disagrees with exact-match support."
            )
    totals["gold_support"] = totals["true_positive"] + totals["false_negative"]
    totals["predicted_count"] = totals["true_positive"] + totals["false_positive"]
    return {
        "sentences": len(sentences),
        "words": sum(map(len, sentences)),
        "sentences_with_entity_errors": incorrect_sentences,
        "metrics": metrics,
        "exact_counts": totals,
        "per_type_counts": types,
        "alignment_counts": categories,
        "span_alignment_matrix": matrix,
        "bio_word_confusion_matrix": bio_matrix,
        "examples_per_category_and_type": max_examples,
        "examples": examples,
    }


def analyze_model(
    predictor: NERPredictor, dataset: Any, batch_size: int = 64, max_examples: int = 3
) -> dict[str, Any]:
    """Run FP32 inference on the labeled rows and diagnose word-level predictions."""
    expected = gold_tags(dataset)
    if not expected:
        raise ValueError("Error analysis requires at least one labeled sentence.")
    sentences = list(dataset["tokens"])
    predicted = [
        tags for tags, _ in predictor.predict_word_tags(sentences, batch_size, "fp32")
    ]
    return analyze_predictions(sentences, expected, predicted, max_examples)
