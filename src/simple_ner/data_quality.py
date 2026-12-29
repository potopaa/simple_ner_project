"""Deterministic training-only sampling and non-destructive annotation audits."""

import math
import random
from collections import Counter, defaultdict
from typing import Any

from .config import TrainConfig
from .data import gold_tags, select_subset


def audit_dataset(dataset: Any) -> dict[str, Any]:
    """Count exact duplicates, conflicting labels and malformed BIO transitions.

    No raw text is returned and no examples are automatically relabeled.
    """
    labels = gold_tags(dataset)
    occurrences: dict[tuple[str, ...], Counter] = defaultdict(Counter)
    counts: Counter = Counter()
    for row, tags in zip(dataset, labels, strict=True):
        words = tuple(row["tokens"])
        occurrences[words][tuple(tags)] += 1
        previous = "O"
        for tag in tags:
            counts[tag] += 1
            if tag.startswith("I-") and previous not in ("B-" + tag[2:], tag):
                counts["invalid_bio"] += 1
            previous = tag
    return {
        "sentences": len(dataset),
        "unique_token_sequences": len(occurrences),
        "exact_duplicate_rows": sum(
            n - 1 for variants in occurrences.values() for n in variants.values()
        ),
        "conflicting_label_groups": sum(len(v) > 1 for v in occurrences.values()),
        "invalid_bio_transitions": counts.pop("invalid_bio", 0),
        "tag_counts": dict(sorted(counts.items())),
    }


def training_overlap(train: Any, validation: Any) -> int:
    """Count validation sentences whose exact tokens also occur in training."""
    words = {tuple(row["tokens"]) for row in train}
    return sum(tuple(row["tokens"]) in words for row in validation)


def select_training(dataset: Any, config: TrainConfig) -> Any:
    """Use a seed-controlled training strategy without touching validation.

    Entity sampling selects without replacement from the source pool using
    weighted random priorities. Deduplication removes only identical annotated
    rows; conflicting gold labels are preserved for review.
    """
    seed = config.seed if config.sample_seed is None else config.sample_seed
    if config.sampling == "random":
        return select_subset(dataset, config.train_limit, seed)
    if config.sampling == "deduplicated":
        seen = set()
        indices = []
        for i, row in enumerate(dataset):
            key = (tuple(row["tokens"]), tuple(row["ner_tags"]))
            if key not in seen:
                seen.add(key)
                indices.append(i)
        return select_subset(dataset.select(indices), config.train_limit, seed)
    rng = random.Random(seed)
    priorities = []
    focus = "B-" + config.sampling_entity
    for i, tags in enumerate(gold_tags(dataset)):
        weight = config.sampling_boost if focus in tags else 1.0
        priority = -math.log(max(rng.random(), 1e-300)) / weight
        priorities.append((priority, i))
    count = min(config.train_limit or len(dataset), len(dataset))
    indices = [i for _, i in sorted(priorities)[:count]]
    return dataset.select(indices)
