"""Load, validate, sample and inspect the English WikiNEuRal splits."""

from collections import Counter
from typing import Any

from .config import DEFAULT_DATASET, DEFAULT_DATASET_CONFIG, DEFAULT_SEED
from .labels import LABELS, decode_label, validate_example

SPLIT_NAMES = {"train": "train_en", "validation": "val_en", "test": "test_en"}


def load_splits(
    names: tuple[str, ...],
    dataset_id: str = DEFAULT_DATASET,
    dataset_config: str = DEFAULT_DATASET_CONFIG,
) -> dict[str, Any]:
    """Load only requested English splits using WikiNEuRal's split convention."""
    from datasets import load_dataset

    if not names or any(name not in SPLIT_NAMES for name in names):
        raise ValueError(f"Expected one or more of {tuple(SPLIT_NAMES)}.")
    datasets = load_dataset(
        dataset_id, dataset_config, split=[SPLIT_NAMES[name] for name in names]
    )
    result = dict(zip(names, datasets, strict=True))
    for name, split in result.items():
        if not {"tokens", "ner_tags"}.issubset(split.column_names):
            raise ValueError(f"Split {name!r} must contain tokens and ner_tags.")
        feature = getattr(split.features["ner_tags"], "feature", None)
        feature_names = getattr(feature, "names", None)
        if feature_names is not None and tuple(feature_names) != LABELS:
            raise ValueError(f"Split {name!r} has an incompatible label mapping.")
        if len(split) == 0:
            raise ValueError(f"Split {name!r} is empty.")
    return result


def select_subset(dataset: Any, limit: int, seed: int = DEFAULT_SEED) -> Any:
    """Return a seeded subset, or the entire split when limit is zero."""
    if seed < 0:
        raise ValueError("seed cannot be negative.")
    if limit < 0:
        raise ValueError("Dataset limit cannot be negative.")
    if limit == 0 or limit >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(limit))


def gold_tags(dataset: Any) -> list[list[str]]:
    """Validate all rows and return their original word-level BIO sequences."""
    results = []
    for row in dataset:
        validate_example(row["tokens"], row["ner_tags"])
        results.append([decode_label(tag) for tag in row["ner_tags"]])
    return results


def inspect_split(dataset: Any) -> dict[str, Any]:
    """Describe dataset size, entity counts and an annotated sample."""
    tags = gold_tags(dataset)
    counts = Counter(tag[2:] for seq in tags for tag in seq if tag.startswith("B-"))
    example_index = next(
        (i for i, seq in enumerate(tags) if "B-PER" in seq and "B-ORG" in seq), 0
    )
    return {
        "sentences": len(dataset),
        "words": sum(map(len, tags)),
        "begin_tag_counts": dict(sorted(counts.items())),
        "example": [
            {"word": word, "label": label}
            for word, label in zip(
                dataset[example_index]["tokens"], tags[example_index], strict=True
            )
        ],
    }
