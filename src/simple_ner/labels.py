"""WikiNEuRal BIO labels and shared entity-span decoding."""

from collections.abc import Sequence
from numbers import Integral

LABELS = (
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-MISC",
    "I-MISC",
)
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}
ENTITY_TYPES = frozenset({"PER", "ORG", "LOC", "MISC"})
IGNORE_INDEX = -100

Span = tuple[str, int, int]


def decode_label(label_id: int) -> str:
    """Convert a valid WikiNEuRal integer ID to its BIO label."""
    if (
        not isinstance(label_id, Integral)
        or isinstance(label_id, bool)
        or label_id not in ID2LABEL
    ):
        raise ValueError(f"Unknown NER label ID: {label_id!r}.")
    return ID2LABEL[int(label_id)]


def bio_to_spans(tags: Sequence[str]) -> list[Span]:
    """Decode BIO tags into (type, first word, last word), inclusive.

    An orphan I-tag or an I-tag with a different entity type starts a new
    entity. Unknown labels are rejected instead of silently becoming O.
    """
    spans: list[Span] = []
    current: Span | None = None
    for index, tag in enumerate(tags):
        if tag not in LABEL2ID:
            raise ValueError(f"Unknown BIO tag: {tag!r}.")
        if tag == "O":
            if current is not None:
                spans.append(current)
            current = None
        elif tag.startswith("B-") or current is None or current[0] != tag[2:]:
            if current is not None:
                spans.append(current)
            current = (tag[2:], index, index)
        else:
            current = (current[0], current[1], index)
    if current is not None:
        spans.append(current)
    return spans


def validate_example(words: Sequence[str], label_ids: Sequence[int]) -> None:
    """Check one annotated sentence for usable words and valid BIO IDs."""
    if len(words) != len(label_ids):
        raise ValueError("The number of words and labels must match.")
    if not words:
        raise ValueError("Annotated sentences must contain at least one word.")
    if any(not isinstance(word, str) or not word for word in words):
        raise ValueError("Every annotated word must be a non-empty string.")
    for label_id in label_ids:
        decode_label(label_id)
