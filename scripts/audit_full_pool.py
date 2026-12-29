"""Audit the full English training pool and preview registered sampling policies.

This CPU-only companion uses the qualified package without modifying its
training source, loading model weights, or requesting the held-out test split.
"""

import argparse
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from simple_ner.checkpoints import source_digest
from simple_ner.config import TrainConfig
from simple_ner.data import load_splits, select_subset
from simple_ner.data_quality import select_training
from simple_ner.experiments import load_plan, report_session
from simple_ner.labels import ENTITY_TYPES, LABELS, bio_to_spans, validate_example

PROFILES = ("improve_06_scale", "improve_06_sampling", "improve_06_dedup")
RowIndex = dict[bytes, Counter[bytes]]


def encode(value: Any) -> bytes:
    """Use the same deterministic UTF-8 JSON encoding as the training digest."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def quantile(lengths: Counter[int], fraction: float) -> int:
    """Return the nearest-rank word-count quantile of a nonempty histogram."""
    position = math.ceil(sum(lengths.values()) * fraction)
    total = 0
    for length, frequency in sorted(lengths.items()):
        total += frequency
        if total >= position:
            return length
    raise ValueError("Cannot compute a quantile for an empty histogram.")


def scan(dataset: Any, name: str = "") -> tuple[dict[str, Any], RowIndex]:
    """Count annotation, duplicate and length statistics in one ordered pass."""
    if not len(dataset):
        raise ValueError("Cannot audit an empty split.")
    index: RowIndex = defaultdict(Counter)
    digest = hashlib.sha256()
    tag_counts = Counter(dict.fromkeys(LABELS, 0))
    mentions = Counter(dict.fromkeys(sorted(ENTITY_TYPES), 0))
    coverage = Counter(dict.fromkeys(sorted(ENTITY_TYPES), 0))
    lengths: Counter[int] = Counter()
    number = invalid_transitions = invalid_rows = empty_entities = 0
    for number, row in enumerate(dataset, 1):
        tokens, ids = row["tokens"], row["ner_tags"]
        validate_example(tokens, ids)
        digest.update(encode([tokens, ids]))
        digest.update(b"\n")
        # Store only compact signatures, not original dataset text.
        token_key = hashlib.sha256(encode(tokens)).digest()
        label_key = hashlib.sha256(encode(ids)).digest()
        index[token_key][label_key] += 1
        tags = [LABELS[int(i)] for i in ids]
        tag_counts.update(tags)
        spans = bio_to_spans(tags)
        mentions.update(kind for kind, _, _ in spans)
        coverage.update({kind for kind, _, _ in spans})
        empty_entities += not spans
        lengths[len(tokens)] += 1
        previous = "O"
        invalid = 0
        for tag in tags:
            if tag.startswith("I-") and previous not in ("B-" + tag[2:], tag):
                invalid += 1
            previous = tag
        invalid_transitions += invalid
        invalid_rows += bool(invalid)
        if name and number % 10000 == 0:
            print(f"{name}: scanned {number:,}/{len(dataset):,} rows", flush=True)
    rows = len(dataset)
    if number != rows:
        raise ValueError("Dataset iteration length differs from reported row count.")
    words = sum(length * count for length, count in lengths.items())
    unique_annotated = sum(len(counts) for counts in index.values())
    report = {
        "identity": {"sentences": rows, "sha256": digest.hexdigest()},
        "sentences": rows,
        "words": words,
        "unique_token_sequences": len(index),
        "unique_annotated_rows": unique_annotated,
        "exact_duplicate_rows": rows - unique_annotated,
        "conflicting_label_groups": sum(len(counts) > 1 for counts in index.values()),
        "rows_in_conflicting_label_groups": sum(
            sum(counts.values()) for counts in index.values() if len(counts) > 1
        ),
        "invalid_bio_transitions": invalid_transitions,
        "rows_with_invalid_bio": invalid_rows,
        "rows_without_entities": empty_entities,
        "tag_counts": dict(tag_counts),
        "entity_span_counts": dict(mentions),
        "rows_with_entity_type": dict(coverage),
        "word_length": {
            "min": min(lengths),
            "mean": words / rows,
            "p50": quantile(lengths, 0.5),
            "p95": quantile(lengths, 0.95),
            "max": max(lengths),
        },
    }
    return report, index


def overlap(train: RowIndex, val: RowIndex) -> dict[str, int]:
    """Count validation rows with matching training tokens or annotations.

    Exact annotated matches and conflicting-label matches may overlap:
    a training group can contain both the same and a different annotation.
    """
    token_rows = annotated_rows = conflicting_rows = 0
    for token_key in val.keys() & train.keys():
        variants = train[token_key]
        for label_key, count in val[token_key].items():
            token_rows += count
            annotated_rows += count if label_key in variants else 0
            conflicting_rows += count if any(k != label_key for k in variants) else 0
    return {
        "validation_rows_with_matching_tokens": token_rows,
        "validation_rows_with_matching_annotation": annotated_rows,
        "validation_rows_with_conflicting_training_annotation": conflicting_rows,
    }


def audit_pool(plan: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Check reference identities, audit full training and preview exact policies."""
    config = TrainConfig(**plan["reference_config"])
    train, validation = raw["train"], raw["validation"]
    reference = select_subset(train, config.train_limit, config.seed)
    print("Checking fixed reference and validation identities...", flush=True)
    ref_report, ref_index = scan(reference, "reference train")
    val_report, val_index = scan(validation, "validation")
    if ref_report["identity"] != plan["reference_train"]:
        raise ValueError("Reference training rows changed; audit is not comparable.")
    if val_report["identity"] != plan["reference_validation"]:
        raise ValueError("Validation rows changed; audit is not comparable.")
    print("Auditing the entire English training pool...", flush=True)
    full_report, full_index = scan(train, "full train")
    full_overlap = overlap(full_index, val_index)
    del full_index
    previews = {}
    for profile_id in PROFILES:
        profile = plan["profiles"][profile_id]
        preview_config = TrainConfig(
            **{**plan["reference_config"], **profile["changes"]}
        )
        print(f"Previewing registered policy: {profile_id}", flush=True)
        selected = select_training(train, preview_config)
        stats, index = scan(selected, profile_id)
        previews[profile_id] = {
            "changes": profile["changes"],
            "data": stats,
            "overlap": overlap(index, val_index),
        }
    return {
        "schema_version": 1,
        "dataset": {
            "id": config.dataset_id,
            "config": config.dataset_config,
            "splits": ["train_en", "val_en"],
            "seed": config.seed,
        },
        "reference_identities_verified": True,
        "full_train": full_report,
        "validation": val_report,
        "full_train_validation_overlap": full_overlap,
        "reference_train": ref_report,
        "reference_train_validation_overlap": overlap(ref_index, val_index),
        "registered_policy_previews": previews,
        "method": {
            "duplicate_definition": "Identical ordered words and gold label IDs.",
            "conflict_definition": "Same ordered words, different gold label IDs.",
            "matching": "SHA-256 signatures of exact ordered JSON sequences.",
            "entity_counts": "Existing evaluator BIO-to-span rule, including orphan I.",
            "length_unit": "Words, not model subword tokens.",
            "raw_dataset_text_exported": False,
            "held_out_test_requested": False,
            "gold_labels_modified": False,
            "training_performed": False,
        },
    }


def main() -> int:
    """Run the full CPU audit and publish a compact verified report on Drive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--drive-runs", type=Path, required=True)
    args = parser.parse_args()
    plan = load_plan(args.project / "configs/experiments.json")
    current_source = source_digest()
    from verify_release import verify

    verify(args.project)
    expected = json.loads((args.project / "results/release_manifest.json").read_text())[
        "source_sha256"
    ]
    if current_source != expected:
        raise RuntimeError("Installed package differs from the current release.")
    for package in ("datasets", "numpy"):
        if version(package) != plan["reference_dependencies"][package]:
            raise RuntimeError(f"{package} differs from the reference data runtime.")
    config = TrainConfig(**plan["reference_config"])
    print("Loading English train and validation (no test or model)...", flush=True)
    raw = load_splits(("train", "validation"), config.dataset_id, config.dataset_config)
    audit = audit_pool(plan, raw)
    audit["environment"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "datasets": version("datasets"),
        "numpy": version("numpy"),
        "package_source_sha256": current_source,
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = report_session(
        args.drive_runs / "_data_audit_full", {"full_pool_audit": audit}
    )
    print(f"RESULT_PATH={path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
