# Full English training-pool audit (CPU, measured)

## Purpose

The previous audit covered only the selected 10,000 reference training
rows and the 11,590 validation rows. This extension audits the entire
English WikiNEuRal training pool, verifies the original ordered
reference/validation fingerprints, and previews the three registered
IMPROVE-06 policies before committing GPU time.

## Scope

- Full `train_en` and `val_en`; no held-out test split is requested.
- Exact duplicate annotated rows and conflicting annotation groups.
- Exact token and annotation overlap with validation, counted in
  validation rows (not unique groups).
- BIO tag frequencies, invalid transitions and affected sentences.
- Entity span counts, per-type sentence coverage and entity-free rows.
- Word-length distribution (not subword sequence lengths or truncation).
- Actual registered 20k random, 10k MISC-aware and 10k deduplicated
  training selections: fingerprints, counts and overlap.

The SHA-256 signatures represent exact ordered JSON token and label
sequences; no normalization, approximate deduplication or raw text
export is applied. Two different annotations of the same token
sequence constitute a conflict, not a duplicate. A validation row may
both match an annotation and conflict with another annotation of the
same training tokens. BIO span counts use the existing evaluator's
orphan-I behavior; invalid BIO counts are reported separately. Gold
labels are never rewritten. This is an audit, not a quality score.

The preview reuses the original selection implementation and immutable
registry. It reports the resulting distribution but does not tune
sampling settings, remove rows from the original dataset, train a
model, or alter the existing held-out evaluation policy. Exact
duplicates or overlap do not necessarily mean the dataset is invalid.
If the full pool contains few duplicates, the deduplication hypothesis
may be weak; decide after inspecting the report, before GPU training.

## Colab

Copy the updated project files to the existing Drive project directory,
without replacing the separate runs directory. With the existing
notebook select CPU and set:

```python
ACTION = "audit_full"
PROFILE = "improve_05"
MODE = "new"
FORMAT_SOURCE = False
CONFIRM_DRIVE_HAS_2GB_FREE = False
```

The profile is only required by the launcher: no IMPROVE-05 training
occurs. Run sections 1–4 as usual. The launcher uses its existing
isolated environment and preserves the host torch build. It calls
`scripts/audit_full_pool.py`, not the qualified training package CLI.
The script verifies the exact package source and data dependencies.
Reports are stored under `simple_ner_runs/_data_audit_full/reports/`
in a unique timestamped directory. The downloadable ZIP contains
`full_pool_audit.json`. It does not save checkpoints or model weights.
Runtime depends on dataset cache, download, CPU and memory; the
script emits progress during scans and policy previews.

## Local verification and limits

Seven new offline synthetic tests passed on Python 3.12, covering
counts, identity parity with the qualified digest implementation,
overlap semantics, invalid data and reference rejection, registered
policy previews, report packaging and launcher dispatch. Twenty-one existing core tests and eight
existing non-tensor experiment tests also passed; three existing
tensor tests could not run because PyTorch was not installed in the
local verification environment. Python compilation and CLI help
checks passed. Ruff was unavailable locally (including the offline
package cache); no new lint pass is claimed. The full WikiNEuRal audit subsequently completed in Colab. See
[measured audit results](FULL_POOL_AUDIT_RESULTS.md) and the
archived raw report for the IMPROVE-06 decision.
