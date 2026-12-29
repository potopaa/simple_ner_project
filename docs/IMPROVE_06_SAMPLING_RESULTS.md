# IMPROVE-06 Sampling — MISC-aware training selection (2026-12-26)

## Decision

**Completed; rejected (1/2 criteria).** MISC-aware sampling at fixed
10k rows improved MISC recall by 3.622 pp, but MISC precision
declined by 3.491 pp. Independent FP32 micro F1 declined 0.132 pp
to 0.894417. This supports the recall hypothesis but fails the
registered overall F1 acceptance criterion. IMPROVE-06 Scale
(0.903919) remains the leading eligible candidate; IMPROVE-01
remains the fixed control for registered quality ablations.

## Run identity

XLM-RoBERTa base, English WikiNEuRal, 10,000 ordered train and
11,590 validation rows, seed 42, three epochs, Tesla T4, FP16,
batch sizes 8/16, max length 256, LR 2e-5, linear decay, ordinary
cross-entropy. Registered changes: sampling=entity,
sampling_entity=MISC, sampling_boost=2.0. The existing weighted
selection chooses without replacement. The exact selected training
identity matches the CPU audit preview (6,252 MISC spans, +48.19%
vs reference), with fewer LOC, ORG and PER spans.

Preflight passed; 3,753/3,753 steps from zero, best checkpoint
epoch 3, step 3,753. Source, validation and selected training
identities match the archived registry/audit. Both ZIP CRCs passed
and overlapping JSON bytes agree. Reported weights:
1,109,863,956 bytes, SHA-256 `49318bfcda2501a52e03f743385627699f925978c70fc79163ee82bc2e6c0e32`.
Attached JSON metadata hashes match the export manifest; model
weights were not attached for independent rehashing.
Training identity SHA-256: `befd63b0428054bfcaeb0e06d2d31d36c4bcb8772546d3d57411e616a09f6d91`.
Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision sampling | Recall ref. | Recall sampling | F1 ref. | F1 sampling | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.950236 | 0.937790 | 0.935288 | 0.942677 | 0.942703 | +0.003 |
| LOC | 0.908443 | 0.924815 | 0.927676 | 0.908367 | 0.917959 | 0.916517 | -0.144 |
| ORG | 0.866370 | 0.877493 | 0.886105 | 0.876993 | 0.876126 | 0.877243 | +0.112 |
| MISC | 0.824394 | 0.789484 | 0.826719 | 0.862936 | 0.825555 | 0.824578 | -0.098 |
| ALL | 0.892119 | 0.889146 | 0.899394 | 0.899750 | 0.895741 | 0.894417 | -0.132 |

| Registered criterion | Observed | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | -0.132 pp | FAIL |
| All types F1 decline <= 1 pp | Max decline 0.144 pp (LOC) | PASS |

MISC recall increases from 0.826719 to 0.862936 but precision
declines from 0.824394 to 0.789484. MISC F1 declines slightly.
This is a precision/recall trade-off, not an accepted overall gain.

## Error analysis

| Alignment event | Reference | Sampling | Delta |
|---|---:|---:|---:|
| exact | 17,647 | 17,654 | +7 |
| wrong_type | 1,242 | 1,267 | +25 |
| wrong_boundary | 294 | 284 | -10 |
| wrong_boundary_and_type | 65 | 78 | +13 |
| missed | 373 | 338 | -35 |
| spurious | 533 | 572 | +39 |

Exact true positives increase by 7 (17,647 to 17,654); false
positives increase by 67 (2,134 to 2,201); false negatives
decrease by 7 (1,974 to 1,967). Affected validation sentences
increase from 1,952 to 1,994. MISC true positives increase 3,812
to 3,979 (+167), false positives increase 812 to 1,061 (+249),
and false negatives fall 799 to 632 (-167). MISC-to-LOC span
alignments decrease 207 to 122, but other gold types predicted
as MISC and spurious MISC increase. This shows the intended
sampling shifts model behavior; it does not establish that
all MISC-aware sampling methods fail.

## Training dynamics

| Epoch | Reference Trainer F1 | Sampling Trainer F1 | Sampling validation loss |
|---|---:|---:|---:|
| 1 | 0.877113 | 0.870390 | 0.056876 |
| 2 | 0.888564 | 0.889967 | 0.049364 |
| 3 | 0.895713 | 0.894468 | 0.050971 |

Trainer final micro F1 0.894468 differs slightly from independent
FP32 F1 0.894417. Trainer wall time 767.3795 s
(12.8 min), session-dependent, not a controlled inference benchmark.
The 10k selection and step count are fixed but wall time varies
across sessions and sentence lengths. Single seed; no held-out
test or statistical robustness conclusions.

## IMPROVE-06 family conclusion

| Profile | Full validation F1 | Decision |
|---|---:|---|
| Reference IMPROVE-01 | 0.895741 | Fixed control |
| Scale | 0.903919 | 2/2 pass; leading eligible candidate |
| Sampling | 0.894417 | 1/2 pass; rejected |
| Dedup | Not trained | Skipped: identical ordered training data to reference |

Next run `improve_07` (constrained BIO decoding). It uses the
saved IMPROVE-01 encoder with the registered decoder; no training
or new weight export. Keep Scale weights for final selection.
A later decoder combination with Scale would be a separate
explicitly documented check, not a silent change to the control.

Raw evidence: [comparison](../results/improve_06_sampling/comparison.json),
[experiment](../results/improve_06_sampling/experiment.json),
[data inspection](../results/improve_06_sampling/data_inspection.json),
[error analysis](../results/improve_06_sampling/error_analysis.json),
[trainer state](../results/improve_06_sampling/trainer_state.json),
[export manifest](../results/improve_06_sampling/export_manifest.json).
