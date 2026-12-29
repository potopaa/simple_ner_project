# IMPROVE-07 — constrained BIO decoding (2026-12-26)

## Decision

**Completed; not accepted under the registered quality gate (1/2).**
Micro F1 increased 0.313 pp to 0.898873 without retraining,
below the +0.5 pp criterion. All type F1 decreases stayed within
1 pp. Keep the implementation as an engineering alternative,
without claiming a production-quality or latency improvement.
IMPROVE-06 Scale remains leading at 0.903919; IMPROVE-01 remains
the fixed reference.

## Scope and identity

FP32 inference on Tesla T4 using the same IMPROVE-01 encoder
and complete 11,590-row English validation split. The only
intended intervention is legal BIO Viterbi decoding with
fixed transition constraints instead of independent argmax.
No encoder or CRF training was performed, no new model weights
were exported and no held-out test was evaluated. The resolved
training configuration retains the historical defaults, including
FP16 training; actual analysis precision is FP32.

Preflight passed. Both ZIP CRCs passed, all duplicated JSON
bytes match, source/data/reference-weight identities match the
registry and archived control. Reported reference weights:
1,109,863,956 bytes, SHA-256 `68ed1f82d2aac53c816fdd427d232e1bb85567248c5d43706d20f08f9611cdff`.
Model weights were not attached for independent rehashing.
Source: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
Validation: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
No controlled latency or throughput benchmark was reported.
Predicted illegal-transition counts were not reported; the
implemented decoder constrains legal sequences rather than
rewriting gold BIO annotations.

## Full validation exact-span results

| Class | Precision argmax | Precision BIO | Recall argmax | Recall BIO | F1 argmax | F1 BIO | Delta F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.947758 | 0.937790 | 0.937254 | 0.942677 | 0.942477 | -0.020 |
| LOC | 0.908443 | 0.910963 | 0.927676 | 0.928862 | 0.917959 | 0.919826 | +0.187 |
| ORG | 0.866370 | 0.877809 | 0.886105 | 0.889806 | 0.876126 | 0.883767 | +0.764 |
| MISC | 0.824394 | 0.833843 | 0.826719 | 0.827152 | 0.825555 | 0.830484 | +0.493 |
| ALL | 0.892119 | 0.897389 | 0.899394 | 0.900362 | 0.895741 | 0.898873 | +0.313 |

| Registered criterion | Observed | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | +0.313 pp | FAIL |
| All types F1 decline <= 1 pp | Max drop 0.020 pp (PER) | PASS |

## Error analysis

| Alignment event | Argmax | BIO | Delta |
|---|---:|---:|---:|
| exact | 17,647 | 17,666 | +19 |
| wrong_type | 1,242 | 1,248 | +6 |
| wrong_boundary | 294 | 259 | -35 |
| wrong_boundary_and_type | 65 | 63 | -2 |
| missed | 373 | 385 | +12 |
| spurious | 533 | 450 | -83 |

Exact TPs increase by 19 (17,647 to 17,666); false positives
drop 114 (2,134 to 2,020); false negatives drop 19 (1,974 to
1,955). Affected sentences decrease 1,952 to 1,920. MISC false
positives drop from 812 to 760, and F1 increases by 0.493 pp.
Wrong type and missed events increase slightly even as
boundary and spurious events decrease. This result is useful
for understanding structural sequence constraints, not proof
that BIO annotation errors cause all MISC failures.

## Next

Run registered IMPROVE-08: learn a small CRF transition model
for three epochs on frozen IMPROVE-01 training-set emissions,
batch size 32 and learning rate 0.05. Use the same fixed
validation set and reference. This is not joint encoder-CRF
fine-tuning. Later evaluate a separately planned Scale/decoder
combination only if justified; do not add gains from independent
experiments or silently change the reference.

Raw evidence: [comparison](../results/improve_07/comparison.json),
[experiment](../results/improve_07/experiment.json),
[data inspection](../results/improve_07/data_inspection.json),
[error analysis](../results/improve_07/error_analysis.json).
