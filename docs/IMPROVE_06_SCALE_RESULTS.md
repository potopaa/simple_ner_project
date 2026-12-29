# IMPROVE-06 Scale — data scaling (2026-12-26)

## Decision

**Completed; both preregistered criteria passed (2/2).**
Independent FP32 validation micro F1 improved from 0.895741 to
0.903919 (+0.818 pp), and all four entity-type F1 values increased.
The runner returned eligible_for_review. This is the strongest
measured and eligible candidate to date, not yet a frozen final model.
Keep IMPROVE-01 as the immutable reference for all registered
quality ablations. One training seed was measured; no statistical
significance claim is made.

## Run identity and verification

XLM-RoBERTa base, English WikiNEuRal, 20,000 ordered training rows
and 11,590 validation rows, seed 42, Tesla T4, FP16 training, batch
sizes 8/16, max length 256, three epochs, LR 2e-5, linear decay,
no warmup, ordinary cross-entropy. Only the registered train_limit
changes from 10k to 20k relative to the reference settings.
The selected dataset is identical to the full-pool audit preview.

Preflight passed. 7,503/7,503 steps from zero; best checkpoint
epoch 3, step 7,503. Source and validation identities match qualified
control. The nested and outer JSON reports match and pass CRC checks.
Exported metadata hashes match the manifest. The reported model
weights are 1,109,863,956 bytes with SHA-256
`5bab3ca100a579384c2286df05c938124b3ce0946dad94204549d4548e4270b3`.
The model weights themselves were not attached and could not be
independently rehashed. Preserve the exported model on Drive.

Training sample SHA-256: `078e2c3ddfe10c89aa5cfa4570b1a05d7e68e443a00fc39810618ca9e1fcbf62`.
Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
Package source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
No held-out test evaluation occurred.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision scale | Recall ref. | Recall scale | F1 ref. | F1 scale | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.950713 | 0.937790 | 0.941366 | 0.942677 | 0.946016 | +0.334 |
| LOC | 0.908443 | 0.917464 | 0.927676 | 0.926321 | 0.917959 | 0.921871 | +0.391 |
| ORG | 0.866370 | 0.881597 | 0.886105 | 0.898918 | 0.876126 | 0.890173 | +1.405 |
| MISC | 0.824394 | 0.829680 | 0.826719 | 0.853611 | 0.825555 | 0.841475 | +1.592 |
| ALL | 0.892119 | 0.899269 | 0.899394 | 0.908618 | 0.895741 | 0.903919 | +0.818 |

| Registered criterion | Observed | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | +0.818 pp | PASS |
| All types F1 decline <= 1 pp | All improved | PASS |

MISC recall improves +2.689 pp. LOC recall drops 0.136 pp despite
higher precision and F1. The result supports the larger-data
hypothesis under the registered schedule, which also increases
optimizer steps and compute; it is not a fixed-compute experiment.

## Error analysis

| Alignment event | Reference | Scale | Delta |
|---|---:|---:|---:|
| exact | 17,647 | 17,828 | +181 |
| wrong_type | 1,242 | 1,159 | -83 |
| wrong_boundary | 294 | 259 | -35 |
| wrong_boundary_and_type | 65 | 67 | +2 |
| missed | 373 | 308 | -65 |
| spurious | 533 | 512 | -21 |

Exact true positives increased by 181 (17,647 to 17,828).
False positives decreased by 137 (2,134 to 1,997), false negatives
by 181 (1,974 to 1,793); affected sentences fell from 1,952 to 1,784.
MISC true positives rose from 3,812 to 3,936, false negatives fell
from 799 to 675, and MISC-to-LOC alignments declined from 207 to 165.
Combined boundary/type errors increased slightly (65 to 67), despite
the overall gain. These counts do not demonstrate a causal mechanism
for errors due to BIO annotation.

## Training dynamics and cost

| Epoch | Reference Trainer F1 | Scale Trainer F1 | Scale validation loss |
|---|---:|---:|---:|
| 1 | 0.877113 | 0.888889 | 0.044943 |
| 2 | 0.888564 | 0.902559 | 0.042585 |
| 3 | 0.895713 | 0.903767 | 0.044435 |

Trainer final F1 0.903767 differs slightly from the independent FP32
F1 0.903919, which is used for model selection. Trainer-reported
training wall time was 2303.8026 s (38.4 min),
vs 1219.3596 s (20.3 min)
for IMPROVE-01, approximately 1.89x.
These are session timings rather than controlled inference benchmarks.
The third-epoch validation loss rose slightly while F1 improved.

## Next

Preserve the scale candidate weights and original IMPROVE-01 model;
keep the recovered baseline for final testing. Run
`improve_06_sampling` independently with fixed 10k rows, MISC
sampling boost 2.0 and reference schedule; do not use the scaled model
as its initialization. Skip deduplication (full-pool audit proves
the selection is identical to reference). Do not change thresholds,
test policy or the registered control. Review sampling before
continuing the remaining sequence. Reproducibility across seeds
and final test quality remain pending.

Raw evidence: [comparison](../results/improve_06_scale/comparison.json),
[experiment](../results/improve_06_scale/experiment.json),
[data inspection](../results/improve_06_scale/data_inspection.json),
[error analysis](../results/improve_06_scale/error_analysis.json),
[trainer state](../results/improve_06_scale/trainer_state.json),
[export manifest](../results/improve_06_scale/export_manifest.json).
