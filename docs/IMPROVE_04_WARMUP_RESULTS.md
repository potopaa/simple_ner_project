# IMPROVE-04 — linear warmup (2026-12-25)

## Decision

**Completed; not accepted.** One of two registered criteria passed.
A 10% linear warmup at reference LR 2e-5 decreased independent FP32
micro F1 by 0.261 pp. IMPROVE-01 remains the accepted leading model;
the high-LR profile still holds the highest measured validation micro F1.

## Run identity

XLM-RoBERTa base, English WikiNEuRal, 10,000 ordered training and 11,590
validation sentences, seed 42, FP16 training on Tesla T4, batch sizes 8/16,
max length 256, three epochs, unweighted cross-entropy, linear scheduler,
LR 2e-5. The only intended change from the registered reference is
warmup_ratio=0.1. Preflight passed; 3,753/3,753 optimizer steps from
step zero; best checkpoint epoch 3, step 3,753. The source and ordered
data fingerprints match the qualified reference.

Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`. Export manifest reports
1,109,863,956 bytes, SHA-256
`a74e9483587016d4e525066de6fa6e03c7810b753be5dda4ee11120a28c8217a`. Model weights were not included in
the reports and could not be independently rehashed.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision warmup | Recall ref. | Recall warmup | F1 ref. | F1 warmup | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.946940 | 0.937790 | 0.934752 | 0.942677 | 0.940806 | -0.187 |
| LOC | 0.908443 | 0.895586 | 0.927676 | 0.931233 | 0.917959 | 0.913062 | -0.490 |
| ORG | 0.866370 | 0.865137 | 0.886105 | 0.880410 | 0.876126 | 0.872707 | -0.342 |
| MISC | 0.824394 | 0.828234 | 0.826719 | 0.821948 | 0.825555 | 0.825079 | -0.048 |
| ALL | 0.892119 | 0.888850 | 0.899394 | 0.897457 | 0.895741 | 0.893132 | -0.261 |


| Registered criterion | Actual | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | -0.261 pp | FAIL |
| Each entity-type F1 drop <= 1 pp | Maximum drop 0.490 pp (LOC) | PASS |

## Learning dynamics

| Epoch | Reference Trainer F1 | Warmup Trainer F1 | Warmup validation loss |
|---|---:|---:|---:|
| 1 | 0.877113 | 0.863176 | 0.056981 |
| 2 | 0.888564 | 0.885045 | 0.050907 |
| 3 | 0.895713 | 0.893132 | 0.049732 |


Warmup F1 improved every epoch, but stayed below the matched reference
at every epoch. Validation loss decreased throughout. Final Trainer F1
agrees with independent FP32 F1 in the supplied report. The results do
not demonstrate a benefit for this particular warmup ratio, learning rate
and schedule; they do not establish that warmup is always ineffective.
Trainer-reported training duration 762.1981 s
(39.364 samples/s); final evaluation
17.1746 s
(674.835 samples/s).
These session times are not controlled standalone inference benchmarks.

## Error analysis

| Category | Reference | Warmup |
|---|---:|---:|
| exact | 17647 | 17609 |
| wrong_type | 1242 | 1300 |
| wrong_boundary | 294 | 292 |
| wrong_boundary_and_type | 65 | 69 |
| missed | 373 | 351 |
| spurious | 533 | 541 |


Overall true positives fell by 38 (17,647 to 17,609), false positives
rose by 68 (2,134 to 2,202), and false negatives increased by 38.
MISC false positives fell from 812 to 786, but its true positives
fell from 3,812 to 3,790. MISC-to-LOC alignments rose from 207 to 227.
LOC F1 had the largest regression (-0.490 pp).

## Next experiment

Run the independent cosine scheduler profile with LR 2e-5, no warmup,
three epochs and the same reference configuration otherwise.
Do not combine earlier experimental changes. All results remain single-seed
validation evidence; no held-out test or independent inference benchmark
has been performed.

Raw evidence: [comparison](../results/improve_04_warmup/comparison.json),
[experiment](../results/improve_04_warmup/experiment.json),
[error analysis](../results/improve_04_warmup/error_analysis.json),
[trainer state](../results/improve_04_warmup/trainer_state.json),
[export manifest](../results/improve_04_warmup/export_manifest.json).
