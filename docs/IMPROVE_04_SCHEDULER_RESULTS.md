# IMPROVE-04 — cosine scheduler (2026-12-25)

## Decision

**Completed; not accepted (1/2 criteria).** Replacing linear decay with
cosine decay at LR 2e-5 and no warmup decreased independent FP32 micro F1
by 0.081 pp. The per-type guard passed. IMPROVE-01 remains the accepted
reference; high LR remains the highest observed F1.

## Run identity

XLM-RoBERTa base, English WikiNEuRal, 10,000 ordered training and 11,590
validation sentences, seed 42, FP16 training on Tesla T4, batch sizes 8/16,
max length 256, three epochs, unweighted cross-entropy, LR 2e-5.
The only intended change is scheduler=cosine. Preflight passed;
3,753/3,753 optimizer steps from step zero, best checkpoint epoch 3,
step 3,753. The source and ordered data fingerprints match the qualified
reference.

Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`. Export manifest reports
1,109,863,956 bytes and SHA-256
`d2a58531f31db1f73c91e1e65a69319f03e44c251b44e1b3685af5f7ba3d56f4`. Model weights were not supplied
and could not be independently rehashed.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision cosine | Recall ref. | Recall cosine | F1 ref. | F1 cosine | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.947207 | 0.937790 | 0.939757 | 0.942677 | 0.943467 | +0.079 |
| LOC | 0.908443 | 0.903589 | 0.927676 | 0.925474 | 0.917959 | 0.914400 | -0.356 |
| ORG | 0.866370 | 0.861773 | 0.886105 | 0.885820 | 0.876126 | 0.873631 | -0.250 |
| MISC | 0.824394 | 0.826661 | 0.826719 | 0.828454 | 0.825555 | 0.827556 | +0.200 |
| ALL | 0.892119 | 0.890256 | 0.899394 | 0.899648 | 0.895741 | 0.894928 | -0.081 |


| Registered criterion | Actual | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | -0.081 pp | FAIL |
| Each entity-type F1 drop <= 1 pp | Maximum drop 0.356 pp (LOC) | PASS |

## Learning dynamics

| Epoch | Reference Trainer F1 | Cosine Trainer F1 | Cosine validation loss |
|---|---:|---:|---:|
| 1 | 0.877113 | 0.875766 | 0.050983 |
| 2 | 0.888564 | 0.888962 | 0.048969 |
| 3 | 0.895713 | 0.894905 | 0.049371 |


Cosine F1 increased each epoch, briefly exceeded the linear reference
at epoch 2, then finished slightly lower. Validation loss was lowest
at epoch 2; this alone is not conclusive evidence of overfitting.
The Trainer final F1 (0.894905)
differs slightly from independent FP32 F1 (0.894928);
the latter governs model selection.
Trainer-reported training duration 1646.7836 s
(18.219 samples/s); final evaluation
16.7545 s
(691.756 samples/s).
The session was slower than some earlier runs, but elapsed time across
Colab sessions is not controlled evidence of scheduler overhead.

## Error analysis

| Category | Reference | Cosine |
|---|---:|---:|
| exact | 17647 | 17652 |
| wrong_type | 1242 | 1276 |
| wrong_boundary | 294 | 276 |
| wrong_boundary_and_type | 65 | 70 |
| missed | 373 | 347 |
| spurious | 533 | 554 |


Exact true positives increased by five (17,647 to 17,652); false
positives increased by 42 (2,134 to 2,176). MISC true positives
increased from 3,812 to 3,820 and false positives fell from 812 to
801. MISC-to-LOC alignments increased from 207 to 211.
PER and MISC F1 improved, while LOC and ORG F1 regressed.

## Complete IMPROVE-04 comparison

| Metric | Reference | Low LR | High LR | Warmup | Cosine |
|---|---:|---:|---:|---:|---:|
| Micro precision | 0.892119 | 0.883515 | 0.892724 | 0.888850 | 0.890256 |
| Micro recall | 0.899394 | 0.893736 | 0.900413 | 0.897457 | 0.899648 |
| Micro F1 | 0.895741 | 0.888596 | 0.896552 | 0.893132 | 0.894928 |
| PER F1 | 0.942677 | 0.940273 | 0.941281 | 0.940806 | 0.943467 |
| LOC F1 | 0.917959 | 0.914993 | 0.916576 | 0.913062 | 0.914400 |
| ORG F1 | 0.876126 | 0.859605 | 0.875529 | 0.872707 | 0.873631 |
| MISC F1 | 0.825555 | 0.813989 | 0.831822 | 0.825079 | 0.827556 |

None of the four independent alternatives met the registered overall
acceptance criterion. High LR 3e-5 has the highest observed micro F1
(0.896552, +0.081 pp), still below the +0.5 pp target. No thresholds
were changed. Preserve all reports and candidate model identities.
The experiments use one seed and validation only. Do not infer
statistical significance or use the held-out test split for tuning.
Any combined hyperparameter profile would be a distinct future
experiment rather than a result of this one-factor comparison.

## Next experiment

Run `improve_05` independently: focal_gamma=2.0, reference LR 2e-5,
linear decay, no warmup, three epochs, misc_loss_weight=1.0.
The hypothesis is that reducing the contribution of easy examples
may improve learning on difficult words.

Raw evidence: [comparison](../results/improve_04_scheduler/comparison.json),
[experiment](../results/improve_04_scheduler/experiment.json),
[error analysis](../results/improve_04_scheduler/error_analysis.json),
[trainer state](../results/improve_04_scheduler/trainer_state.json),
[export manifest](../results/improve_04_scheduler/export_manifest.json).
