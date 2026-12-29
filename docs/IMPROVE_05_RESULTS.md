# IMPROVE-05 — focal loss (2026-12-25)

## Decision

**Completed; not accepted (1/2 criteria).** Focal gamma=2 decreased
independent FP32 micro F1 by 0.346 pp and all four entity-type F1 scores.
The MISC and ORG F1 declines are the largest. The hypothesis was not
supported by this run. IMPROVE-01 remains the accepted reference.

## Run identity

XLM-RoBERTa base, English WikiNEuRal, 10,000 ordered training and 11,590
validation sentences, seed 42, FP16 training on Tesla T4, batch sizes 8/16,
max length 256, three epochs, LR 2e-5, linear scheduler, no warmup,
MISC weight 1.0. The only intended change is focal_gamma=2.0.
Preflight passed; 3,753/3,753 optimizer steps from step zero, best
checkpoint epoch 3, step 3,753. Source and ordered data fingerprints
match the qualified reference.

Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`. Export manifest reports
1,109,863,956 bytes and SHA-256
`bb48166931e4478646ac9402cc5314577bab04a8de32608dfc2ab052ea6916ba`. Model weights were not supplied
and could not be independently rehashed.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision focal | Recall ref. | Recall focal | F1 ref. | F1 focal | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.944624 | 0.937790 | 0.939221 | 0.942677 | 0.941915 | -0.076 |
| LOC | 0.908443 | 0.899525 | 0.927676 | 0.931064 | 0.917959 | 0.915023 | -0.294 |
| ORG | 0.866370 | 0.862050 | 0.886105 | 0.878986 | 0.876126 | 0.870436 | -0.569 |
| MISC | 0.824394 | 0.821273 | 0.826719 | 0.817176 | 0.825555 | 0.819219 | -0.634 |
| ALL | 0.892119 | 0.887310 | 0.899394 | 0.897304 | 0.895741 | 0.892279 | -0.346 |


| Registered criterion | Actual | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | -0.346 pp | FAIL |
| Each entity-type F1 drop <= 1 pp | Maximum drop 0.634 pp (MISC) | PASS |

## Learning dynamics

| Epoch | Reference Trainer F1 | Focal Trainer F1 | Focal validation loss |
|---|---:|---:|---:|
| 1 | 0.877113 | 0.875186 | 0.079085 |
| 2 | 0.888564 | 0.882614 | 0.060190 |
| 3 | 0.895713 | 0.892059 | 0.052429 |


Focal F1 increased each epoch but was below the reference at every epoch.
Validation loss decreased. Training loss values across different
objectives should not be compared directly. The Trainer final F1
(0.892059) differs slightly from independent FP32 F1
(0.892279); the latter governs model selection.
Trainer-reported training duration 824.2937 s
(36.398 samples/s); final evaluation
16.0294 s
(723.046 samples/s).
These session measurements are not controlled independent inference benchmarks.

## Error analysis

| Category | Reference | Focal |
|---|---:|---:|
| exact | 17647 | 17606 |
| wrong_type | 1242 | 1229 |
| wrong_boundary | 294 | 334 |
| wrong_boundary_and_type | 65 | 85 |
| missed | 373 | 367 |
| spurious | 533 | 588 |


Exact true positives decreased by 41 (17,647 to 17,606); false positives
increased by 102 (2,134 to 2,236). MISC true positives fell from
3,812 to 3,768 and false positives increased from 812 to 820.
MISC-to-LOC alignments rose from 207 to 218. Wrong-type events fell
slightly, but boundary, combined, and spurious errors increased.
This single-seed evidence does not establish that focal loss at
other gamma values or schedules is universally ineffective.

## Data-centric experiments next

The prior CPU audit found no exact duplicate rows, conflicting annotation
groups, or exact token overlap in the selected 10,000 train and 11,590
validation sentences. It reported 405 invalid BIO transitions in train
and 439 in validation. Those observations do not warrant automatic
relabeling and do not establish absence of duplicates in the full pool.
Keep the held-out test reserved and do not modify gold labels.

Run `improve_06_scale` independently: 20,000 train rows, 3 epochs, LR 2e-5,
unweighted cross-entropy, focal_gamma=0, linear scheduler, no warmup.
Then evaluate the registered MISC-aware sampling profile at 10,000
rows. Review full training-pool duplication before running the
deduplicated profile. Preserve the control and all candidate artifacts.
No thresholds or registered settings have been changed.

Raw evidence: [comparison](../results/improve_05/comparison.json),
[experiment](../results/improve_05/experiment.json),
[error analysis](../results/improve_05/error_analysis.json),
[trainer state](../results/improve_05/trainer_state.json),
[export manifest](../results/improve_05/export_manifest.json).
