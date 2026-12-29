# IMPROVE-03 — extended schedule and early stopping (2026-12-25)

## Decision

**Completed; not accepted for model selection.** One of the two registered
quality criteria passed. Keep IMPROVE-01 as the leading validation candidate.
The longer schedule produced slightly higher MISC and ORG F1 but did not
improve overall micro F1. The difference is small and is not a statistical
significance result.

## Run identity and integrity

- XLM-RoBERTa base, English WikiNEuRal, 10,000 training sentences, 11,590
  full validation sentences, seed 42, FP16 training on Tesla T4.
- Same ordered train and validation fingerprints, qualified source, and
  reference metrics as the earlier control. No continuation from IMPROVE-02.
- Unweighted cross-entropy, learning rate 2e-5, linear scheduler, max length
  256, batch sizes 8/16, five maximum epochs, early stopping patience two.
  The scheduler horizon also changes when the number of epochs increases.
- Preflight passed; 6,255/6,255 optimizer steps completed from step zero.
  Best checkpoint: epoch 5, step 6,255. Early stopping did not trigger.
- Package source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Reported exported weights: 1,109,863,956 bytes,
  SHA-256 `79ff0da26fb5231005a344f0e6402290603ba0f97bc0fa6567fee3cf6eab0f86`.
  The archive contains report/manifest metadata, not the model binary;
  the local review cannot independently rehash those weights.

## Full validation (independent FP32 argmax, exact spans)

| Class | Precision, reference | Precision, candidate | Recall, reference | Recall, candidate | F1, reference | F1, candidate | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.943733 | 0.937790 | 0.935467 | 0.942677 | 0.939582 | -0.310 |
| LOC | 0.908443 | 0.903906 | 0.927676 | 0.928862 | 0.917959 | 0.916214 | -0.174 |
| ORG | 0.866370 | 0.875706 | 0.886105 | 0.882688 | 0.876126 | 0.879183 | +0.306 |
| MISC | 0.824394 | 0.822108 | 0.826719 | 0.833876 | 0.825555 | 0.827950 | +0.240 |
| ALL | 0.892119 | 0.890716 | 0.899394 | 0.900158 | 0.895741 | 0.895412 | -0.033 |


| Registered criterion | Observed | Status |
|---|---:|---|
| Micro F1 gain >= 0.5 pp | -0.033 pp | FAIL |
| F1 drop <= 1 pp per entity type | Maximum drop 0.310 pp (PER) | PASS |

The candidate fell short of the absolute micro F1 target 0.9007413329.
No change was made to the acceptance rule.

## Training dynamics

| Epoch | Trainer validation micro F1 | Validation loss |
|---|---:|---:|
| 1 | 0.871772 | 0.053906 |
| 2 | 0.873621 | 0.057700 |
| 3 | 0.889962 | 0.051128 |
| 4 | 0.891383 | 0.056167 |
| 5 | 0.895435 | 0.056639 |


Trainer validation F1 increased at each epoch, so the patience-two
early-stopping rule did not shorten the run. Validation loss bottomed
at epoch 3, then increased; this may reflect confidence/calibration changes
and is not conclusive evidence of overfitting. Final Trainer F1
(0.895435) differs slightly from the independent
FP32 evaluation (0.895412); the latter is the model-selection value.

The Trainer-reported duration was 1379.5127 s
(36.248 samples/s), versus
1219.3596 s for IMPROVE-01.
Optimizer steps increased by 66.7%; elapsed times vary by Colab session
and are not an isolated controlled hardware benchmark. Final Trainer
evaluation took 17.0654 s
(679.152 samples/s).
No independent inference benchmark was run.

## Error analysis

| Diagnostic category | IMPROVE-01 | IMPROVE-03 |
|---|---:|---:|
| exact | 17647 | 17662 |
| wrong_type | 1242 | 1269 |
| wrong_boundary | 294 | 270 |
| wrong_boundary_and_type | 65 | 76 |
| missed | 373 | 344 |
| spurious | 533 | 552 |


Exact true positives increased by 15 overall (17,647 to 17,662),
but false positives increased by 33 (2,134 to 2,167).
MISC exact true positives increased from 3,812 to 3,845; false positives
increased from 812 to 832, while false negatives fell from 799 to 766.
MISC-to-LOC alignments fell from 207 to 197. These improvements do not
offset the micro F1 trade-off under the registered rule.

## Next step

Execute IMPROVE-04 learning-rate candidates independently against the
same IMPROVE-01 reference: 1e-5, then 3e-5 (reference 2e-5). Each keeps
three epochs, unweighted cross-entropy, and the baseline linear scheduler
without warmup. Warmup and cosine alternatives are separate registered
experiments, not cumulative changes. Keep all completed reports.

The results are single-seed validation evidence, not a generalization
claim. Held-out test remains reserved for the frozen final comparison.

Raw evidence: [comparison](../results/improve_03/comparison.json),
[experiment](../results/improve_03/experiment.json),
[error analysis](../results/improve_03/error_analysis.json),
[trainer state](../results/improve_03/trainer_state.json),
[export manifest](../results/improve_03/export_manifest.json).
