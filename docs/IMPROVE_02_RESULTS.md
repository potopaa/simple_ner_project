# IMPROVE-02 — weighted cross-entropy (2026-12-25)

## Decision

**Completed; rejected for model selection.** Two of six prespecified criteria
passed. IMPROVE-01 remains the leading validation candidate. The hypothesis
was partially supported (MISC recall increased and MISC-to-LOC confusions
decreased), but the improvement did not meet the recall target and came with
an unacceptable precision loss. This is a measured negative result, not
a failed execution.

## Reproducibility and run integrity

The registered v1.4.0 profile uses XLM-RoBERTa base, 10,000 ordered English
WikiNEuRal training sentences, 11,590 validation sentences, seed 42, batch
sizes 8/16, maximum sequence length 256, learning rate 2e-5, FP16, Tesla
T4, and three epochs. Relative to IMPROVE-01, the only intended training
change is the class weight of 1.5 for B-MISC and I-MISC (all other weights 1).
Validation uses the standard objective and exact-span scoring. The independent
error analysis uses FP32 argmax and identical full validation rows.

- Preflight passed; completed 3,753/3,753 steps from step zero.
- Best checkpoint: epoch 3, step 3,753.
- Trainer-reported training time: 839.5574 seconds (35.737 samples/s).
- Final Trainer validation: 16.0777 seconds (720.875 samples/s).
  This is evaluation throughput, not an isolated inference benchmark.
- Training and validation row fingerprints match the reference.
- Python package SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Reported exported weights: 1,109,863,956 bytes, SHA-256
  `90b961a9730544f6fe90e1d53dc045770d9e5544f2bcb6986b73dcb29ccfe378`.
  The model binary was not supplied in the report ZIP; its existence/hash
  were reported by Colab and cannot be independently verified here.
- The original v1.3.0 preregistration is preserved unchanged; the v1.4.0
  control qualification provides the updated source identity.

## Full validation metrics (FP32, exact spans)

| Class | Precision, reference | Precision, weighted | Recall, reference | Recall, weighted | F1, reference | F1, weighted | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.945168 | 0.937790 | 0.933679 | 0.942677 | 0.939388 | -0.329 |
| LOC | 0.908443 | 0.907703 | 0.927676 | 0.926152 | 0.917959 | 0.916834 | -0.112 |
| ORG | 0.866370 | 0.865449 | 0.886105 | 0.877278 | 0.876126 | 0.871324 | -0.480 |
| MISC | 0.824394 | 0.809724 | 0.826719 | 0.834309 | 0.825555 | 0.821833 | -0.372 |
| ALL | 0.892119 | 0.887115 | 0.899394 | 0.897966 | 0.895741 | 0.892508 | -0.323 |


| Prespecified criterion | Actual | Status |
|---|---:|---|
| Micro F1 gain >= 0.5 pp | -0.323 pp | FAIL |
| Other class F1 drop <= 1 pp each | Maximum drop 0.480 pp (ORG) | PASS |
| MISC recall gain >= 1 pp | +0.759 pp | FAIL |
| MISC precision drop <= 1 pp | -1.467 pp | FAIL |
| MISC F1 not lower | -0.372 pp | FAIL |
| MISC-to-LOC alignments < 207 | 185 | PASS |

## Error analysis

| Diagnostic category | IMPROVE-01 | IMPROVE-02 |
|---|---:|---:|
| exact | 17647 | 17619 |
| wrong_type | 1242 | 1289 |
| wrong_boundary | 294 | 300 |
| wrong_boundary_and_type | 65 | 73 |
| missed | 373 | 340 |
| spurious | 533 | 580 |


MISC exact true positives increased from 3,812 to 3,847 (+35), while false
positives increased from 812 to 904 (+92) and false negatives decreased
from 799 to 764 (-35). Across all types, exact true positives decreased
by 28 and false positives increased by 108. MISC-to-LOC alignments decreased
by 22 (10.6%). These diagnostic categories are one-to-one span alignments,
not additive counts of all false positives/negatives.

## Learning curves

| Epoch | IMPROVE-02 validation micro F1 |
|---|---:|
| 1 | 0.872657 |
| 2 | 0.884038 |
| 3 | 0.892508 |


## Scope and next step

This single-seed experiment does not establish that all loss weighting is
ineffective. The weight 1.5 failed the predeclared acceptance rule; no
threshold was altered. The held-out test split has not been evaluated for
this candidate. No standalone inference benchmark was performed.

Proceed to the registered independent IMPROVE-03 profile: maximum five
epochs, early-stopping patience two, unweighted cross-entropy and the same
IMPROVE-01 reference settings otherwise. Extending the schedule also
changes the linear scheduler horizon; do not attribute a difference to
epoch count alone. Do not resume IMPROVE-02 or initialize from its weights.

Raw reports: [comparison](../results/improve_02/comparison.json),
[experiment](../results/improve_02/experiment.json),
[error analysis](../results/improve_02/error_analysis.json),
[trainer state](../results/improve_02/trainer_state.json),
[export manifest](../results/improve_02/export_manifest.json).
Original acceptance rule: [preregistration](../results/improve_02_plan.json).
