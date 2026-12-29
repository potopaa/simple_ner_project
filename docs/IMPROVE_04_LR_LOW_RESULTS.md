# IMPROVE-04 — lower learning rate (2026-12-25)

## Decision

**Completed; not accepted for model selection.** Zero of two registered
criteria passed. Retain IMPROVE-01. Reducing the learning rate from 2e-5
to 1e-5 under the fixed three-epoch schedule lowered micro F1 by 0.715 pp.
Both ORG and MISC exceeded the allowable one-point F1 regression.

## Run identity

- XLM-RoBERTa base, English WikiNEuRal, 10,000 ordered training sentences
  and 11,590 validation sentences; seed 42; FP16 training on Tesla T4.
- Unweighted cross-entropy, linear schedule, no warmup, max length 256,
  batch sizes 8/16, three epochs. Only learning rate changes relative to
  IMPROVE-01's registered configuration.
- Preflight passed; 3,753/3,753 steps from step zero; best checkpoint:
  epoch 3, step 3,753. Ordered data fingerprints match the reference.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Export manifest reports 1,109,863,956 bytes, SHA-256
  `3d0100f0a529571332dd112a88abba364abeb327b9a419cc468e8005d3c55fdb`.
  The model binary was not supplied, so this is reported export metadata,
  not an independently rehashed model file.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision low LR | Recall ref. | Recall low LR | F1 ref. | F1 low LR | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.939183 | 0.937790 | 0.941366 | 0.942677 | 0.940273 | -0.240 |
| LOC | 0.908443 | 0.904101 | 0.927676 | 0.926152 | 0.917959 | 0.914993 | -0.297 |
| ORG | 0.866370 | 0.852859 | 0.886105 | 0.866458 | 0.876126 | 0.859605 | -1.652 |
| MISC | 0.824394 | 0.812757 | 0.826719 | 0.815224 | 0.825555 | 0.813989 | -1.157 |
| ALL | 0.892119 | 0.883515 | 0.899394 | 0.893736 | 0.895741 | 0.888596 | -0.715 |


| Prespecified criterion | Actual | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | -0.715 pp | FAIL |
| Each entity-type F1 drop <= 1 pp | ORG -1.652 pp; MISC -1.157 pp | FAIL |

## Training dynamics

| Epoch | Trainer validation F1 | Validation loss |
|---|---:|---:|
| 1 | 0.873688 | 0.054992 |
| 2 | 0.882822 | 0.053596 |
| 3 | 0.888669 | 0.051500 |


F1 rose and validation loss fell consistently through epoch three.
The run may have had insufficient adaptation at the lower learning rate
within the fixed schedule; this is a hypothesis, not proof that 1e-5
cannot work with another schedule. The final Trainer F1
(0.888669) differs slightly from the independent FP32 report
(0.888596), which is the value used for model selection.

Trainer-reported duration: 971.6281 s
(30.879 samples/s). Final Trainer evaluation:
16.7515 s
(691.878 samples/s).
Elapsed-time differences between Colab sessions are not an isolated
inference benchmark.

## Error analysis

| Diagnostic category | IMPROVE-01 | Low LR |
|---|---:|---:|
| exact | 17647 | 17536 |
| wrong_type | 1242 | 1329 |
| wrong_boundary | 294 | 322 |
| wrong_boundary_and_type | 65 | 77 |
| missed | 373 | 357 |
| spurious | 533 | 584 |


Overall exact true positives fell by 111 (17,647 to 17,536);
false positives rose by 178 (2,134 to 2,312). MISC true positives fell
from 3,812 to 3,759; its false positives increased from 812 to 866.
The reduction of MISC-to-LOC alignments (207 to 192) was insufficient
to offset the other errors.

## Next step

Run `improve_04_lr_high` independently (3e-5), then the registered warmup
and cosine scheduler alternatives. Preserve the same IMPROVE-01
reference and change only the corresponding profile setting. No held-out
test evaluation or inference benchmark has been run; the evidence is
single-seed validation only.

Raw evidence: [comparison](../results/improve_04_lr_low/comparison.json),
[experiment](../results/improve_04_lr_low/experiment.json),
[error analysis](../results/improve_04_lr_low/error_analysis.json),
[trainer state](../results/improve_04_lr_low/trainer_state.json),
[export manifest](../results/improve_04_lr_low/export_manifest.json).
