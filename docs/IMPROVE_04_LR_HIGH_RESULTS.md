# IMPROVE-04 — higher learning rate (2026-12-25)

## Decision

**Completed; highest observed validation micro F1 so far, but not accepted
under the prespecified rule.** One of two criteria passed. Micro F1 improved
by 0.081 pp, below the required 0.5 pp. IMPROVE-01 remains the accepted
leading candidate; retain the high-LR weights and reports as a distinct
experimental candidate.

## Run identity

- XLM-RoBERTa base; English WikiNEuRal; 10,000 ordered training sentences,
  11,590 validation sentences; seed 42; FP16 training on Tesla T4.
- Three epochs, unweighted cross-entropy, linear scheduler, no warmup,
  max length 256, batch sizes 8/16. The sole intended change from the
  registered reference configuration was LR 2e-5 to 3e-5.
- Preflight passed; 3,753/3,753 steps from step zero. Best checkpoint:
  epoch 3, step 3,753. Source and ordered data fingerprints match the
  qualified reference.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Export manifest reports 1,109,863,956 bytes,
  SHA-256 `0fe0505df045fffe7cc1a1b33675035d783e68f43df09669b75dbe7ec69b473f`.
  The model binary was not supplied; the hash is reported metadata,
  not an independently verified binary hash.

## Independent FP32 argmax validation (exact spans)

| Class | Precision ref. | Precision high LR | Recall ref. | Recall high LR | F1 ref. | F1 high LR | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.938355 | 0.937790 | 0.944226 | 0.942677 | 0.941281 | -0.140 |
| LOC | 0.908443 | 0.905738 | 0.927676 | 0.927676 | 0.917959 | 0.916576 | -0.138 |
| ORG | 0.866370 | 0.867935 | 0.886105 | 0.883257 | 0.876126 | 0.875529 | -0.060 |
| MISC | 0.824394 | 0.838326 | 0.826719 | 0.825417 | 0.825555 | 0.831822 | +0.627 |
| ALL | 0.892119 | 0.892724 | 0.899394 | 0.900413 | 0.895741 | 0.896552 | +0.081 |


| Registered criterion | Observed | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | +0.081 pp | FAIL |
| Each entity-type F1 drop <= 1 pp | Maximum drop 0.140 pp (PER) | PASS |

## LR comparison (fixed three-epoch schedule)

| Metric | 1e-5 | 2e-5 (reference) | 3e-5 |
|---|---:|---:|---:|
| PER F1 | 0.940273 | 0.942677 | 0.941281 |
| LOC F1 | 0.914993 | 0.917959 | 0.916576 |
| ORG F1 | 0.859605 | 0.876126 | 0.875529 |
| MISC F1 | 0.813989 | 0.825555 | 0.831822 |
| ALL F1 | 0.888596 | 0.895741 | 0.896552 |


## Training dynamics

| Epoch | Trainer validation F1 | Validation loss |
|---|---:|---:|
| 1 | 0.844202 | 0.067221 |
| 2 | 0.886130 | 0.052723 |
| 3 | 0.896552 | 0.051275 |


The first epoch was relatively weak, followed by substantial improvement
in epochs 2 and 3. Validation loss decreased throughout. This motivates
the planned independent warmup experiment, but does not establish
instability or causality. The final Trainer F1 and independent FP32 F1
agree in the supplied reports.

Trainer-reported training time: 913.5516 s
(32.842 samples/s). Final Trainer evaluation:
17.2674 s
(671.207 samples/s).
Colab session timings are not a controlled independent inference benchmark.

## Error analysis

| Category | Reference | High LR |
|---|---:|---:|
| exact | 17647 | 17667 |
| wrong_type | 1242 | 1235 |
| wrong_boundary | 294 | 281 |
| wrong_boundary_and_type | 65 | 80 |
| missed | 373 | 358 |
| spurious | 533 | 527 |


Overall true positives rose by 20 (17,647 to 17,667), false positives
fell by 11 (2,134 to 2,123), and false negatives fell by 20.
MISC F1 improved by 0.627 pp, driven by precision (+1.393 pp);
MISC recall decreased by 0.130 pp. MISC false positives fell from
812 to 734, while true positives fell from 3,812 to 3,806 and
MISC-to-LOC alignments increased from 207 to 214. This is a trade-off,
not a universal reduction of MISC errors.

## Next experiment and limitations

Run the registered warmup profile independently: LR 2e-5, warmup ratio
0.1, linear scheduler, three epochs. This changes warmup only relative
to IMPROVE-01, not warmup plus the high LR. Then evaluate the registered
cosine scheduler independently. No thresholds or settings have changed.
The results are single-seed validation evidence. No held-out test or
independent inference benchmark is available for this candidate.

Raw evidence: [comparison](../results/improve_04_lr_high/comparison.json),
[experiment](../results/improve_04_lr_high/experiment.json),
[error analysis](../results/improve_04_lr_high/error_analysis.json),
[trainer state](../results/improve_04_lr_high/trainer_state.json),
[export manifest](../results/improve_04_lr_high/export_manifest.json).
