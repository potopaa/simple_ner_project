# DeBERTa 10k robustness — seed 43 (2026-12-27)

**Completed, independent seed repeat. Both registered control gates
passed.** The original seed-42 candidate is retained for final freeze.
This is the first of two planned additional seeds, not a final
robustness assessment or model-selection change.

## Controlled protocol and evidence

- Model: microsoft/deberta-v3-base, full fine-tuning, 183,838,473
  trainable parameters; English WikiNEuRal (Babelscape/wikineural).
- Run: `wikineural_improve_10_deberta_seed43`. Seed 43 affects
  training randomness; sample seed 42 keeps the original ordered
  training membership. The seed-42 profile uses its training seed
  implicitly for sampling; the repeat sets sample_seed=42 explicitly.
- Only seed, explicit sample seed, output directory and run name
  differ from the original resolved experiment. Same architecture,
  three epochs, LR 2e-5, batch size 8, eval batch size 16, FP16
  training on Tesla T4; independent full FP32 argmax validation.
- Training completed 3,750/3,750 steps from step 0; best checkpoint
  step 3,750, Trainer validation F1 0.910877548.
- Report session: `20261227T093959936225Z`.
- Both runs: Python 3.13.18, PyTorch 2.14.1+cu130, Transformers
  4.57.6, Datasets 4.8.5; recorded environments match.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Train: 10,000 ordered rows, SHA-256
  `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation: 11,590 rows, 19,621 gold spans, SHA-256
  `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Exported weight bytes: 735,378,268; reported
  SHA-256 `c21498cb63523aed4a4b85785323da278c2907c4bbef43c4bf56c5f73211ffbb`.

Both archive CRCs and duplicate JSON bytes match. The available
export-manifest entries match the supplied configuration, training
state, completion, validation and model metadata files. Reported
weight identity matches the manifest; actual model weights and
dataset rows were not supplied for rehashing. The archive's Python
source digest is unchanged. No held-out test data was evaluated.

## Independent full-validation results

| Metric | IMPROVE-01 | Seed 42 | Seed 43 | Seed 43 vs 42 (pp) |
|---|---:|---:|---:|---:|
| Micro precision | 0.892119 | 0.906470 | 0.905311 | -0.116 |
| Micro recall | 0.899394 | 0.916773 | 0.916569 | -0.020 |
| Micro F1 | 0.895741 | 0.911593 | 0.910905 | -0.069 |
| LOC F1 | 0.917959 | 0.930976 | 0.933165 | +0.219 |
| MISC F1 | 0.825555 | 0.842766 | 0.841397 | -0.137 |
| ORG F1 | 0.876126 | 0.899363 | 0.899220 | -0.014 |
| PER F1 | 0.942677 | 0.956701 | 0.952833 | -0.387 |

| Diagnostics | Seed 42 | Seed 43 |
|---|---:|---:|
| Exact true positives | 17,988 | 17,984 |
| False positives | 1,856 | 1,881 |
| False negatives | 1,633 | 1,637 |
| Sentences with entity errors | 1,680 | 1,691 |
| Trainer runtime (s) | 967.31 | 818.43 |

Seed 43 passes the original micro-F1 gain gate (+1.516
pp versus IMPROVE-01, minimum +0.5 pp) and per-type guard (no class
F1 drops by more than 1 pp versus control). LOC improves over seed
42; MISC, ORG and PER decline slightly. The aggregate F1 difference
is only -0.0687 pp, largely associated with a small increase in false
positives. Two-seed mean F1 is 0.911248841, and range is 0.0687 pp.
These are preliminary descriptive statistics, not statistical
significance or an independent test-set estimate. Observed training
runtime varies by Colab session; no controlled speed claim is made.

## Decision and next step

Retain seed 42 as the pre-test candidate and preserve seed 43.
Run `improve_10_deberta` with ROBUSTNESS_SEED=44 on the same
10k membership, evaluate before any held-out use, then report
mean and sample standard deviation over seeds 42/43/44.
Do not select the best seed post hoc, change the registered gates,
or promote the optional 20k scaling result. No code or registry
changes. The frozen-test evaluation remains pending.

Raw evidence: [experiment](../results/improve_10_deberta_seed43/experiment.json),
[comparison](../results/improve_10_deberta_seed43/comparison.json),
[training state](../results/improve_10_deberta_seed43/trainer_state.json),
[error analysis](../results/improve_10_deberta_seed43/error_analysis.json),
[export manifest](../results/improve_10_deberta_seed43/export_manifest.json).
