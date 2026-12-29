# DeBERTa 10k robustness and validation synthesis (2026-12-27)

**Complete: seeds 42, 43 and 44, three independent full fine-tuning
runs using the same ordered 10,000 English WikiNEuRal train rows.**
All three passed the registered control gates. No additional
training or hyperparameter exploration is scheduled. Seed 42,
selected before the robustness repeats, remains the intended
final candidate. The model freeze on Drive is not yet approved.

## Seed 44 identity and completion

Run `wikineural_improve_10_deberta_seed44`; report session
`20261227T100100436846Z`. It completed all 3,750 steps from
step zero over three epochs, with best checkpoint step 3,750.
Trainer runtime 793.5802 s;
independent FP32 validation F1 0.909667758.
The full training configuration matches seed 42 apart from the
training seed, explicit sample seed, and run/output path.

- Same model, learning rate 2e-5, batch size 8, eval batch size 16,
  FP16 training, 183,838,473 trainable parameters.
- Tesla T4; recorded Python 3.13.18, PyTorch 2.14.1+cu130,
  Transformers 4.57.6, Datasets 4.8.5.
- Source SHA-256 `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Train: 10,000 ordered rows, SHA-256
  `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation: 11,590 rows / 19,621 gold spans, SHA-256
  `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Seed 44 exported weights: 735,378,268 bytes;
  reported SHA-256 `b3f0a01d03be295927cc4a54c977f6ecfa8cc13584dd44787182bfdf5f734285`.

Both archive CRCs, matching duplicate JSON files, source digest,
registry, comparison metrics and available export-manifest files
were checked. All three reported weight hashes are distinct.
Actual model weights were not supplied for independent rehashing.
No test split or new training was loaded during this review.

## Three-seed descriptive results

All results use exact entity spans, FP32 and argmax on the same
validation split. Sample SD uses n-1 in the denominator (n=3).
The scores below are fractions, not percentages.

| Metric | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Micro precision | 0.906470 | 0.905311 | 0.906057 | 0.905946 | 0.000588 |
| Micro recall | 0.916773 | 0.916569 | 0.913307 | 0.915550 | 0.001945 |
| Micro F1 | 0.911593 | 0.910905 | 0.909668 | 0.910722 | 0.000975 |
| PER F1 | 0.956701 | 0.952833 | 0.952048 | 0.953860 | 0.002491 |
| LOC F1 | 0.930976 | 0.933165 | 0.930291 | 0.931478 | 0.001501 |
| ORG F1 | 0.899363 | 0.899220 | 0.897722 | 0.898769 | 0.000909 |
| MISC F1 | 0.842766 | 0.841397 | 0.841528 | 0.841897 | 0.000755 |

Micro F1: **91.0722% ± 0.0975 pp** (sample SD).
Observed range: 90.9668% to 91.1593%
(0.1925 pp). All three exceed IMPROVE-01 by
at least 1.3926 pp.
Every entity type improves versus IMPROVE-01 in each run.
MISC is the lowest-F1 but lowest-F1-variability class.
A small number of seeds describes observed seed sensitivity; this
is not a confidence interval, significance test, cross-domain
robustness measurement, or evidence about test F1.

| Diagnostics | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Exact true positives | 17,988 | 17,984 | 17,920 |
| False positives | 1,856 | 1,881 | 1,858 |
| False negatives | 1,633 | 1,637 | 1,701 |
| Sentences with errors | 1,680 | 1,691 | 1,706 |
| Trainer runtime (s) | 967.31 | 818.43 | 793.58 |

Session runtimes are descriptive, not a controlled timing study.

## Consolidated validation results

The unmodified project summary function was executed locally on
19 archived comparison report directories, plus the immutable
IMPROVE-01 reference. It returned 20 full-validation records,
including three DeBERTa seed rows. Reconstructed report paths
point to the corresponding repository evidence folders; this is
not a scan of the user's current Drive. The recovered baseline
diagnosis is shown separately, using its historical FP32 report.
The two 600-row inference optimization profiles are deliberately
excluded from the full-validation ranking.

| Run | Micro F1 | Decision / scope |
|---|---:|---|
| Recovered baseline (DIAG-01) | 0.876362 | Historical FP32 validation |
| xlmr_wikineural_improve_01 | 0.895741 | Immutable reference |
| wikineural_improve_10_bert | 0.906152 | Control criteria pass; not selected |
| wikineural_improve_10_deberta | 0.911593 | Selected, pending freeze |
| wikineural_improve_10_deberta_scale | 0.915831 | Highest observed F1; marginal gate failed |
| wikineural_improve_10_deberta_seed43 | 0.910905 | Robustness repeat; both gates pass |
| wikineural_improve_10_deberta_seed44 | 0.909668 | Robustness repeat; both gates pass |
| wikineural_improve_10_distilbert | 0.890635 | Rejected by registered criteria |
| wikineural_improve_10_roberta | 0.907988 | Control criteria pass; not selected |
| xlmr_wikineural_improve_02 | 0.892508 | Rejected by registered criteria |
| xlmr_wikineural_improve_03 | 0.895412 | Rejected by registered criteria |
| xlmr_wikineural_improve_04_lr_high | 0.896552 | Rejected by registered criteria |
| xlmr_wikineural_improve_04_lr_low | 0.888596 | Rejected by registered criteria |
| xlmr_wikineural_improve_04_scheduler | 0.894928 | Rejected by registered criteria |
| xlmr_wikineural_improve_04_warmup | 0.893132 | Rejected by registered criteria |
| xlmr_wikineural_improve_05 | 0.892279 | Rejected by registered criteria |
| xlmr_wikineural_improve_06_sampling | 0.894417 | Rejected by registered criteria |
| xlmr_wikineural_improve_06_scale | 0.903919 | Control criteria pass; not selected |
| xlmr_wikineural_improve_07 | 0.898873 | Rejected by registered criteria |
| xlmr_wikineural_improve_08 | 0.899256 | Rejected by registered criteria |
| xlmr_wikineural_improve_09 | 0.469245 | Rejected by registered criteria |

IMPROVE-06 dedup remains skipped as an audited no-op.
The optional DeBERTa 20k result (0.915831) is highest observed
F1 but failed the predeclared additional +0.5 pp scaling gate
against 10k. No threshold is changed. FP16 optimization passed
both gates on IMPROVE-01; CPU dynamic INT8 failed quality.

## Pre-test decision and next action

Freeze exactly the recovered baseline, fixed IMPROVE-01, and
original DeBERTa 10k seed 42, each with argmax. Expected reported
weight hashes for review of the actual Drive-generated draft:

| Model | SHA-256 |
|---|---|
| Recovered baseline | `f72e077db484dde78fb8893b31fbc328b9d324aab31074353b67990e32240979` |
| IMPROVE-01 | `68ed1f82d2aac53c816fdd427d232e1bb85567248c5d43706d20f08f9611cdff` |
| Selected DeBERTa | `3369bf0a7547dd43887bc05e9fe62c1c51af1827cd93b9cc2269bc54efac3a39` |

Generate the freeze with the existing CPU workflow and review
the actual file identities. Do not create an approved freeze
from metadata alone. The original baseline experiment did
have an earlier test evaluation, as recorded in results/baseline.json;
the recovered weights are not proven identical. The later ablations
and robustness decisions were based on validation, not on those
historical test metrics. The forthcoming final comparison is a
single frozen comparison of these three exports, not the first
time the benchmark test split was ever inspected. Do not tune
after observing the final test metrics.

Evidence: [seed 44 comparison](../results/improve_10_deberta_seed44/comparison.json),
[seed 43 report](ROBUSTNESS_SEED43_RESULTS.md),
[all-seed statistics](../results/robustness_20261227.json),
[consolidated summary](../results/summary_20261227.json).
