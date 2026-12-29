# Final frozen test evaluation (2026-12-27)

**Completed on Tesla T4.** The selected DeBERTa-v3-base 10k model
(seed 42) reaches exact-span test micro F1 **0.910828**
(91.0828%), +3.658 percentage points against the recovered
baseline and +1.790 pp against IMPROVE-01. The original
pre-test selection remains unchanged; no post-test tuning is planned.

## Evidence and protocol

- Final session: `20261227T102957709559Z`.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Python 3.13.18, Tesla T4, CUDA 13.0,
  PyTorch 2.14.1+cu130, Transformers 4.57.6,
  Datasets 4.8.5, Accelerate 1.16.0.
- Data: Babelscape/WikiNEuRal English `test_en`, 11,597
  sentences, 267,155 words and 19,675 annotated entity spans.
  Ordered test SHA-256: `60dfa9ac2ce961528b7a17e2c8be1349b28fe25ae74f783fe28d0c71d792b830`.
- All three models use the same full test split, argmax decoder,
  exact entity spans and FP32 evaluation with batch size 16.
- Benchmark: 600 test rows selected with seed 42; SHA-256
  `e5c3df452f73fc42ce9d9013ac149abed0ea7c0f6007bd204e30c69c11b9b6e3`. Three repeats in each
  precision, batch size 16, 1,800 sentence evaluations per mode.
  Times include tokenization, inference and decoding, excluding
  model loading and warm-up; CUDA synchronization is enabled.

The received final report ZIP passed CRC validation. Its approved
freeze matches the previously reviewed draft exactly after changing
only approved=false to approved=true. All reported model hashes
match the earlier exports and the archived Python source digest
matches the final environment. Internal scores, supports and
benchmark calculations were independently checked. The original
weights and dataset rows are not in the report and were not
rehashed or rescored locally. The user previously verified the
three weight hashes on Drive. The final runner itself requires
matching weight identities before evaluation.

| Frozen model | Weight bytes | SHA-256 |
|---|---:|---|
| Recovered XLM-R baseline | 1,109,863,956 | `f72e077db484dde78fb8893b31fbc328b9d324aab31074353b67990e32240979` |
| XLM-R IMPROVE-01 | 1,109,863,956 | `68ed1f82d2aac53c816fdd427d232e1bb85567248c5d43706d20f08f9611cdff` |
| DeBERTa 10k (selected) | 735,378,268 | `3369bf0a7547dd43887bc05e9fe62c1c51af1827cd93b9cc2269bc54efac3a39` |

The original baseline had previously been evaluated on the test
split, before the later controlled ablations. The final recovered
baseline's test metrics are identical to that historical report;
this does not establish byte-identical weights. Later candidates
and seed repeats were compared using validation, and the selection
was fixed before the current final test run. Thus the final
comparison is a pre-frozen three-model test evaluation, not a
claim of a never previously inspected benchmark split.

## Quality comparison

| Metric | Recovered baseline | IMPROVE-01 | DeBERTa 10k | Selected vs baseline (pp) |
|---|---:|---:|---:|---:|
| Micro precision | 0.869067 | 0.890022 | 0.905928 | +3.686 |
| Micro recall | 0.879492 | 0.895858 | 0.915781 | +3.629 |
| Micro F1 | 0.874248 | 0.892930 | 0.910828 | +3.658 |
| LOC F1 | 0.897222 | 0.907969 | 0.923905 | +2.668 |
| MISC F1 | 0.799809 | 0.830915 | 0.847230 | +4.742 |
| ORG F1 | 0.859606 | 0.882039 | 0.916906 | +5.730 |
| PER F1 | 0.932763 | 0.943222 | 0.954628 | +2.187 |

| Exact entity counts (reconstructed from precision, recall, support) | Baseline | IMPROVE-01 | DeBERTa |
|---|---:|---:|---:|
| True positives | 17,304 | 17,626 | 18,018 |
| False positives | 2,607 | 2,178 | 1,871 |
| False negatives | 2,371 | 2,049 | 1,657 |

All four types improve against both control models. ORG has the
largest absolute F1 gain against the recovered baseline;
MISC remains the weakest type. DeBERTa test F1 is
-0.0765 pp from its seed-42 validation score.
The two splits have different examples and class distributions;
this descriptive gap is not a significance test.

## Deployment trade-offs

| Model | FP32 sentences/s | FP16 sentences/s | Mixed precision speedup | FP32 p95 batch ms | FP16 p95 batch ms |
|---|---:|---:|---:|---:|---:|
| Recovered XLM-R baseline | 264.94 | 727.13 | 2.745x | 80.39 | 28.22 |
| XLM-R IMPROVE-01 | 207.89 | 778.90 | 3.747x | 102.13 | 26.81 |
| DeBERTa 10k (selected) | 189.32 | 403.73 | 2.133x | 119.64 | 51.00 |

| Model | FP32 p50 batch ms | FP16 p50 batch ms | FP32 elapsed s | FP16 elapsed s |
|---|---:|---:|---:|---:|
| Recovered XLM-R baseline | 56.06 | 21.05 | 6.7940 | 2.4755 |
| XLM-R IMPROVE-01 | 69.40 | 19.34 | 8.6586 | 2.3110 |
| DeBERTa 10k (selected) | 79.26 | 30.95 | 9.5077 | 4.4585 |

The selected model uses 33.74% fewer serialized
weight bytes than XLM-R, but its measured throughput is lower
on this workload and hardware in both precision modes.
The same-model FP16 speedup is 2.133x;
the p95 batch latency drops from
119.64 to 51.00 ms.
Batch latency is not online single-request latency.

The final test scores are FP32 only. The final benchmark records
FP16 speed, not FP16 entity quality or prediction agreement.
The earlier IMPROVE-11 parity pass applies to XLM-R IMPROVE-01
on a fixed validation subset, not DeBERTa. Use FP32 for the
quality-verified configuration; do not assert DeBERTa FP16
parity, general hardware speedups, peak memory consumption or
serving/energy-cost gains without measurements.

## Complete study and selection

- Immutable XLM-R 10k reference, 20k data scaling, independent
  hyperparameter/loss/sampling/decoding/LoRA ablations, four
  alternative English encoders, and combined DeBERTa 20k.
- DeBERTa 20k had the highest observed validation F1 (0.915831)
  but missed the predeclared additional 0.5 pp marginal-gain
  threshold versus 10k (actual +0.424 pp); the 10k seed-42
  candidate was retained, rather than changing the decision rule.
- Three seed repeats on identical 10k rows: validation mean F1
  0.910722 ± 0.000975
  sample SD (n=3); these are descriptive statistics, not an
  independent test mean or confidence interval.
- Earlier CPU INT8 optimization rejected (quality loss);
  GPU FP16 accepted on the XLM-R reference. Final DeBERTa FP16
  speed measured but parity not confirmed.

No further model selection or training should use the final test
scores. Version 1.5.0 keeps these reports unchanged and records a separate
source fingerprint. No new GPU training or final test is needed to review
the study. Check distribution rights before publishing weights.

## Raw evidence

- [Approved freeze](../results/final/freeze.json)
- [Reviewed draft](../results/final/freeze_draft.json)
- [Runtime environment](../results/final/environment.json)
- [Final evaluation](../results/final/evaluation.json)
- [Verification record](../results/final/verification.json)
- [Complete validation and robustness](ROBUSTNESS_RESULTS.md)
- [Combined architecture/data scaling result](DEBERTA_SCALE_RESULTS.md)
- [Model card](../MODEL_CARD.md)
