# IMPROVE-11 INT8 — CPU inference optimization

Run session: `20261225T192023959450Z` (UTC); report reviewed 2026-12-26.

## Decision

**Completed; rejected (1/2 criteria).** Dynamic INT8 Linear quantization
increased throughput by 37.61% (1.376x) at the cost of 19.258 pp
micro F1. This is much larger than the registered maximum drop of
0.5 pp. Keep the original IMPROVE-01 FP32 reference for CPU inference.
No training or weight export occurred for this profile.

## Controlled comparison

The runner loads the IMPROVE-01 XLM-RoBERTa model, deep-copies
the predictor, and applies PyTorch dynamic quantization with
`torch.qint8` to `torch.nn.Linear` modules in the candidate only.
It scores both models with exact entity spans on the same 600
English WikiNEuRal validation sentences selected with seed 42,
then benchmarks batch size 16 across three repeats per model.
The benchmark's candidate precision field says FP32 because the
inference mode is FP32; its Linear modules are dynamically quantized.
The resolved training configuration retains CUDA/FP16 defaults, but
the recorded runtime environment and benchmark are CPU-only.

- Python 3.13.18, PyTorch 2.14.1+cpu, Transformers 4.57.6.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Reference weights: 1,109,863,956 bytes;
  reported SHA-256 `68ed1f82d2aac53c816fdd427d232e1bb85567248c5d43706d20f08f9611cdff`.
- Ordered training identity: 10,000 rows,
  SHA-256 `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Ordered validation identity: 11,590 rows,
  SHA-256 `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Benchmark subset SHA-256: `0ddb9941975a40ba1c992bfc74ffda7d57585a0c6bdb89298ecada8818240f12`.

Preflight passed. Reported identities match the qualified reference
registry and archived source. The weights were not supplied for
independent rehashing. No held-out test split was used.

## Quality (600 validation sentences)

| Entity | Precision FP32 | Precision INT8 | Recall FP32 | Recall INT8 | F1 FP32 | F1 INT8 | F1 delta (pp) | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.941980 | 0.898678 | 0.945205 | 0.698630 | 0.943590 | 0.786127 | -15.746 | 292 |
| LOC | 0.932660 | 0.829630 | 0.938983 | 0.759322 | 0.935811 | 0.792920 | -14.289 | 295 |
| ORG | 0.840491 | 0.736842 | 0.907285 | 0.649007 | 0.872611 | 0.690141 | -18.247 | 151 |
| MISC | 0.827839 | 0.508523 | 0.852830 | 0.675472 | 0.840149 | 0.580227 | -25.992 | 265 |
| ALL | 0.892788 | 0.717923 | 0.913260 | 0.702891 | 0.902908 | 0.710327 | -19.258 | 1003 |

Whole-sentence tag-sequence agreement was 61.00%;
word-level tag agreement was 97.17%. High word
agreement does not imply high entity F1, since most word tags are O.
Every entity type degraded; MISC had the largest F1 drop.
Do not compare these subset scores numerically against full-validation
scores in the training ablation table.

## CPU benchmark

| Metric | FP32 reference | INT8 candidate |
|---|---:|---:|
| Sentences processed | 1,800 | 1,800 |
| Elapsed seconds | 345.276 | 250.910 |
| Sentences/second | 5.213221 | 7.173888 |
| Amortized ms/sentence | 191.820 | 139.394 |
| Batch p50 ms | 2862.604 | 2063.350 |
| Batch p95 ms | 4432.744 | 3414.533 |

| Criterion | Observed | Status |
|---|---|---|
| Throughput >= 1.10x | 1.376095x | PASS |
| F1 drop <= 0.5 pp | -19.258 pp | FAIL |

These timings describe one Colab CPU session, not cross-hardware
performance. CPU model, thread settings, quantization backend,
peak memory and quantized serialized model size were not recorded.
The results do not establish that all INT8 methods fail: selective
Linear quantization, calibrated/static quantization, and alternative
backends may have different trade-offs. They are future hypotheses,
not measured improvements or changes to the current registry.

## Next steps

Run the CPU-only summary of saved full-validation experiments.
The current summary command intentionally omits optimization
reports without comparison.json; use this separate record for INT8.
A full training-pool audit should precede deduplication, since the
existing audit covers only the selected 10,000 training rows.
When compatible GPU access returns, resume the registered sequence at
`improve_06_scale` without altering the reference or thresholds.

Raw evidence: [experiment](../results/improve_11_int8/experiment.json),
[data inspection](../results/improve_11_int8/data_inspection.json),
[parity](../results/improve_11_int8/parity.json),
[benchmark](../results/improve_11_int8/benchmark.json),
[decision](../results/improve_11_int8/optimization_decision.json).
