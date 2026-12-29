# IMPROVE-11 — GPU mixed-precision inference (2026-12-27)

**Completed; accepted (2/2 registered criteria), on IMPROVE-01.**
CUDA FP16 mixed-precision inference increased throughput from
293.724 to 883.830 sentences/s (3.009x, +200.905%) without any
observed change in predicted word tags or entity metrics on
the fixed 600-row English validation sample. No fine-tuning,
new model-weight export, or held-out evaluation took place.

## Protocol and identity checks

The registered optimization profile loads the frozen IMPROVE-01
XLM-RoBERTa export and compares FP32 against CUDA FP16. It
uses batch size 16 and three benchmark repeats over the same
600 validation rows selected with seed 42. The benchmark times
tokenization, inference and word-tag decoding, synchronizes CUDA,
and excludes model loading and warm-up. Each mode processes
1,800 sentences (600 distinct validation sentences, repeated three
times); p50 and p95 describe batch latency, not single requests.

- Python 3.13.18, Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0,
  Transformers 4.57.6, Datasets 4.8.5.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Reference weight bytes: 1,109,863,956; reported SHA-256:
  `68ed1f82d2aac53c816fdd427d232e1bb85567248c5d43706d20f08f9611cdff`.
- Training identity: 10,000 rows, SHA-256
  `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Full validation identity: 11,590 rows, SHA-256
  `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Benchmark subset: 600 rows, SHA-256
  `0ddb9941975a40ba1c992bfc74ffda7d57585a0c6bdb89298ecada8818240f12`.
- Report session: `20261227T091124792994Z`.

Reported source, data and model identities match the registry,
archived Python modules and prior CPU INT8 experiment. Preflight
passed. Outer and nested archive CRCs passed, and duplicate JSON
files were byte-identical. The actual exported weights and row
contents were not supplied for independent rehashing.

## Exact entity-span quality

Both precisions returned the same aggregate and per-type scores.

| Entity | Precision (both) | Recall (both) | FP32 F1 | FP16 F1 | Support |
|---|---:|---:|---:|---:|---:|
| PER | 0.941980 | 0.945205 | 0.943590 | 0.943590 | 292 |
| LOC | 0.932660 | 0.938983 | 0.935811 | 0.935811 | 295 |
| ORG | 0.840491 | 0.907285 | 0.872611 | 0.872611 | 151 |
| MISC | 0.827839 | 0.852830 | 0.840149 | 0.840149 | 265 |
| ALL | 0.892788 | 0.913260 | 0.902908 | 0.902908 | 1003 |

Whole-sentence tag-sequence agreement: 100%; word-tag agreement:
100%. This is subset parity, not a claim of full-validation or
held-out equivalence. These scores must not enter the training
ablation ranking.

## Throughput and latency

| Metric | FP32 | FP16 |
|---|---:|---:|
| Sentences processed | 1800 | 1800 |
| Elapsed seconds | 6.128199 | 2.036591 |
| Sentences per second | 293.724143 | 883.830100 |
| Batch p50 ms | 55.397129 | 17.800252 |
| Batch p95 ms | 69.768363 | 21.237176 |
| Amortized ms/sentence | 3.404555 | 1.131439 |

| Registered criterion | Observed | Status |
|---|---|---|
| F1 drop <= 0.5 pp | 0.000 pp | PASS |
| Throughput >= 1.10x | 3.009048x | PASS |

## Comparison with CPU dynamic INT8

| Optimization | FP32 F1 | Candidate F1 | Speedup vs same-device FP32 | Decision |
|---|---:|---:|---:|---|
| CPU dynamic INT8 | 0.902908 | 0.710327 | 1.376095x | Rejected (1/2) |
| GPU mixed FP16 | 0.902908 | 0.902908 | 3.009048x | Accepted (2/2) |

Both use identical 600-row validation sample and the same original
weights; CPU and GPU timings each use their own FP32 baseline.
This does not isolate the effect of precision across devices.
The CPU candidate quantizes Linear modules dynamically. GPU FP16
uses mixed precision at runtime, not a new half-size weight file.
No peak memory, energy or serialized FP16 size was measured.
These are measurements in single Colab sessions, not a universal
hardware speedup or evidence of parity on other encoders, including
DeBERTa. The final benchmark will report timings per frozen model.

## Next steps

Optimization exploration is complete. DeBERTa 10k remains the
selected candidate for robustness. Independently repeat
`improve_10_deberta` with seeds 43 and 44, fixed sample seed 42,
unchanged training membership, and new run folders. Preserve seed
42 as the candidate for final freeze; the additional seeds measure
sensitivity rather than selecting a seed by held-out performance.
Summarize all available validation evidence, approve the freeze,
then execute the held-out final evaluation. No source, registry,
notebook, or registered acceptance gates were changed.

Raw evidence: [experiment](../results/improve_11/experiment.json),
[data inspection](../results/improve_11/data_inspection.json),
[parity](../results/improve_11/parity.json),
[benchmark](../results/improve_11/benchmark.json),
[decision](../results/improve_11/optimization_decision.json).
