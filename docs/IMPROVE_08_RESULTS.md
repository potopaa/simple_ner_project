# IMPROVE-08 — learned CRF transitions on frozen emissions (2026-12-26)

## Decision

**Completed; not accepted under the registered quality gate (1/2).**
Micro F1 0.899256 (+0.351 pp vs fixed reference), slightly
higher than BIO decoding (0.898873; +0.038 pp relative to BIO).
The improvement does not meet +0.5 pp. CRF increases precision
at a small overall recall cost. IMPROVE-06 Scale remains leading
at 0.903919. Keep the CRF implementation and exact trained state
as optional research artifacts without changing model selection.

## Scope and verification

Frozen IMPROVE-01 XLM-R encoder/classifier; GPU extraction of
emissions on the fixed 10,000 training rows, CPU transition fit
(3 epochs, batch size 32, LR 0.05, seed 42), FP32 inference on
the same 11,590 validation rows with legal-BIO Viterbi CRF decoding.
This is a learned transition model over fixed emissions, not an
end-to-end fine-tuned Transformer-CRF. The training likelihood
can accommodate invalid gold transitions; decoding imposes
legal BIO. No test split was requested.

All five raw JSON records match between the outer and nested
archives. Both CRC checks passed. Model weight, package source,
training and validation identities match archived reference.
Preflight passed. CRF state uses the exact nine labels, finite
9x9 transition matrix, two finite 9-element vectors and three
finite loss values. State stores the frozen encoder and training
data identities and registered fit settings. It contains 99 scalar
transition/start/end scores. No new encoder weights were saved.
Reference model SHA-256: `68ed1f82d2aac53c816fdd427d232e1bb85567248c5d43706d20f08f9611cdff`.
CRF JSON SHA-256: `18e1109d9a59cdf01fa05aaa857e05af9a1d25f08c04b43cc5455a433eef3f51`.
Model weights not provided for independent rehashing. The source
SHA-256 and data identities are preserved in the raw record.
No measured latency or throughput for CRF is reported.

## Exact-span FP32 validation

| Class | Precision argmax | Precision CRF | Recall argmax | Recall CRF | F1 argmax | F1 CRF | Delta F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 0.947616 | 0.941481 | 0.937790 | 0.943332 | 0.942677 | 0.942406 | -0.027 |
| LOC | 0.908443 | 0.906188 | 0.927676 | 0.932588 | 0.917959 | 0.919199 | +0.124 |
| ORG | 0.866370 | 0.884265 | 0.886105 | 0.883257 | 0.876126 | 0.883761 | +0.763 |
| MISC | 0.824394 | 0.849479 | 0.826719 | 0.813923 | 0.825555 | 0.831321 | +0.577 |
| ALL | 0.892119 | 0.899577 | 0.899394 | 0.898935 | 0.895741 | 0.899256 | +0.351 |

| Registered criterion | Observed | Status |
|---|---|---|
| Micro F1 gain >= 0.5 pp | +0.351 pp | FAIL |
| All types F1 decline <= 1 pp | Max drop 0.027 pp (PER) | PASS |

| Decoder | Precision | Recall | F1 |
|---|---:|---:|---:|
| Argmax | 0.892119 | 0.899394 | 0.895741 |
| BIO | 0.897389 | 0.900362 | 0.898873 |
| CRF | 0.899577 | 0.898935 | 0.899256 |

## Error analysis

| Alignment event | Argmax | BIO | CRF |
|---|---:|---:|---:|
| exact | 17,647 | 17,666 | 17,638 |
| wrong_type | 1,242 | 1,248 | 1,236 |
| wrong_boundary | 294 | 259 | 250 |
| wrong_boundary_and_type | 65 | 63 | 68 |
| missed | 373 | 385 | 429 |
| spurious | 533 | 450 | 415 |

Overall false positives decrease 2,134 to 1,969, false negatives
increase 1,974 to 1,983. Affected sentences are 1,920, matching
BIO and below the control (1,952). MISC precision increases
2.508 pp but recall decreases 1.280 pp; 147 fewer MISC false
positives (812 to 665), 59 more MISC false negatives (799 to 858).
CRF reduces boundary and spurious events, but the missed count
increases from 373 to 429. The trade-off is more conservative
entity prediction, not a universal quality improvement.

## CRF fit

| Epoch | Training loss |
|---|---:|
| 1 | 0.357406674 |
| 2 | 0.350937932 |
| 3 | 0.350659828 |

Training loss declines; this is not held-out performance or
evidence of statistical significance. Reuse this fitted CRF
only with matching IMPROVE-01 weight identity. If later fitting
a decoder to Scale, extract its own training emissions and
document a new controlled comparison; do not add independent
improvements or combine incompatible decoder weights.

## Next

Run `improve_09`: parameter-efficient XLM-R LoRA (rank 8,
alpha 16; query/value attention projections and classifier)
on the fixed 10k sample, initially from pretrained weights.
Acceptance is a quality/efficiency trade-off: micro F1 drop
at most 1 pp, each type F1 drop at most 1 pp, trainable
parameter fraction <=10%. The merged export is standalone;
do not infer deployment memory savings from trainable fraction.

Raw evidence: [comparison](../results/improve_08/comparison.json),
[experiment](../results/improve_08/experiment.json),
[data inspection](../results/improve_08/data_inspection.json),
[error analysis](../results/improve_08/error_analysis.json),
[CRF state](../results/improve_08/crf.json).
