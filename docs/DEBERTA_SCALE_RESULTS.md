# Optional DeBERTa scaling follow-up — results

**Reviewed:** 2026-12-27. **Technical status:** completed.
**Original control gates:** 2/2 passed.
**Additional predeclared scaling-specific gates:** 1/2 passed.
**Decision:** retain DeBERTa 10k as the candidate for robustness and
final freeze. DeBERTa 20k has the highest measured validation F1,
but does not meet the predeclared marginal improvement criterion.
Preserve both exported models and original evidence.

## Hypothesis and protocol

The optional `improve_10_deberta_scale` profile was registered after
IMPROVE-10 and before this training run. It starts independently
from microsoft/deberta-v3-base, doubles raw train rows to 20,000,
and holds DeBERTa 10k settings fixed: three epochs, seed 42, length
256, train/eval batch sizes 8/16, LR 2e-5, linear decay, ordinary
cross-entropy, FP16 training on Tesla T4. The number of optimizer
steps doubles because epochs are held fixed; this does not isolate
data coverage from number of updates. Independent exact-span
FP32 argmax evaluation uses the fixed 11,590 English validation
sentences (19,621 gold spans). No test evaluation occurred.

## Evidence verification

Both uploaded ZIP layers passed CRC. All four duplicated JSON
reports match byte-for-byte. The ten inner JSON files are archived
unchanged in [results/improve_10_deberta_scale](../results/improve_10_deberta_scale/).
Registry and resolved configuration, source hash, reference and
candidate metric consistency were verified. The 20k train fingerprint
matches the exact audited IMPROVE-06 Scale rows. Validation matches
the immutable control. Reported exported weight identity matches
the manifest; all five attached manifest-covered files match sizes
and SHA-256 hashes. Actual large weight bytes were not included.

- Run: `wikineural_improve_10_deberta_scale`; report session
  `20261227T090119769050Z`; preflight passed.
- Train SHA-256: `078e2c3ddfe10c89aa5cfa4570b1a05d7e68e443a00fc39810618ca9e1fcbf62`.
- Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Reported exported weight SHA-256: `1c8ff752bed104cbe119f3755ac0360f9df2d25818b8207f13110c4bca257106`.
- Runtime: Python 3.13.18, torch 2.14.1+cu130, transformers 4.57.6,
  datasets 4.8.5, accelerate 1.16.0, tokenizers 0.22.2, NumPy 2.4.6,
  PEFT 0.22.0 (LoRA disabled).

## Exact-span validation

| Entity | 10k P | 20k P | 10k R | 20k R | 10k F1 | 20k F1 | Delta F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.906470 | 0.911967 | 0.916773 | 0.919729 | 0.911593 | 0.915831 | +0.424 |
| PER | 0.957557 | 0.952728 | 0.955846 | 0.958348 | 0.956701 | 0.955530 | -0.117 |
| LOC | 0.929875 | 0.926878 | 0.932080 | 0.933943 | 0.930976 | 0.930397 | -0.058 |
| ORG | 0.894174 | 0.897759 | 0.904613 | 0.912585 | 0.899363 | 0.905112 | +0.575 |
| MISC | 0.827104 | 0.854373 | 0.859033 | 0.860117 | 0.842766 | 0.857235 | +1.447 |

20k DeBERTa improves micro F1 by 0.424 pp over the 10k model and
2.009 pp over the original XLM-R control. Compared to 20k XLM-R
(0.903919), the gain is 1.191 pp. MISC F1 improves by 1.447 pp and
ORG by 0.575 pp over 10k; PER and LOC decline slightly. MISC precision
increases from 0.827104 to 0.854373 (+2.727 pp), with recall improving
by 0.108 pp.

| Error measure | DeBERTa 10k | DeBERTa 20k |
|---|---:|---:|
| True positives | 17,988 | 18,046 |
| False positives | 1,856 | 1,742 |
| False negatives | 1,633 | 1,575 |
| Predicted entities | 19,844 | 19,788 |
| Sentences with errors | 1,680 | 1,534 |
| Wrong type (aligned) | 1,026 | 1,012 |
| Wrong boundary | 246 | 224 |
| Wrong type and boundary | 60 | 64 |
| Missed | 301 | 275 |
| Spurious | 524 | 442 |

MISC-to-LOC aligned errors increase from 140 to 145 despite
aggregate MISC improvements. Error categories need not all improve
together.

## Convergence and cost

Training completed 7,500/7,500 steps from zero. The final checkpoint
is best. Trainer F1 by epoch: 0.904761, 0.912555, 0.915855.
Independent FP32 F1 is 0.915831 (-0.002 pp relative to Trainer).

| Measure | DeBERTa 10k | DeBERTa 20k |
|---|---:|---:|
| Train rows | 10,000 | 20,000 |
| Steps | 3,750 | 7,500 |
| Parameters (all trainable) | 183,838,473 | 183,838,473 |
| Weight bytes | 735,378,268 | 735,378,268 |
| Trainer runtime (s) | 967.3086 | 1,401.8809 |
| Trainer runtime (min) | 16.12 | 23.36 |

Weight file size is unchanged. Observed runtime is 44.92% higher,
not double; throughput varied between separate Colab sessions.
This is not a controlled timing comparison, and peak memory /
deployment inference latency have not been measured here.

## Decision against the predeclared gates

| Gate | Measured | Decision |
|---|---|---|
| Original micro gain >= 0.5 pp vs IMPROVE-01 | +2.009 pp | PASS |
| Original per-type drop <= 1 pp vs IMPROVE-01 | all improve | PASS |
| Additional micro gain >= 0.5 pp vs DeBERTa 10k | +0.424 pp | FAIL |
| Additional per-type drop <= 1 pp vs DeBERTa 10k | worst -0.117 pp | PASS |

The scaling-specific target was F1 >= 0.9165925503610793;
observed 0.9158314090689943 falls short by 0.076114 pp. The
raw comparison.json correctly reports eligible_for_review
against the original control only; it is not altered to encode
the additional manual review. The prospective follow-up gates
documented before training in
[IMPROVE-10 completion](IMPROVE_10_DISTILBERT_RESULTS.md)
determine that the 10k model remains the selected training
candidate. Near-threshold differences do not establish statistical
significance; the conclusion is an operational decision under
a fixed rule, not a claim that 20k is intrinsically worse.
No thresholds were revised post hoc.

## Next steps

Complete registered `improve_11` (FP32 vs FP16 inference parity
and benchmark on the fixed 600-row validation sample of IMPROVE-01).
Then repeat `improve_10_deberta` at seeds 43 and 44 with fixed
10k sample membership (sample_seed 42); report mean, sample
standard deviation and per-run metrics. Keep seed 42 as the
candidate artifact unless a different choice is explicitly
justified before the held-out evaluation. Complete summarize,
freeze and final test/benchmark under the existing protocol.
No new fine-tuning hypotheses are scheduled.

No Python source, registry, requirements or original reports were
modified in this documentation update.
