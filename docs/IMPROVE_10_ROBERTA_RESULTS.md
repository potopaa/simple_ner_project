# IMPROVE-10 RoBERTa: encoder architecture comparison

**Reviewed:** 2026-12-26. **Decision:** eligible for review (2/2 registered
criteria). RoBERTa is the highest measured eligible validation candidate;
BERT remains a smaller alternative. Final selection is not frozen.
IMPROVE-01 remains the immutable reference for the registered ablations.

## Hypothesis and protocol

The independently registered `improve_10_roberta` profile replaces the
pretrained checkpoint with `roberta-base`. It uses the fixed 10,000
English WikiNEuRal training sentences, three epochs, seed 42, maximum
length 256, train batch size 8, eval batch size 16, LR 2e-5, linear decay,
standard cross-entropy and FP16 training on Tesla T4. No LoRA, Scale or
other preceding changes are carried over. Full FP32 argmax evaluation
uses the same 11,590 validation sentences and 19,621 gold spans. The
comparison evaluates checkpoint families (including pretraining and
their tokenizers) under a common schedule, not isolated architecture or
architecture-specific tuned configurations.

## Evidence verification

Both uploaded ZIP layers passed CRC checks. All four outer JSON reports
match their inner copies byte-for-byte. The ten original inner JSON
records are archived in [results/improve_10_roberta](../results/improve_10_roberta/).
The profile and resolved settings match the registry, ordered train and
validation fingerprints match the control, and comparison metrics match
the archived control and candidate error analyses. Source digest was
recomputed from the archived Python package and matches the reported
digest. The reported weight identity matches the manifest, and all
five attached manifest-covered files match their byte counts and
SHA-256 digests. Actual weight bytes are not included and were not
independently verified here.

- Run: `wikineural_improve_10_roberta`; preflight passed.
- Train SHA-256: `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Exported weight identity SHA-256: `42fe95a77d6cf597fd072083b493283bbd60de2fec058f3b11edba9f54c01b1f`.
- Runtime: Python 3.13.18, torch 2.14.1+cu130, transformers 4.57.6,
  datasets 4.8.5, accelerate 1.16.0, tokenizers 0.22.2, NumPy 2.4.6,
  PEFT 0.22.0 (LoRA disabled).

## Full exact-span validation

| Entity | Control P | RoBERTa P | Control R | RoBERTa R | Control F1 | RoBERTa F1 | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.892119 | 0.904180 | 0.899394 | 0.911829 | 0.895741 | 0.907988 | +1.225 |
| PER | 0.947616 | 0.952888 | 0.937790 | 0.943690 | 0.942677 | 0.948267 | +0.559 |
| LOC | 0.908443 | 0.918429 | 0.927676 | 0.934451 | 0.917959 | 0.926371 | +0.841 |
| ORG | 0.866370 | 0.902439 | 0.886105 | 0.906036 | 0.876126 | 0.904234 | +2.811 |
| MISC | 0.824394 | 0.830081 | 0.826719 | 0.848623 | 0.825555 | 0.839249 | +1.369 |

| Entity F1 | IMPROVE-01 (10k) | Scale (20k) | BERT (10k) | RoBERTa (10k) | vs BERT (pp) |
|---|---:|---:|---:|---:|---:|
| ALL | 0.895741 | 0.903919 | 0.906152 | 0.907988 | +0.184 |
| PER | 0.942677 | 0.946016 | 0.948632 | 0.948267 | -0.037 |
| LOC | 0.917959 | 0.921871 | 0.925019 | 0.926371 | +0.135 |
| ORG | 0.876126 | 0.890173 | 0.903317 | 0.904234 | +0.092 |
| MISC | 0.825555 | 0.841475 | 0.834499 | 0.839249 | +0.475 |

RoBERTa gains 1.225 pp over the equal-data XLM-R reference, 0.184 pp
over BERT, and 0.407 pp over Scale. All four types improve against the
reference, especially ORG (+2.811 pp) and MISC (+1.369 pp).
Compared with BERT, precision rises by 0.463 pp while recall falls by
0.102 pp. MISC F1 rises 0.475 pp. Scale still leads MISC F1 by
0.223 pp, but uses twice the training rows. PER F1 is 0.037 pp
below BERT. These small differences require seed-robustness review.

## Error analysis

| Exact-span counts | Control | Scale | BERT | RoBERTa |
|---|---:|---:|---:|---:|
| True positives | 17,647 | 17,828 | 17,911 | 17,891 |
| False positives | 2,134 | 1,997 | 2,000 | 1,896 |
| False negatives | 1,974 | 1,793 | 1,710 | 1,730 |
| Predicted spans | 19,781 | 19,825 | 19,911 | 19,787 |
| Sentences with entity errors | 1,952 | 1,784 | 1,737 | 1,737 |

Versus BERT, RoBERTa predicts 20 fewer correct entities, incurs 20 more
false negatives and 104 fewer false positives; the F1 advantage is a
precision trade-off. The number of sentences with errors is unchanged.
Unaligned spurious spans decrease from 594 to 508 and wrong-boundary
alignments from 279 to 259. Wrong-type alignments rise from 1,061 to
1,071 and missed spans from 304 to 342. MISC-to-LOC alignments decline
from 165 to 159 (reference: 207). RoBERTa reduces exact FP and FN
versus the original control; it does not dominate BERT on every metric.

## Convergence and resources

Completed 3,753/3,753 steps from step zero; best checkpoint at the final
step. Trainer F1 by epoch: 0.894099, 0.902187, 0.908011. Independent
FP32 F1 is 0.907988 (difference -0.002 pp).

| Measure | IMPROVE-01 | Scale | BERT | RoBERTa |
|---|---:|---:|---:|---:|
| Training rows | 10,000 | 20,000 | 10,000 | 10,000 |
| Parameters | 277,459,977 | 277,459,977 | 107,726,601 | 124,061,961 |
| Trainer runtime (s) | 1,219.3596 | 2,303.8026 | 482.1855 | 475.0521 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 | 496,271,772 |

All RoBERTa parameters are trainable. Weight bytes are 55.29% smaller
than XLM-R and 15.16% larger than BERT. The observed training runtime is
2.57x faster than the same-row control but only about seven seconds
shorter than BERT. These are separate runs, not a controlled speed
benchmark; no inference latency or peak memory measurements are claimed.

## Registered acceptance

| Criterion | Observed | Decision |
|---|---|---|
| Micro F1 gain at least 0.5 pp | +1.225 pp | PASS |
| Per-type F1 drop at most 1 pp | All types improved | PASS |

RoBERTa is the current leading eligible candidate. Preserve RoBERTa,
BERT, Scale and the control model export. Single-seed validation does
not establish statistical superiority or final held-out quality. The
previous BERT decision was valid at the time it was recorded.

## Next step

Run `improve_10_deberta` (microsoft/deberta-v3-base) and then
`improve_10_distilbert` (distilbert-base-cased), independently under
the fixed 10k protocol. Review the relative quality, weight size and
observed training cost before selecting a candidate. No source,
registry, thresholds or notebook changes were made. Test evaluation
remains reserved.
