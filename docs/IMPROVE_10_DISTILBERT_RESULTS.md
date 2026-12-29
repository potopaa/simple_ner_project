# IMPROVE-10 DistilBERT and completed architecture comparison

**Reviewed:** 2026-12-26. **Decision:** reject DistilBERT for the
original quality objective (1/2 registered criteria passed). It
remains a compact efficiency alternative, not the selected model.
DeBERTa is the leading eligible quality candidate.

## Hypothesis and protocol

The independent `improve_10_distilbert` profile replaces the
pretrained checkpoint with `distilbert-base-cased`. Its 10,000
English WikiNEuRal training rows match IMPROVE-01; three epochs,
seed 42, max length 256, batch size 8 (eval 16), LR 2e-5, linear
decay, ordinary cross-entropy, FP16 training on Tesla T4.
Independent FP32 argmax evaluation is on the fixed 11,590
validation sentences (19,621 gold spans).

## Evidence verification

Both archive layers passed CRC; four duplicated outer JSON reports
match their inner copies byte-for-byte. Ten original JSON files are
preserved in [results/improve_10_distilbert](../results/improve_10_distilbert/).
Profile and resolved settings, ordered train and validation
fingerprints, archived source digest, reference and candidate
metric consistency, and reported model/manifest identity were
verified. All five attached manifest-covered files match recorded
sizes and hashes. Actual exported weight bytes are not attached
and were not independently rehashed.

- Run: `wikineural_improve_10_distilbert`, report session
  `20261226T184646695923Z`; preflight passed.
- Train SHA-256: `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Reported weight SHA-256: `dc742f1f6515d99f286f2445dd3814d8361fa54e1ee19c69c0ffbbc40218d4aa`.
- Runtime: Python 3.13.18, torch 2.14.1+cu130, transformers 4.57.6,
  datasets 4.8.5, accelerate 1.16.0, tokenizers 0.22.2,
  NumPy 2.4.6, PEFT 0.22.0 (LoRA disabled).

## Exact-span quality

| Entity | Control P | DistilBERT P | Control R | DistilBERT R | Control F1 | DistilBERT F1 | Delta F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.892119 | 0.883226 | 0.899394 | 0.898170 | 0.895741 | 0.890635 | -0.511 |
| PER | 0.947616 | 0.937801 | 0.937790 | 0.940651 | 0.942677 | 0.939224 | -0.345 |
| LOC | 0.908443 | 0.898934 | 0.927676 | 0.928015 | 0.917959 | 0.913243 | -0.472 |
| ORG | 0.866370 | 0.857183 | 0.886105 | 0.876708 | 0.876126 | 0.866836 | -0.929 |
| MISC | 0.824394 | 0.816971 | 0.826719 | 0.824767 | 0.825555 | 0.820850 | -0.470 |

DistilBERT drops 0.511 pp in overall F1 relative to the fixed control
and 2.096 pp versus DeBERTa. All entity-type F1 scores decrease against
IMPROVE-01, most notably ORG (-0.929 pp), but no type exceeds the
one-point drop guard. Precision loss is the primary driver.

| Exact-span count | Control | DistilBERT |
|---|---:|---:|
| True positives | 17,647 | 17,623 |
| False positives | 2,134 | 2,330 |
| False negatives | 1,974 | 1,998 |
| Predicted spans | 19,781 | 19,953 |
| Sentences with entity errors | 1,952 | 1,989 |

Wrong-type alignments decrease from 1,242 to 1,179; wrong-boundary
alignments rise from 294 to 362 and unaligned spurious spans rise
from 533 to 703. MISC-to-LOC alignments decrease from 207 to 196.
Training completed all 3,753 steps; best checkpoint at final step.
Trainer F1 by epoch: 0.881646, 0.886628, 0.890635.
Independent FP32 F1 matches the final Trainer F1.

| Registered criterion | Outcome |
|---|---|
| Micro F1 gain >= 0.5 pp | FAIL (-0.511 pp) |
| Per-type F1 drop <= 1 pp | PASS |

## Completed architecture family comparison

| Full FP32 validation | XLM-R | Scale | BERT | RoBERTa | DeBERTa | DistilBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train rows | 10,000 | 20,000 | 10,000 | 10,000 | 10,000 | 10,000 |
| Micro precision | 0.892119 | 0.899269 | 0.899553 | 0.904180 | 0.906470 | 0.883226 |
| Micro recall | 0.899394 | 0.908618 | 0.912848 | 0.911829 | 0.916773 | 0.898170 |
| Micro F1 | 0.895741 | 0.903919 | 0.906152 | 0.907988 | 0.911593 | 0.890635 |
| PER F1 | 0.942677 | 0.946016 | 0.948632 | 0.948267 | 0.956701 | 0.939224 |
| LOC F1 | 0.917959 | 0.921871 | 0.925019 | 0.926371 | 0.930976 | 0.913243 |
| ORG F1 | 0.876126 | 0.890173 | 0.903317 | 0.904234 | 0.899363 | 0.866836 |
| MISC F1 | 0.825555 | 0.841475 | 0.834499 | 0.839249 | 0.842766 | 0.820850 |
| Parameters | 277,459,977 | 277,459,977 | 107,726,601 | 124,061,961 | 183,838,473 | 65,197,833 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 | 496,271,772 | 735,378,268 | 260,803,668 |
| Trainer runtime (s) | 1,219.3596 | 2,303.8026 | 482.1855 | 475.0521 | 967.3086 | 277.8855 |
| Status | Fixed control | Eligible | Eligible | Eligible | Leading eligible | Rejected |

DistilBERT has all parameters trainable, the smallest exported
weight file and shortest observed full-fine-tuning runtime among
the compared architectures. Its file is 76.50% smaller than
XLM-R's and observed runtime about 4.39x shorter. It is not
a quality winner, and no dedicated inference latency or peak
memory result is claimed. BERT and RoBERTa offer useful
quality/resource alternatives. DeBERTa leads validation F1,
LOC, PER and MISC; RoBERTa leads ORG. These are checkpoint-family
comparisons including different pretraining and tokenizers,
not an isolated architecture test; results are single-seed and
not proof of statistical superiority.

See [BERT](IMPROVE_10_BERT_RESULTS.md),
[RoBERTa](IMPROVE_10_ROBERTA_RESULTS.md) and
[DeBERTa](IMPROVE_10_DEBERTA_RESULTS.md) for original decisions.

## Optional post-comparison scaling

The new profile `improve_10_deberta_scale` is added before its own
execution as a separate optional follow-up, motivated by the
completed validation ranking and prior XLM-R scaling gain.
It starts from the pretrained microsoft/deberta-v3-base (not trained
10k weights), holds the original DeBERTa schedule fixed and doubles
the raw training rows to 20,000. Check that the selected rows match
the previously audited IMPROVE-06 Scale identity:
`078e2c3ddfe10c89aa5cfa4570b1a05d7e68e443a00fc39810618ca9e1fcbf62`. Validation stays unchanged.

The unchanged runner automatically evaluates the original two gates
against immutable IMPROVE-01. For this post-comparison question,
additionally review the measured result against the 10k DeBERTa
record *before adoption*: micro F1 gain >= 0.005 (target F1 >=
0.9165925503610793), and no class F1 decline > 0.01. These additional
gates are documented before the run and are manual review criteria,
not automatically enforced by the unchanged Python runner.
If failed, retain the 10k DeBERTa candidate. No result is claimed
for the optional profile. If GPU budget is unavailable, omit it
and proceed with the existing candidate.

Next: the registered IMPROVE-11 FP16 inference comparison is on
IMPROVE-01, not the latest winner. Multi-seed robustness should
repeat the selected training profile with seeds 43 and 44 and fixed
membership. Freeze the selected artifact only after validation
review; final held-out evaluation and matching benchmarks remain
pending. No Python package source or existing registered profiles
were changed.
