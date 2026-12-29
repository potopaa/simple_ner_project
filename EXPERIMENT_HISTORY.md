# Experiment history

The experiments below were completed on December 25–27, 2026. These are historical measurements, not new runs with v1.5.0. See the [experiment matrix](docs/EXPERIMENTS.md) and [final results](docs/FINAL_RESULTS.md).

## Baseline results

**Baseline completed on Google Colab GPU (2026-12-25).** XLM-RoBERTa base
was fine-tuned on 3,000 English WikiNEuRal training sentences and evaluated
on the complete English validation and held-out test splits. Full-training-set
fine-tuning has not been performed. The smoke run verified the GPU pipeline
but its four optimizer steps are not a meaningful model-quality experiment.

The baseline achieves **87.42% entity-level micro F1**
on the held-out test set. The GPU FP16 benchmark achieves
**2.61x** the FP32 throughput under the same test
conditions. These are single-run measurements, not guarantees or published
benchmark comparisons.

### Experiment configuration

| Field | Actual baseline run |
|---|---|
| Model checkpoint | `xlm-roberta-base` |
| Dataset / configuration / language | `Babelscape/wikineural` / `default` / `en` |
| Training sentences | 3,000 (seeded subset) |
| Validation sentences | 11,590 (complete split) |
| Test sentences / words | 11,597 / 267,155 (complete split) |
| Epochs / seed / learning rate | 3 / 42 / 2e-05 |
| Maximum window length | 256 |
| Train / evaluation batch sizes | 8 / 16 |
| Training precision / GPU | FP16 / NVIDIA Tesla T4 (14.56 GiB) |
| Completed optimizer steps | 1,125 |
| Training loss / runtime (Trainer) | 0.1047 / 696.82 s |
| Python / PyTorch / CUDA | 3.13.18 / 2.14.1+cu130 / 13.0 |
| Transformers / Datasets / Accelerate | 4.57.6 / 4.8.5 / 1.16.0 |
| Project version | 1.1.0 |

The runtime is Trainer's reported training duration, not total notebook
wall-clock time. This run was not resumed.

### Validation learning curve

| Epoch | Step | Validation loss | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 375 | 0.0699 | 0.8319 | 0.8356 | 0.8337 |
| 2 | 750 | 0.0598 | 0.8600 | 0.8742 | 0.8670 |
| 3 | 1125 | 0.0608 | 0.8693 | 0.8832 | 0.8762 |

The best checkpoint was selected by validation F1 at step 1,125
(epoch 3). Validation F1 improved in each epoch; the test F1 is about 0.20
percentage points below the final validation F1. This is one run and does
not establish robustness across seeds or domains.

### Held-out test metrics

Exact entity type and complete span must match. Precision, recall and F1 are
reported on a 0–1 scale. Overall scores are micro-averaged; support is the
number of gold entities.

| Entity type | Precision | Recall | F1 | Gold support |
|---|---:|---:|---:|---:|
| PER | 0.9244 | 0.9413 | 0.9328 | 5,210 |
| ORG | 0.8521 | 0.8672 | 0.8596 | 3,449 |
| LOC | 0.9196 | 0.8759 | 0.8972 | 5,955 |
| MISC | 0.7730 | 0.8285 | 0.7998 | 5,061 |
| **Overall (micro)** | 0.8691 | 0.8795 | 0.8742 | 19,675 |

PER is the strongest category; MISC has the lowest F1. A detailed
false-positive/false-negative analysis is a next step; aggregate scores alone
do not establish the causes of individual errors.

### Inference performance

FP32 and FP16 used the same exported baseline model, 600 seeded test
sentences (seed 42), batch size 16 and three repeats per mode on the
same Tesla T4 GPU. Times include tokenization, inference and decoding,
exclude model loading and warm-up, and synchronize CUDA.

| Precision | Batch size | Sentences processed | Sentences/s | Batch p50 (ms) | Batch p95 (ms) | Amortized ms/sentence |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 16 | 1,800 | 256.38 | 59.10 | 85.09 | 3.90 |
| FP16 | 16 | 1,800 | 668.66 | 22.97 | 30.43 | 1.50 |

FP16 delivered **2.61x** throughput and
64.2% lower p95 batch
latency than FP32 in this benchmark. These are batch latency and amortized
per-sentence timing measurements, not single-request latency. No comparison
of FP32 versus FP16 prediction quality is implied by the throughput benchmark.

[Machine-readable baseline evidence](results/baseline.json) includes the
exact exported metrics, learning curve, environment and training-data/source
fingerprints; private paths and model weights are excluded. See
[COLAB_RESULTS.md](COLAB_RESULTS.md) for evaluation and benchmark reproduction.
The completed model can be evaluated without retraining.

### Baseline checkpoint recovery (2026-12-25)

The original exported model was unavailable after a Colab reconnection.
The cause of the missing Drive files was not confirmed. Recovery resumed
from the surviving complete checkpoint at optimizer step 375 using the
original v1.1.0 code, dependency versions, data fingerprints and schedule.
Checkpoints during recovery were written locally; the completed model was
reported exported to the separate run `xlmr_wikineural_baseline_recovered_01`.

| Metric (full English validation) | Original | Recovered |
|---|---:|---:|
| Completed optimizer steps | 1,125 | 1,125 |
| Precision | 0.869282 | 0.869282 |
| Recall | 0.883237 | 0.883237 |
| F1 | 0.876204 | 0.876204 |
| Loss | 0.060834 | 0.060834 |

The user-provided recovery report matches all four quality metrics at all
three epochs exactly. The recovery completed 750 additional steps; Trainer
reported 240.09 s for the resumed training session, not the entire original
schedule. This is evidence of successful GPU resumption, not proof of
bitwise-equal weights. Test metrics and benchmark above belong to the
original run; neither was rerun in the recovery report.

See [recovery.json](results/recovery.json) for separate exact evidence. For
the next development step, set the v1.2.0 Colab notebook to `RUN_MODE="analyze"`
and `RUN_NAME="xlmr_wikineural_baseline_recovered_01"`. Analyze the full
validation split without retraining; reserve held-out evaluation for the
frozen comparison.

### Validation diagnostics (DIAG-01, 2026-12-25)

The recovered model was analyzed without further training on the same
11,590 English validation sentences using v1.2.0 FP32 inference on Tesla T4.
The measured exact entity micro F1 is **0.876362** (precision 0.869395,
recall 0.883441). Per-type F1: PER 0.931834; LOC 0.904815; ORG 0.848194;
MISC 0.797492. Of 2,983 nonexact diagnostic alignment events, 1,462
were wrong-type events (49.0%). MISC was the largest contributor to
false positives. These findings motivate a controlled training-volume
experiment; they do not prove a cause or establish an improvement.

See [diagnosis.json](results/diagnosis.json) for actual exact counts and
confusion matrices and [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) for the
interpretation and next experiment proposal. The original test results
remain historical; no held-out test was run during diagnostics.

### Training-volume improvement (IMPROVE-01, 2026-12-25)

Fresh fine-tuning of XLM-RoBERTa base on 10,000 English training sentences
(verified nested subset, seed 42), three epochs, FP16, Tesla T4. Completed
3,753 steps in 1,219.36 s of Trainer-reported time; the best checkpoint
was epoch 3. No held-out test or inference benchmark was run for this
candidate yet.

| Full validation (FP32 exact entity scoring) | DIAG-01 | IMPROVE-01 |
|---|---:|---:|
| Training sentences | 3,000 | 10,000 |
| Micro precision | 0.869395 | 0.892119 |
| Micro recall | 0.883441 | 0.899394 |
| Micro F1 | 0.876362 | 0.895741 |
| PER F1 | 0.931834 | 0.942677 |
| LOC F1 | 0.904815 | 0.917959 |
| ORG F1 | 0.848194 | 0.876126 |
| MISC F1 | 0.797492 | 0.825555 |
| Nonexact diagnostic events | 2,983 | 2,507 |

Micro F1 improved by 1.94 percentage points and all prespecified validation
criteria passed; wrong-type events fell by 15.0%. MISC recall slightly
decreased despite a large precision gain. The candidate is accepted as the
leading validation model. Increased training size also increases computation;
the result is a single-seed experiment, not an equal-compute comparison or a
claim of held-out test improvement.

See [improve_01.json](results/improve_01.json) and
[IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) for exact evidence and limitations.

## CPU qualification update (2026-12-25)

The full Colab CPU test suite, Ruff check and Ruff formatter check passed
after the ten style fixes. The downloaded source fingerprint matches the
CPU receipt. The English data audit matches the IMPROVE-01 reference rows.
See [CPU qualification and audit](docs/CPU_QUALIFICATION_AND_DATA_AUDIT.md)
for actual evidence. The next action is GPU control_check; no new GPU model
quality result is claimed.


## GPU control qualification update (2026-12-25)

The control passed with zero measured metric deviation from IMPROVE-01.
See [GPU control qualification](docs/GPU_CONTROL_QUALIFICATION.md).
This qualified the v1.4.0 evaluator before IMPROVE-02.

## Weighted-loss experiment update (2026-12-25)

IMPROVE-02 completed three epochs on the same 10,000 training sentences
and full validation split. Increasing MISC loss weight to 1.5 improved
MISC recall by 0.759 percentage points and reduced MISC-to-LOC alignments
(207 to 185), but worsened overall quality. Two of six prespecified
criteria passed. IMPROVE-01 remains the leading candidate.

| Full validation (FP32 exact spans) | DIAG-01 | IMPROVE-01 | IMPROVE-02 |
|---|---:|---:|---:|
| Training sentences | 3,000 | 10,000 | 10,000 |
| Micro precision | 0.869395 | 0.892119 | 0.887115 |
| Micro recall | 0.883441 | 0.899394 | 0.897966 |
| Micro F1 | 0.876362 | **0.895741** | 0.892508 |
| MISC F1 | 0.797492 | **0.825555** | 0.821833 |

See [IMPROVE-02 results](docs/IMPROVE_02_RESULTS.md) and
[raw comparison](results/improve_02/comparison.json). This is single-seed
validation evidence, not held-out test or inference benchmark evidence.
The subsequent registered IMPROVE-03 run used the original pretrained
model with the unweighted objective.

## Extended-schedule experiment update (2026-12-25)

IMPROVE-03 completed five epochs with patience two on the same 10,000
training sentences. Early stopping did not trigger. Independent FP32
validation micro F1 was 0.895412, slightly below IMPROVE-01 (0.895741).
MISC and ORG F1 improved, but the overall +0.5 pp goal was not met.
IMPROVE-01 remains the leading candidate.

| Full validation (FP32 exact spans) | IMPROVE-01 | IMPROVE-02 | IMPROVE-03 |
|---|---:|---:|---:|
| Epochs completed | 3 | 3 | 5 |
| Micro precision | 0.892119 | 0.887115 | 0.890716 |
| Micro recall | 0.899394 | 0.897966 | 0.900158 |
| Micro F1 | **0.895741** | 0.892508 | 0.895412 |
| PER F1 | 0.942677 | 0.939388 | 0.939582 |
| LOC F1 | 0.917959 | 0.916834 | 0.916214 |
| ORG F1 | 0.876126 | 0.871324 | 0.879183 |
| MISC F1 | 0.825555 | 0.821833 | 0.827950 |

See [IMPROVE-03 results](docs/IMPROVE_03_RESULTS.md) and
[raw comparison](results/improve_03/comparison.json). The next planned
independent runs are IMPROVE-04 learning-rate alternatives.

## Low learning-rate experiment update (2026-12-25)

Under the fixed three-epoch schedule, lowering LR from 2e-5 to 1e-5
reduced micro F1 from 0.895741 to 0.888596 (-0.715 pp). ORG and MISC
F1 fell by 1.652 and 1.157 pp respectively. Neither registered criterion
passed. Retain IMPROVE-01.

| Full validation (FP32 exact spans) | Reference (2e-5) | Low LR (1e-5) |
|---|---:|---:|
| Micro precision | 0.892119 | 0.883515 |
| Micro recall | 0.899394 | 0.893736 |
| Micro F1 | **0.895741** | 0.888596 |
| PER F1 | 0.942677 | 0.940273 |
| LOC F1 | 0.917959 | 0.914993 |
| ORG F1 | 0.876126 | 0.859605 |
| MISC F1 | 0.825555 | 0.813989 |

See [low learning-rate results](docs/IMPROVE_04_LR_LOW_RESULTS.md).
Next: independent high learning-rate profile (3e-5).

## High learning-rate experiment update (2026-12-25)

Increasing LR from 2e-5 to 3e-5 gave the highest observed validation micro
F1 so far (0.896552, +0.081 pp). MISC F1 rose by 0.627 pp, but the primary
+0.5 pp micro-F1 acceptance threshold was not reached. IMPROVE-01 remains
the formally accepted leading candidate. Retain the high-LR candidate
for comparison.

| Full validation (FP32 exact spans) | 1e-5 | 2e-5 (reference) | 3e-5 |
|---|---:|---:|---:|
| Micro precision | 0.883515 | 0.892119 | 0.892724 |
| Micro recall | 0.893736 | 0.899394 | 0.900413 |
| Micro F1 | 0.888596 | 0.895741 | **0.896552** |
| PER F1 | 0.940273 | 0.942677 | 0.941281 |
| LOC F1 | 0.914993 | 0.917959 | 0.916576 |
| ORG F1 | 0.859605 | 0.876126 | 0.875529 |
| MISC F1 | 0.813989 | 0.825555 | 0.831822 |

See [high learning-rate results](docs/IMPROVE_04_LR_HIGH_RESULTS.md)
and the raw reports. The next independent profile tests linear warmup
ratio 0.1 at the reference LR 2e-5.

## Warmup experiment update (2026-12-25)

A 10% warmup at reference LR 2e-5 and three epochs reduced independent
FP32 micro F1 from 0.895741 to 0.893132 (-0.261 pp). The per-class
regression guard passed, but the primary +0.5 pp gain target failed.
The accepted reference remains IMPROVE-01.

| Full validation (FP32 exact spans) | Reference | Warmup |
|---|---:|---:|
| Micro precision | 0.892119 | 0.888850 |
| Micro recall | 0.899394 | 0.897457 |
| Micro F1 | **0.895741** | 0.893132 |
| PER F1 | 0.942677 | 0.940806 |
| LOC F1 | 0.917959 | 0.913062 |
| ORG F1 | 0.876126 | 0.872707 |
| MISC F1 | 0.825555 | 0.825079 |

See [warmup results](docs/IMPROVE_04_WARMUP_RESULTS.md).
Next: independent cosine scheduler profile at LR 2e-5, without warmup.

## IMPROVE-04 completed (2026-12-25)

Cosine decay at reference LR 2e-5 and without warmup produced independent
FP32 micro F1 0.894928 (-0.081 pp). All four IMPROVE-04 profiles are complete.

| Metric | Reference | Low LR | High LR | Warmup | Cosine |
|---|---:|---:|---:|---:|---:|
| Micro precision | 0.892119 | 0.883515 | 0.892724 | 0.888850 | 0.890256 |
| Micro recall | 0.899394 | 0.893736 | 0.900413 | 0.897457 | 0.899648 |
| Micro F1 | 0.895741 | 0.888596 | 0.896552 | 0.893132 | 0.894928 |
| PER F1 | 0.942677 | 0.940273 | 0.941281 | 0.940806 | 0.943467 |
| LOC F1 | 0.917959 | 0.914993 | 0.916576 | 0.913062 | 0.914400 |
| ORG F1 | 0.876126 | 0.859605 | 0.875529 | 0.872707 | 0.873631 |
| MISC F1 | 0.825555 | 0.813989 | 0.831822 | 0.825079 | 0.827556 |

High LR has the highest measured F1 but none passes the +0.5 pp
acceptance target. IMPROVE-01 remains the accepted leading candidate.
See [cosine results and IMPROVE-04 summary](docs/IMPROVE_04_SCHEDULER_RESULTS.md).
Next: independent IMPROVE-05 focal loss (gamma=2).

## Focal-loss experiment update (2026-12-25)

IMPROVE-05 completed three epochs with focal gamma=2. Independent FP32
micro F1 declined from 0.895741 to 0.892279 (-0.346 pp). MISC and ORG
F1 declined by 0.634 and 0.569 pp respectively. One of two criteria
passed; retain IMPROVE-01.

| Full validation (FP32 exact spans) | Reference | Focal loss |
|---|---:|---:|
| Micro precision | 0.892119 | 0.887310 |
| Micro recall | 0.899394 | 0.897304 |
| Micro F1 | **0.895741** | 0.892279 |
| PER F1 | 0.942677 | 0.941915 |
| LOC F1 | 0.917959 | 0.915023 |
| ORG F1 | 0.876126 | 0.870436 |
| MISC F1 | 0.825555 | 0.819219 |

See [focal-loss results](docs/IMPROVE_05_RESULTS.md).
Next: IMPROVE-06, starting with independent data scaling to 20,000 rows.

## CPU dynamic INT8 experiment update (reviewed 2026-12-26)

IMPROVE-11 INT8 tested a separate dynamically quantized copy of IMPROVE-01
on 600 identical validation sentences. No training was performed.

| Metric (fixed 600-row sample) | FP32 | Dynamic INT8 |
|---|---:|---:|
| Micro precision | 0.892788 | 0.717923 |
| Micro recall | 0.913260 | 0.702891 |
| Micro F1 | 0.902908 | 0.710327 |
| CPU sentences/s | 5.213 | 7.174 |
| Batch P95 latency (ms) | 4432.744 | 3414.533 |

**Rejected:** 1.376x throughput meets the 1.10x target, but the
19.258 pp F1 drop exceeds the 0.5 pp limit. Keep FP32 for CPU
inference. Full-validation quality scores above are not comparable to
this 600-row benchmark. No quantized model size or memory saving was
measured. See [INT8 results](docs/IMPROVE_11_INT8_RESULTS.md).

Next: summarize saved validation experiments on CPU; resume
IMPROVE-06 scaling when GPU access returns.

## Consolidated validation summary and full-pool audit (2026-12-26)

The CPU summary verified eight complete full-validation result records
against their individual reports. No new training or test evaluation
occurred. See [consolidated summary](docs/VALIDATION_SUMMARY_20261226.md).
The leading accepted reference remains IMPROVE-01.

Before further GPU data-centric experiments, run the new CPU-only
`audit_full` action. It audits the entire English training pool and
previews the three registered IMPROVE-06 sampling policies without
changing the training package or requesting held-out test data.
See [full-pool audit instructions](docs/FULL_POOL_AUDIT.md).
Real-data audit completed; see the results below.

## Full training-pool audit results (2026-12-26)

The complete English WikiNEuRal training pool contains 92,720 sentences
and 159,394 entity spans. No exact duplicates, conflicting annotation
groups or exact train/validation overlap were found. There are 3,840
invalid BIO transitions in training across 2,642 rows; 3,832 of those
transitions start MISC spans under the existing evaluator.
See [full audit results and policy decision](docs/FULL_POOL_AUDIT_RESULTS.md).

Next: `improve_06_scale` (20k rows), then `improve_06_sampling`
(10k MISC-aware rows; +48.19% MISC spans). Skip
`improve_06_dedup`: the audited selection is identical to IMPROVE-01.
The registered implementation remains available; no training result
is claimed. No training source, evaluation policy or thresholds changed.

## Data scaling experiment update (2026-12-26)

IMPROVE-06 Scale doubled training data to 20,000 rows and achieved
independent FP32 validation micro F1 **0.903919** versus 0.895741
(+0.818 pp). Both preregistered criteria passed, with improvements
across all four entity types. It is the strongest eligible
candidate so far; IMPROVE-01 remains the fixed experimental control.

| Full validation (FP32) | Reference | Scale |
|---|---:|---:|
| Micro precision | 0.892119 | 0.899269 |
| Micro recall | 0.899394 | 0.908618 |
| Micro F1 | 0.895741 | **0.903919** |
| PER F1 | 0.942677 | 0.946016 |
| LOC F1 | 0.917959 | 0.921871 |
| ORG F1 | 0.876126 | 0.890173 |
| MISC F1 | 0.825555 | 0.841475 |

See [scale results](docs/IMPROVE_06_SCALE_RESULTS.md).
Next: independent 10k MISC-aware sampling; deduplication remains
skipped. No held-out test results are claimed.

## IMPROVE-06 sampling and data-centric family completion (2026-12-26)

MISC-aware sampling increased MISC recall by 3.622 pp, while
precision declined 3.491 pp. Its micro F1 was 0.894417
(-0.132 pp vs IMPROVE-01). It is rejected (1/2 criteria).

| Method | Full validation F1 | Outcome |
|---|---:|---|
| IMPROVE-01 | 0.895741 | Fixed control |
| IMPROVE-06 Scale | **0.903919** | Leading eligible candidate |
| IMPROVE-06 Sampling | 0.894417 | Rejected |
| IMPROVE-06 Dedup | Not trained | Skipped (no-op) |

See [sampling report](docs/IMPROVE_06_SAMPLING_RESULTS.md) and
[scale report](docs/IMPROVE_06_SCALE_RESULTS.md). Next: constrained
BIO and CRF decoding comparisons on the fixed reference encoder.

## Constrained BIO decoding (2026-12-26)

On frozen IMPROVE-01, legal BIO Viterbi decoding increased
full-validation FP32 micro F1 from 0.895741 to 0.898873
(+0.313 pp), mainly through improved precision. It did not
meet the preregistered +0.5 pp gate (1/2 criteria); no
training, latency measurement or held-out evaluation occurred.
Scale remains the leading eligible candidate. See
[IMPROVE-07 results](docs/IMPROVE_07_RESULTS.md).
Next: learn CRF transitions with frozen reference emissions.

## Learned CRF decoding (2026-12-26)

The frozen-emission CRF achieved full-validation FP32 micro F1
0.899256 (+0.351 pp vs argmax; BIO 0.898873). It did not meet
the +0.5 pp primary threshold (1/2 criteria). Precision increased,
recall slightly declined. No encoder retraining or inference
benchmark occurred. The exact CRF state is archived; it is
bound to IMPROVE-01, not Scale. See [CRF results](docs/IMPROVE_08_RESULTS.md).
Scale remains the leading eligible candidate. Next: LoRA.


## Parameter-efficient fine-tuning (2026-12-26)

Rank-8 LoRA on XLM-R query/value projections and a trainable classifier
updated only 301,833 of 277,761,810 parameters (0.109%). Independent
FP32 full-validation F1 collapsed to 0.469245 (−42.650 pp versus
IMPROVE-01), despite the shorter Trainer-reported runtime (269.31 s
versus 1,219.36 s). The merged weight size is unchanged. One of three
criteria passed: reject this configuration, not the method in general.

| Full validation (FP32) | Control | LoRA | Scale |
|---|---:|---:|---:|
| Micro precision | 0.892119 | 0.412255 | 0.899269 |
| Micro recall | 0.899394 | 0.544519 | 0.908618 |
| Micro F1 | 0.895741 | 0.469245 | **0.903919** |
| PER F1 | 0.942677 | 0.706314 | 0.946016 |
| LOC F1 | 0.917959 | 0.440384 | 0.921871 |
| ORG F1 | 0.876126 | 0.230418 | 0.890173 |
| MISC F1 | 0.825555 | 0.347702 | 0.841475 |

See [LoRA results](docs/IMPROVE_09_RESULTS.md) and
[raw comparison](results/improve_09/comparison.json).
Scale remains the leading eligible candidate. Next: independent
English-encoder comparisons beginning with BERT.


## English encoder comparison - BERT (2026-12-26)

The independent bert-base-cased profile achieved FP32 full-validation
micro F1 **0.906152** (+1.041 pp versus IMPROVE-01; +0.223 pp versus
20k-row Scale). Both registered criteria passed. It becomes the leading
eligible candidate, not yet the frozen final model. All entity types
improved against the equal-data reference, especially ORG (+2.719 pp).
Scale still leads MISC F1.

| Full validation (FP32) | IMPROVE-01 | Scale | BERT |
|---|---:|---:|---:|
| Training sentences | 10,000 | 20,000 | 10,000 |
| Micro precision | 0.892119 | 0.899269 | 0.899553 |
| Micro recall | 0.899394 | 0.908618 | 0.912848 |
| Micro F1 | 0.895741 | 0.903919 | **0.906152** |
| PER F1 | 0.942677 | 0.946016 | 0.948632 |
| LOC F1 | 0.917959 | 0.921871 | 0.925019 |
| ORG F1 | 0.876126 | 0.890173 | 0.903317 |
| MISC F1 | 0.825555 | 0.841475 | 0.834499 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 |
| Trainer runtime (s) | 1,219.36 | 2,303.80 | 482.19 |

The BERT export is 61.17% smaller in weight bytes; the observed
training runtime is 2.53x faster than IMPROVE-01. No controlled
inference benchmark is claimed. Models use respective tokenizers and
pretraining. See [BERT results](docs/IMPROVE_10_BERT_RESULTS.md).
Next: independent RoBERTa comparison.


## English encoder comparison - RoBERTa (2026-12-26)

The independently fine-tuned roberta-base profile achieved full FP32
validation F1 **0.907988** (+1.225 pp versus IMPROVE-01 and +0.184 pp
versus BERT). Both registered criteria passed. RoBERTa is the current
leading eligible candidate; BERT is the smaller alternative and Scale
still has the highest MISC F1. The lead over BERT reflects fewer false
positives rather than improved recall.

| Full validation (FP32) | IMPROVE-01 | Scale | BERT | RoBERTa |
|---|---:|---:|---:|---:|
| Training sentences | 10,000 | 20,000 | 10,000 | 10,000 |
| Micro precision | 0.892119 | 0.899269 | 0.899553 | 0.904180 |
| Micro recall | 0.899394 | 0.908618 | 0.912848 | 0.911829 |
| Micro F1 | 0.895741 | 0.903919 | 0.906152 | 0.907988 |
| PER F1 | 0.942677 | 0.946016 | 0.948632 | 0.948267 |
| LOC F1 | 0.917959 | 0.921871 | 0.925019 | 0.926371 |
| ORG F1 | 0.876126 | 0.890173 | 0.903317 | 0.904234 |
| MISC F1 | 0.825555 | 0.841475 | 0.834499 | 0.839249 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 | 496,271,772 |
| Trainer runtime (s) | 1,219.36 | 2,303.80 | 482.19 | 475.05 |

Observed training runtimes are not inference benchmarks. The checkpoint
families use their respective tokenizers and pretraining. See
[RoBERTa results](docs/IMPROVE_10_ROBERTA_RESULTS.md).
Next: independent DeBERTa comparison; final selection remains open.


## English encoder comparison - DeBERTa (2026-12-26)

DeBERTa-v3-base completed all 3,750 scheduled steps and reached
full FP32 validation F1 **0.911593** (+1.585 pp versus IMPROVE-01,
+0.360 pp versus RoBERTa, +0.767 pp versus Scale). Both criteria passed.
DeBERTa is the leading eligible candidate; RoBERTa retains the best
ORG F1 and shorter observed training runtime.

| Full validation (FP32) | Control | Scale | BERT | RoBERTa | DeBERTa |
|---|---:|---:|---:|---:|---:|
| Training sentences | 10,000 | 20,000 | 10,000 | 10,000 | 10,000 |
| Micro precision | 0.892119 | 0.899269 | 0.899553 | 0.904180 | 0.906470 |
| Micro recall | 0.899394 | 0.908618 | 0.912848 | 0.911829 | 0.916773 |
| Micro F1 | 0.895741 | 0.903919 | 0.906152 | 0.907988 | 0.911593 |
| PER F1 | 0.942677 | 0.946016 | 0.948632 | 0.948267 | 0.956701 |
| LOC F1 | 0.917959 | 0.921871 | 0.925019 | 0.926371 | 0.930976 |
| ORG F1 | 0.876126 | 0.890173 | 0.903317 | 0.904234 | 0.899363 |
| MISC F1 | 0.825555 | 0.841475 | 0.834499 | 0.839249 | 0.842766 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 | 496,271,772 | 735,378,268 |
| Trainer runtime (s) | 1,219.36 | 2,303.80 | 482.19 | 475.05 | 967.31 |

A SentencePiece/Protobuf incompatibility was resolved before training.
The tested pair (sentencepiece 0.2.1, protobuf 6.33.6) is now pinned
in package metadata; Python source and registry are unchanged.
See [DeBERTa results and repair](docs/IMPROVE_10_DEBERTA_RESULTS.md).
The training time comparison is not an inference benchmark.
Next: DistilBERT, then review validation candidates before final freeze.


## IMPROVE-10 architecture comparison completed (2026-12-26)

DistilBERT achieved full FP32 validation F1 0.890635 (-0.511 pp
versus IMPROVE-01), failed the primary gate, and passed the
per-class drop guard. It is the smallest and fastest-to-train
architecture in the comparison, but not the selected quality model.
DeBERTa remains the leading eligible candidate; RoBERTa is an
attractive quality/resource alternative.

| Full validation (FP32) | XLM-R | Scale | BERT | RoBERTa | DeBERTa | DistilBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training rows | 10,000 | 20,000 | 10,000 | 10,000 | 10,000 | 10,000 |
| Micro precision | 0.892119 | 0.899269 | 0.899553 | 0.904180 | 0.906470 | 0.883226 |
| Micro recall | 0.899394 | 0.908618 | 0.912848 | 0.911829 | 0.916773 | 0.898170 |
| Micro F1 | 0.895741 | 0.903919 | 0.906152 | 0.907988 | 0.911593 | 0.890635 |
| PER F1 | 0.942677 | 0.946016 | 0.948632 | 0.948267 | 0.956701 | 0.939224 |
| LOC F1 | 0.917959 | 0.921871 | 0.925019 | 0.926371 | 0.930976 | 0.913243 |
| ORG F1 | 0.876126 | 0.890173 | 0.903317 | 0.904234 | 0.899363 | 0.866836 |
| MISC F1 | 0.825555 | 0.841475 | 0.834499 | 0.839249 | 0.842766 | 0.820850 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 | 496,271,772 | 735,378,268 | 260,803,668 |
| Trainer runtime (s) | 1,219.36 | 2,303.80 | 482.19 | 475.05 | 967.31 | 277.89 |

See [completed architecture comparison](docs/IMPROVE_10_DISTILBERT_RESULTS.md).
The optional follow-up profile, improve_10_deberta_scale, tests
20k rows on DeBERTa; it is not yet measured. Original profiles,
Python source, evaluation and held-out policy remain unchanged.


## DeBERTa scaling follow-up (2026-12-27)

The optional 20k DeBERTa run completed all 7,500 steps and obtained
the highest measured FP32 validation F1, **0.915831**. It passed
the original control criteria but gained only 0.424 pp over 10k
DeBERTa, below the additional predeclared 0.5 pp gate. Therefore
retain **DeBERTa 10k (0.911593)** for robustness and eventual freeze.
The 20k result remains preserved and fully reported.

| Full validation (FP32) | Control | XLM-R Scale | DeBERTa 10k | DeBERTa 20k |
|---|---:|---:|---:|---:|
| Train sentences | 10,000 | 20,000 | 10,000 | 20,000 |
| Micro precision | 0.892119 | 0.899269 | 0.906470 | 0.911967 |
| Micro recall | 0.899394 | 0.908618 | 0.916773 | 0.919729 |
| Micro F1 | 0.895741 | 0.903919 | 0.911593 | 0.915831 |
| PER F1 | 0.942677 | 0.946016 | 0.956701 | 0.955530 |
| LOC F1 | 0.917959 | 0.921871 | 0.930976 | 0.930397 |
| ORG F1 | 0.876126 | 0.890173 | 0.899363 | 0.905112 |
| MISC F1 | 0.825555 | 0.841475 | 0.842766 | 0.857235 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 735,378,268 | 735,378,268 |
| Trainer runtime (s) | 1,219.36 | 2,303.80 | 967.31 | 1,401.88 |

See [scaling results and acceptance decision](docs/DEBERTA_SCALE_RESULTS.md).
This is single-seed validation, not final test evidence. Next:
IMPROVE-11 GPU FP16 benchmark on IMPROVE-01, then DeBERTa 10k
additional seed runs. No further fine-tuning exploration is planned.

## IMPROVE-11 inference optimization completed (2026-12-27)

On the frozen IMPROVE-01 XLM-R model, CUDA mixed FP16 achieved
3.009x throughput on Tesla T4 with identical FP32/FP16 predictions
and zero F1 degradation on the same 600-row validation sample
(1,003 entity spans). Both registered criteria passed. CPU dynamic
INT8 had previously failed the quality guard on this same sample.

| Mode | Subset F1 | Sentences/s | Speedup vs same-device FP32 | Decision |
|---|---:|---:|---:|---|
| CPU FP32 | 0.902908 | 5.213 | 1.000x | Reference |
| CPU dynamic INT8 | 0.710327 | 7.174 | 1.376x | Rejected |
| GPU FP32 | 0.902908 | 293.724 | 1.000x | Reference |
| GPU mixed FP16 | 0.902908 | 883.830 | 3.009x | Accepted |

See [GPU results](docs/IMPROVE_11_RESULTS.md) and
[CPU INT8 results](docs/IMPROVE_11_INT8_RESULTS.md).
These are inference measurements on XLM-R, not the selected
DeBERTa model or the full-validation training ranking. The FP16
runtime does not require another trained or serialized model.
Next: DeBERTa 10k seeds 43 and 44, validation summary, model
freeze and held-out evaluation.

## DeBERTa 10k robustness - first repeat (2026-12-27)

Seed 43 completed 3,750 steps on the identical ordered training
and validation rows. Independent FP32 micro F1 was 0.910905
(-0.069 pp vs seed 42, +1.516 pp vs IMPROVE-01).
Both control gates passed.

| Seed | Micro precision | Micro recall | Micro F1 |
|---|---:|---:|---:|
| 42 | 0.906470 | 0.916773 | 0.911593 |
| 43 | 0.905311 | 0.916569 | 0.910905 |

Preliminary two-seed mean: 0.911249. The original seed-42
export remains the selected candidate. See
[robustness results](docs/ROBUSTNESS_SEED43_RESULTS.md).
Seed 44 remains pending before final three-seed statistics and
held-out evaluation.

## Robustness and validation synthesis completed (2026-12-27)

DeBERTa 10k seeds 42, 43 and 44 completed independently on the
same ordered train/validation rows. All passed the two registered
control gates. Mean full FP32 validation micro F1:
**0.910722 ± 0.000975** (sample SD; n=3).
Observed range 0.909668–0.911593. The original seed-42
export remains selected pending freeze. The highest observed
20k DeBERTa result remains disclosed but is not adopted because
of its predeclared marginal-gain gate.

See [robustness and consolidated validation](docs/ROBUSTNESS_RESULTS.md)
and [machine-readable summary](results/summary_20261227.json).
All exploratory runs completed or were explicitly skipped; summary
was generated locally using the existing project workflow and
archived reports, not a live Drive scan. Next: review actual Drive
freeze and run the fixed three-model test comparison, without further
tuning. Historical original baseline test metrics were recorded
before the ablation study; stage selection used validation.
