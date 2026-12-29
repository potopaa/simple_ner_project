# Model improvement plan and experiment log

> Historical experiment plan. The study is complete; see [experiment decisions](docs/EXPERIMENTS.md) and [final results](docs/FINAL_RESULTS.md).

## Study design

The training profiles are stored in [the experiment registry](configs/experiments.json).
The study used fixed data splits and a reference model. Each experiment had
a decision rule before training. The final decisions are in
[the experiment matrix](docs/EXPERIMENTS.md). Older planning notes below
describe the status at the time of each experiment. Do not overwrite
existing run directories or change the final test policy.

## Objective

Improve English WikiNEuRal entity extraction while preserving reproducibility
and practical inference performance on a Colab GPU. The existing saved baseline
is immutable; each training experiment must use a new run directory. The
validation split is the development set. Use the held-out test split only for
a final, frozen comparison of selected models, not to choose hyperparameters.

## Stage 0 - 1: pipeline and baseline (completed, 2026-12-25)

| Stage | Evidence | Outcome |
|---|---|---|
| GPU smoke | 32 training sentences, one epoch, four optimizer steps | End-to-end pipeline works; smoke F1 is not a quality estimate |
| Baseline | 3,000 seeded training sentences, three epochs, 1,125 steps | Complete English validation F1 0.8762; held-out micro F1 0.8742 |
| Performance | Tesla T4, FP32/FP16, same 600 sentences, batch size 16, three repeats | 256.38 / 668.66 sentences/s; 2.61x throughput |

Full configuration and exact metrics: [baseline results](EXPERIMENT_HISTORY.md#baseline-results)
and [baseline.json](results/baseline.json). These results were produced by
Simple NER v1.1.0; v1.2.0 adds diagnostics without changing the model,
tokenizer, training algorithm or evaluation metric.

| Test entity type | F1 | Initial observation (not a diagnosed cause) |
|---|---:|---|
| PER | 0.9328 | Strongest baseline category |
| LOC | 0.8972 | Recall lower than precision |
| ORG | 0.8596 | Both precision and recall leave room for improvement |
| MISC | 0.7998 | Lowest F1; investigate label confusion, missing and spurious spans |

The test scores describe the frozen baseline, not the development target.
Do not inspect held-out test examples to choose changes.

## Stage 1R: baseline recovery (completed, 2026-12-25)

After reconnection, the original final model was missing from Drive; later
checkpoints were incomplete. The cause is unknown. Recovery verified and
copied checkpoint-375 to local disk, rebased only copied metadata, and resumed
using the exact original v1.1.0 package, dependency versions, data fingerprints
and 1,125-step schedule. The user-provided report records completion at step
1,125 and export to the separate recovered run
`xlmr_wikineural_baseline_recovered_01`. Do not overwrite either run.

| Evidence | Outcome |
|---|---|
| Start / end step | 375 / 1,125; 750 additional steps |
| Best step | 1,125 (epoch 3) |
| Validation precision / recall / F1 | 0.869282 / 0.883237 / 0.876204 |
| Validation loss | 0.060834 |
| Original vs. recovered quality metrics | Exact equality at all three epochs |
| Test and benchmark of recovered model | Not rerun |
| Bitwise equality of original and recovered weights | Not established |

See [recovery.json](results/recovery.json). The original scores remain
historical evidence; the recovered model becomes the model available for
development. Verify that the exported model remains available on Drive before
analysis. Keep original and recovered test results separate.

## Stage 2: validation error analysis (completed, 2026-12-25)

Run the new command on the exported recovered baseline model, without retraining:

```bash
simple-ner analyze-errors \
  --model artifacts/xlmr_wikineural_baseline_recovered_01/model \
  --device cuda --split validation --limit 0 \
  --batch-size 16 --seed 42 --max-examples 5
```

In Colab use the companion notebook's `PROFILE="baseline"`,
`RUN_MODE="analyze"`, and `RUN_NAME="xlmr_wikineural_baseline_recovered_01"`. This mode skips
training, held-out evaluation and benchmarking. It exports
`Simple_NER_Colab_Error_Analysis_*.zip` under the run's `reports` directory.
The full validation dataset fingerprint is checked against the training
manifest before comparisons. The report includes:

- Exact entity TP/FP/FN counts and precision/recall/F1, overall and by type.
- Wrong type (same span), wrong boundaries (same type), both wrong, missed
  and spurious spans; plus exact matches.
- A gold-by-predicted span alignment matrix including NONE for unmatched
  spans, and a separate word-level BIO confusion matrix.
- A bounded set of illustrative examples per error category and focal type,
  with original words, BIO tags and inclusive word offsets.
- Split, sampling parameters, device, precision, source fingerprint and
  ordered dataset fingerprint. Inference uses FP32, as ordinary evaluation.
  The diagnostic validation F1 is a fresh comparable development baseline;
  do not assume bitwise equality with Trainer validation under mixed precision.

Diagnostic alignment is one-to-one: exact spans first, same-boundary
type mismatches next, then greedy overlapping pairs ranked by intersection
over union, intersection size, same type and stable positions. Residual gold
spans are missed; residual predicted spans are spurious. A split or merged
entity can therefore produce a paired boundary error plus unmatched errors.
These categories do not alter exact metrics. The alignment matrix diagonal
can include boundary errors; it is not an exact-match TP table. FP and FN count
a wrong paired span on both sides. The word-level BIO matrix includes O and
is not the entity F1 metric.

Examples are deterministic first cases in selected row order, not
representative estimates. Review actual examples and annotation ambiguity.
Use `--max-examples 0` to omit dataset text; do not commit raw dataset
examples without checking redistribution rights.

### DIAG-01: measured FP32 development baseline

The user-provided diagnostic report covers the complete English validation
split (11,590 sentences, 267,839 words), on the recovered model using v1.2.0
and Tesla T4. The ordered validation fingerprint and installed Python source
fingerprint match the expected data and code.

| Entity | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| PER | 0.930175 | 0.933500 | 0.931834 | 5,222 | 392 | 372 |
| LOC | 0.913802 | 0.896003 | 0.904815 | 5,290 | 499 | 614 |
| ORG | 0.840604 | 0.855923 | 0.848194 | 3,006 | 570 | 506 |
| MISC | 0.769510 | 0.827586 | 0.797492 | 3,816 | 1,143 | 795 |
| Overall | 0.869395 | 0.883441 | 0.876362 | 17,334 | 2,604 | 2,287 |

| Diagnostic category | Count | Share of nonexact events |
|---|---:|---:|
| Wrong type | 1,462 | 49.0% |
| Spurious | 696 | 23.3% |
| Missed | 379 | 12.7% |
| Wrong boundary | 356 | 11.9% |
| Wrong boundary and type | 90 | 3.0% |

There are 2,983 nonexact alignment events (rounded shares), not the sum of
FP and FN. A wrong paired span contributes both FP and FN but one event.
2,287 sentences (19.7%) contain entity errors.

| Question | Finding |
|---|---|
| Which category dominates? | Wrong type; 1,462 events. Type-related errors including combined cases: 1,552 (52.0%). |
| Which pairs are confused? | Alignment matrix off-diagonals include LOC to MISC (226), ORG to MISC (199), PER to MISC (178), MISC to ORG (153), MISC to LOC (146). These include combined errors. |
| Boundary behavior | Examples include shortened multiword names, extended titles and nearby entity fragments. Boundary-only errors are not the dominant category. |
| Missed and spurious entities | MISC accounts for 199/379 misses and 375/696 spurious spans, and 43.9% of all FPs. |
| Annotation ambiguity | Bounded examples suggest ambiguity around place/person names, titles, acronyms and organizations; some reference annotations appear counterintuitive in context. No estimate of label noise is justified from first-case examples. |

The diagnosed FP32 micro F1 of 0.8763618898354356 becomes the development
comparison baseline. The small difference from FP16 Trainer validation is
not an improvement claim. Exact summary results and matrices are in
[diagnosis.json](results/diagnosis.json); no raw dataset sentences are stored
in the repository. Held-out test was not used for this diagnosis.

### IMPROVE-01: increase training coverage (completed, 2026-12-25)

Hypothesis: more examples may improve contextual category discrimination
and reduce false positives for MISC and ORG. The diagnostic data establish
the error pattern, not that limited training coverage caused it. Inspect
training-label counts for the original and expanded seeded subsets before
training. Start with a 10,000-sentence subset (subject to available Colab
resources and approval), seed 42, the same XLM-R initialization, 3 epochs,
learning rate, batch sizes, max length and precision. Use a unique run name
and the same full English validation split. A larger subset also increases
optimizer steps and compute at a fixed number of epochs; it is a practical
data-volume experiment, not an equal-compute causal comparison.
Do not introduce class weighting, architecture changes or label edits in
the same experiment. Use the same FP32 diagnostic pipeline for comparison.
Reserve held-out test and benchmark for the frozen evaluation. Plan local
checkpoints and verified export before another training run: the previous
Drive incident means direct multi-checkpoint persistence is risky.

Target validation F1 >= 0.8813618898354356 (baseline + 0.005), reduction
in wrong-type events, improved MISC F1 and no other category F1 loss above
0.01 without justification.

#### Measured results

The actual run completed 3,753 / 3,753 optimizer steps in three epochs on
Tesla T4. The original 3,000-row prefix and validation split match their
recorded fingerprints. The training module is byte-identical between
v1.1.0 and v1.2.0. Local checkpoints and the verified final export to
xlmr_wikineural_improve_01 were reported with a SHA-256 file manifest.

| Training quantity | BASELINE-01 | IMPROVE-01 |
|---|---:|---:|
| Training sentences | 3,000 | 10,000 |
| Training words | 70,944 | 237,292 |
| B-PER tags | 1,377 | 4,315 |
| B-LOC tags | 1,834 | 6,063 |
| B-ORG tags | 734 | 2,661 |
| B-MISC tags | 1,149 | 3,815 |
| Optimizer steps | 1,125 | 3,753 |
| Trainer-reported run time (s) | 696.82 | 1,219.36 |

Training duration is not a controlled speed comparison: hardware model is the
same but workload and checkpoint storage changed. Counts are BIO begin tags,
not distinct entity names or annotation-quality estimates.

| Epoch | Trainer validation F1 | Trainer validation loss |
|---:|---:|---:|
| 1 | 0.877113 | 0.051970 |
| 2 | 0.888564 | 0.049349 |
| 3 | 0.895713 | 0.049717 |

Best checkpoint: step 3,753 (epoch 3). Comparable FP32 diagnostics:

| Entity | Baseline F1 | Candidate F1 | Delta (percentage points) |
|---|---:|---:|---:|
| PER | 0.931834 | 0.942677 | +1.0843 |
| LOC | 0.904815 | 0.917959 | +1.3144 |
| ORG | 0.848194 | 0.876126 | +2.7932 |
| MISC | 0.797492 | 0.825555 | +2.8063 |
| Overall (micro) | 0.876362 | 0.895741 | +1.9379 |

| Diagnostic event | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| Wrong type | 1,462 | 1,242 | -220 |
| Spurious | 696 | 533 | -163 |
| Missed | 379 | 373 | -6 |
| Wrong boundary | 356 | 294 | -62 |
| Wrong type and boundary | 90 | 65 | -25 |
| Total nonexact | 2,983 | 2,507 | -476 |

All four prespecified criteria pass. Overall exact TP/FP/FN changes from
17,334/2,604/2,287 to 17,647/2,134/1,974. Sentences with errors decrease
from 2,287 to 1,952. MISC improves mainly through precision (0.769510 to
0.824394); recall slightly decreases (0.827586 to 0.826719). Its FP count
falls from 1,143 to 812, but FN increases from 795 to 799. MISC spurious
events fall from 375 to 261; misses stay at 199 to 200. Gold MISC to
predicted LOC alignments grow from 146 to 207 (includes combined errors).
MISC accounts for about 22.6% of training begin tags in both subsets; simple
category rarity is not confirmed as the cause.

**Decision:** accept IMPROVE-01 as the leading validation candidate.
Recommend freezing for final evaluation if the portfolio objective is
satisfied. If a further experiment is chosen, investigate the residual MISC
recall and type confusion on validation and training data before changing
sampling or loss. At the time of that decision no further training had started. Do not
select further changes based on held-out test results. Single-seed gains do
not establish statistical robustness or generalization to new domains.

Exact evidence: [improve_01.json](results/improve_01.json).

## Stage 3: controlled improvement experiments (IMPROVE-01 complete)

### IMPROVE-02: training-only MISC loss weighting (completed; rejected)

IMPROVE-01 is the reference, with the full 10,000-sentence training data
and FP32 validation micro F1 0.895741. MISC precision improved substantially,
but MISC recall changed from 0.827586 to 0.826719; MISC-to-LOC alignments
rose from 146 to 207. The hypothesis is that a modest larger loss contribution
from supervised MISC labels will encourage their detection. This is not
a claim of class-frequency imbalance or proven annotation correctness.

Use exactly the IMPROVE-01 ordered training and validation rows, original
XLM-R base initialization, seed 42, FP16, Tesla T4, 3 epochs,
batch sizes 8/16, max length 256, LR 2e-5, the original optimizer schedule,
and 3,753 optimizer steps. The only intended training change is the weight
of 1.5 for both B-MISC and I-MISC; other weights remain 1.0. A weighted
mean cross-entropy normalized over valid gold-class weights is applied only
in training. Validation loss, prediction, metrics and best-checkpoint
selection remain unchanged. No class-aware sampling, postprocessing,
extra training data or held-out test evaluation is included.

| Prespecified criterion vs IMPROVE-01 | Acceptance target |
|---|---:|
| MISC recall | >= 0.8367187161 (+1 percentage point) |
| MISC precision | >= 0.8143944637 (drop at most 1 point) |
| MISC F1 | >= 0.8255549540 |
| Gold MISC to predicted LOC alignments (including combined errors) | < 207 |
| Validation micro F1 | >= 0.9007413329 (+0.5 point) |
| PER, LOC, ORG F1 | No decrease over 0.01 per type |

All criteria must pass to accept IMPROVE-02 as the new leading candidate.
If not, record all observed results and retain IMPROVE-01 as the leading
candidate; a targeted recall gain alone does not warrant declaring overall
success. Thresholds are engineering objectives, not significance tests.

The new project revision 1.3.0 adds an opt-in objective. The notebook
requires real weighted-loss, gradient, standard evaluation-loss and tiny
checkpoint/resume tests in Colab before the expensive CUDA launch. It
checks actual row fingerprints, source/dependency identities and completed
step count; copies only the final model to a new Drive directory and records
the immutable settings. See results/improve_02_plan.json for exact thresholds.
The original thresholds remain frozen. See the completed result below.



Choose **one** primary change at a time based on Stage 2. Keep the same
validation data, seed, metric implementation and comparable device/precision.
Use a different run name for each experiment.

| Hypothesis after validation diagnosis | Candidate change | Measure |
|---|---|---|
| Many missed entities; training coverage is insufficient | Increase training subset to e.g. 10,000 while preserving other hyperparameters | Validation micro F1, per-type recall, missed counts |
| MISC/ORG type confusions dominate and inspected labels are sound | Examine training-label distribution; consider an entity-aware sampling strategy | Per-type F1, wrong-type counts; do not degrade other types |
| Boundary errors dominate | Inspect BIO boundaries, subtoken/overflow and tokenization evidence first; change alignment/postprocessing only if justified | Boundary and combined errors; exact span F1 |
| Training/validation curves indicate underfitting or overfitting | Change epochs or learning rate in separate experiments | Validation learning curve, best F1 and validation loss |
| Model quality is adequate but inference is slow | Compare FP32 vs FP16 prediction parity and quality on the same rows; then benchmark | Exact entity agreement, F1 delta, latency and throughput |

No model modification or additional training is authorized simply because a
category has a low F1. The candidates above are hypotheses, not recommendations
to apply all at once.

### Proposed decision thresholds (review before the next run)

- Primary: improve validation micro F1 by at least 0.005 (0.5 percentage
  points) relative to a freshly measured comparable baseline.
- Secondary: target a measurable reduction in the selected error category and
  an improvement in its focal-type F1; avoid a drop exceeding 0.01 (1 point)
  for any other entity type unless explicitly justified.
- If comparing speed, use the same GPU model, precision, input sample, batch
  size and repeat count; flag more than 10% throughput regression for review.
- A single-seed comparison is exploratory. Repeat promising runs with
  additional fixed seeds before claiming robustness. Record training cost and
  storage/time constraints even if the quality improves.

Thresholds are engineering targets, not statistical significance claims.
The user can revise them before running a candidate; do not revise them
after viewing results to make an experiment appear successful.

## Stage 4: freeze and final evaluation (planned)

Select the candidate using validation metrics and error analysis, freeze its
configuration, then evaluate on the complete held-out test split **once for
the final comparison** against the recovered baseline, evaluating both
frozen exported models under the same conditions. Report actual
results, even when the candidate is worse. Run the comparable GPU benchmark
and disclose limits: hardware, seeds, dataset domain, and whether training
used a subset or the full training split.

## Experiment log

| ID | Project revision | Change | Validation micro F1 | Test micro F1 | Status |
|---|---|---|---:|---:|---|
| SMOKE-01 | 1.1.0 | 32 rows; technical pipeline verification | 0.0000 (16 rows) | 0.0000 (32 rows) | Complete; not comparable for quality |
| BASELINE-01 | 1.1.0 | 3,000 rows; 3 epochs | 0.8762 | 0.8742 | Complete |
| RECOVERY-01 | 1.1.0 | Resume original schedule from checkpoint-375 | 0.8762 | Not rerun | Complete; separate exported model reported |
| DIAG-01 | 1.2.0 | Analyze RECOVERY-01 on full validation; no training | 0.876362 (FP32) | Reserved | Complete |
| IMPROVE-01 | 1.2.0 | Expand seeded training subset to 10,000; otherwise same settings | 0.895741 (FP32) | Reserved | Complete; criteria passed |
| IMPROVE-02 | 1.4.0 | Same 10,000 rows; train-only MISC weight 1.5 | 0.892508 | Reserved | Complete; rejected (2/6 criteria) |
| IMPROVE-03 | 1.4.0 | Five-epoch schedule, patience two | 0.895412 | Reserved | Complete; not accepted (1/2 criteria) |
| IMPROVE-04 LR low | 1.4.0 | 1e-5 learning rate, 3 epochs | 0.888596 | Reserved | Complete; not accepted (0/2 criteria) |
| IMPROVE-04 LR high | 1.4.0 | 3e-5 learning rate, 3 epochs | 0.896552 | Reserved | Complete; highest measured F1, not accepted (1/2 criteria) |
| IMPROVE-04 warmup | 1.4.0 | 10% warmup at LR 2e-5 | 0.893132 | Reserved | Complete; not accepted (1/2 criteria) |
| IMPROVE-04 scheduler | 1.4.0 | Cosine decay at LR 2e-5 | 0.894928 | Reserved | Complete; not accepted (1/2 criteria) |
| IMPROVE-05 | 1.4.0 | Focal loss, gamma=2 | 0.892279 | Reserved | Complete; not accepted (1/2 criteria) |

For each future experiment record the hypothesis, single change, exact
training configuration, split fingerprints, metric table, error counts,
benchmark conditions, decision and next step. Keep completed model directories
and original evidence separate. Do not overwrite a completed run.

## Compatibility

Completed v1.1.0 exported models are supported for evaluation and diagnostics
using v1.2.0 (unchanged label mapping and saved-model loader). Strict checkpoint
resumption uses the exact original package source and dependency versions.
Resume an interrupted v1.1.0 run with the v1.1.0 repository; do not replace it
with v1.2.0 mid-training. For v1.2.0 runs use the same v1.2.0 source.


## CPU and data qualification update — 2026-12-25

CPU CHECK and DATA QUALITY AUDIT completed. See
[qualification and audit](docs/CPU_QUALIFICATION_AND_DATA_AUDIT.md).
No exact duplicate rows or conflicting annotation groups were present in
the audited 10,000 training and 11,590 validation sentences. No exact token
sequence overlap was found between them; both fingerprints match the
IMPROVE-01 reference. Invalid BIO transitions: 405 train and 439 validation.
No gold labels or registered experiment settings were modified. The next
step is GPU control_check followed by the pending IMPROVE-02 if parity
passes. Review full training-pool duplicates before running IMPROVE-06
deduplication.


## GPU control update — 2026-12-25

Control passed with maximum absolute metric difference 0.0 (tolerance
0.0001), matching data, weights, source and alignment counts. The
[control evidence](docs/GPU_CONTROL_QUALIFICATION.md) qualifies the current
evaluation implementation. Proceed to the unchanged registered
IMPROVE-02 experiment.

## IMPROVE-02 result — 2026-12-25

Completed 3,753/3,753 steps on Tesla T4, with matching ordered train and
validation fingerprints and qualified package source. Validation micro F1
fell from 0.895741 to 0.892508, MISC precision fell from 0.824394 to
0.809724, and MISC recall rose from 0.826719 to 0.834309. MISC-to-LOC
alignments fell from 207 to 185. The precision penalty and insufficient
recall gain prevent acceptance; only two of six criteria passed.

Retain IMPROVE-01. The full [result and limitations](docs/IMPROVE_02_RESULTS.md)
and [raw comparison](results/improve_02/comparison.json) are preserved.
The next planned experiment is IMPROVE-03 (five epochs, patience two,
unweighted loss), relative to IMPROVE-01, not cumulative with IMPROVE-02.
No Python source, configuration, or preregistered criterion has changed.

## IMPROVE-03 result — 2026-12-25

The five-epoch schedule completed 6,255/6,255 steps from step zero.
Validation F1 increased throughout training, so early stopping did not
trigger. Independent FP32 micro F1 was 0.895412 (-0.033 pp relative to
IMPROVE-01). MISC F1 improved by 0.240 pp and ORG F1 by 0.306 pp, but
the overall acceptance criterion was not met. Retain IMPROVE-01.
The [full result](docs/IMPROVE_03_RESULTS.md) and all raw reports are archived.

Next: IMPROVE-04 learning-rate alternatives (1e-5 and 3e-5 in separate,
independent three-epoch runs). Do not incorporate weighted loss or the
five-epoch schedule as cumulative changes. No registered settings or
acceptance thresholds have been altered.

## IMPROVE-04 low-LR result — 2026-12-25

The 1e-5 profile completed 3,753 steps on the fixed training and validation
rows. Micro F1 was 0.888596 (-0.715 pp). ORG and MISC exceeded the
one-point F1 regression limit. Both criteria failed. Retain IMPROVE-01.
[Details and limitations](docs/IMPROVE_04_LR_LOW_RESULTS.md) are recorded
along with raw reports. Run the independent 3e-5 profile next.
No source, registered settings or acceptance thresholds changed.

## IMPROVE-04 high-LR result — 2026-12-25

The 3e-5 run completed 3,753 steps. Validation micro F1 improved by
0.081 pp to 0.896552 and MISC F1 by 0.627 pp, but the required
+0.5 pp micro F1 improvement was not reached. Retain IMPROVE-01 under
the registered rule; the high-LR profile has the highest observed F1
so far. Archive its [result](docs/IMPROVE_04_LR_HIGH_RESULTS.md) and raw
reports. Next run the independent 10% warmup profile at LR 2e-5.

## IMPROVE-04 warmup result — 2026-12-25

The 10% warmup profile completed all 3,753 steps. Micro F1 was
0.893132 (-0.261 pp). The per-type guard passed; primary gain criterion
failed. Retain IMPROVE-01. [Results and limitations](docs/IMPROVE_04_WARMUP_RESULTS.md)
are documented with raw reports. Next test the independent cosine scheduler
at reference LR 2e-5 without warmup.

## IMPROVE-04 completion — 2026-12-25

Cosine completed all 3,753 steps, with 0.894928 micro F1 (-0.081 pp).
None of the four hyperparameter alternatives passed both criteria.
High LR 3e-5 achieved the highest observed F1, 0.896552, while
IMPROVE-01 remains the formally accepted reference. See
[the full comparison and results](docs/IMPROVE_04_SCHEDULER_RESULTS.md).
Proceed to independent IMPROVE-05 focal loss at gamma=2; no changes
to registered settings or acceptance thresholds.

## IMPROVE-05 completion — 2026-12-25

Focal loss completed all 3,753 steps. Independent validation micro F1
was 0.892279 (-0.346 pp). No per-type F1 improved. The primary acceptance
criterion failed; retain IMPROVE-01. [Detailed results and limitations](docs/IMPROVE_05_RESULTS.md)
and raw reports are archived.

Review the earlier data audit before IMPROVE-06. Start with
improve_06_scale (20,000 ordered training rows), followed by the
independent entity-aware sampling and deduplication alternatives.
Assess full training-pool duplication before the deduplication run.
No source, registered settings or acceptance thresholds changed.

## IMPROVE-11 CPU INT8 completion — reviewed 2026-12-26

Executed ahead of the remaining GPU experiments while the Colab GPU
quota was unavailable. No training was performed or registered
settings modified. The reference weights and data identities match.

| Optimization (600 validation rows) | FP32 | INT8 | Outcome |
|---|---:|---:|---|
| Micro F1 | 0.902908 | 0.710327 | Fail: -19.258 pp |
| CPU sentences/s | 5.213221 | 7.173888 | Pass: 1.376x |

**Complete; not accepted (1/2 criteria).** Keep IMPROVE-01.
See [INT8 result and limitations](docs/IMPROVE_11_INT8_RESULTS.md).
This separate subset evaluation must not enter the full-validation
ablation ranking. GPU IMPROVE-11 FP32/FP16 remains pending.

Before GPU training resumes: generate a CPU summary of saved reports;
audit the full training pool before deciding whether deduplication
is informative. Resume at `improve_06_scale` when GPU is available.

## Consolidated CPU summary — 2026-12-26

All eight expected full-validation records are present and verified
against individual archived reports. High LR remains the highest
observed F1 but does not meet acceptance criteria. Keep IMPROVE-01.
See [summary](docs/VALIDATION_SUMMARY_20261226.md).
The new [full-pool audit](docs/FULL_POOL_AUDIT.md) is the next CPU
action (pending measurement). It previews all three registered
IMPROVE-06 policies; no training or threshold changes are made.

## Full-pool audit decision — 2026-12-26

The full 92,720-row English train-pool audit and registered previews
completed. No exact duplicates or exact validation overlap were found.
The dedup preview equals the 10k reference digest and statistics:
**IMPROVE-06 Dedup: SKIPPED / no-op**, not a failed or measured
training run. Keep the profile for reproducibility. Prioritize
`improve_06_scale`, then `improve_06_sampling` when GPU access returns.
MISC accounts for 3,832 of 3,840 invalid train BIO transitions:
training-only normalization is a possible future hypothesis, not
a registered/scheduled experiment. Gold labels and thresholds remain
unchanged. [Full evidence and decision](docs/FULL_POOL_AUDIT_RESULTS.md).

## IMPROVE-06 Scale completion — 2026-12-26

The independent 20k scaling experiment completed at 7,503 steps.
FP32 full-validation F1 improved by 0.818 pp to 0.903919, and all
types improved. **Both criteria passed; eligible for review.**
This is the strongest eligible candidate so far; preserve the
model export. IMPROVE-01 remains immutable for every registered
ablation. Run `improve_06_sampling` next at 10k rows; do not
initialize from the scaled weights. Dedup remains skipped.
Test and seed robustness remain pending.
See [verified report](docs/IMPROVE_06_SCALE_RESULTS.md).

## IMPROVE-06 family completed — 2026-12-26

Sampling improved MISC recall but reduced MISC precision and overall
F1. It failed the primary gate (0.894417; -0.132 pp). The data-centric
stage concludes with Scale eligible, Sampling rejected and Dedup
skipped. Retain Scale (0.903919) as leading candidate and IMPROVE-01
as fixed control. See [sampling report](docs/IMPROVE_06_SAMPLING_RESULTS.md).
Proceed to registered `improve_07`: constrained BIO inference on
IMPROVE-01. All acceptance thresholds and held-out policy unchanged.

## IMPROVE-07 completion — 2026-12-26

Constrained BIO decoding improved F1 by 0.313 pp on fixed
IMPROVE-01, but did not meet the primary threshold. Keep
implementation as an engineering alternative; no new weights
or latency claim. Scale remains leading. Next: `improve_08`,
frozen-emission CRF transition fitting. See
[IMPROVE-07 results](docs/IMPROVE_07_RESULTS.md).

## IMPROVE-08 completion — 2026-12-26

Frozen-emission CRF fit completed; both encoder and data
identities verified. F1 0.899256 (+0.351 pp); one of two criteria
passed, no adoption under original gate. Keep CRF as a research
artifact bound to IMPROVE-01 and Scale as the leading eligible
candidate. Proceed to IMPROVE-09 LoRA under its registered
quality/efficiency criteria. See [CRF results](docs/IMPROVE_08_RESULTS.md).


## IMPROVE-09 completion — 2026-12-26

LoRA completed 3,753 steps and exported merged standalone weights.
Only 0.109% of parameters were trainable; FP32 validation F1 was
0.469245 (−42.650 pp). One of three registered criteria passed.
Reject the measured configuration and keep Scale (0.903919) as the
leading eligible candidate. The result is a quality/efficiency trade-off,
not evidence that all LoRA configurations fail. No acceptance criteria
were changed. See [LoRA results](docs/IMPROVE_09_RESULTS.md).

Next: IMPROVE-10 independent architecture comparisons using the original
10k-row control schedule. Run BERT, RoBERTa, DeBERTa and DistilBERT in
registered order. Do not carry over LoRA or Scale settings. No held-out
evaluation or additional LoRA tuning is planned at this stage.


## IMPROVE-10 BERT completion — 2026-12-26

BERT completed 3,753 steps on the fixed 10k-row training sample. FP32
validation F1 0.906152 (+1.041 pp relative to IMPROVE-01) and all four
classes improved. Both registered criteria passed. BERT exceeds Scale
by 0.223 pp and has fewer parameters and smaller exported weights.
BERT is the leading eligible candidate, with Scale retained for review.
See [BERT results](docs/IMPROVE_10_BERT_RESULTS.md).

Keep the fixed IMPROVE-01 comparison reference and proceed with
`improve_10_roberta`, then DeBERTa and DistilBERT. These are independent
checkpoint-family comparisons under the same 10k training protocol;
do not change the learning rate or data size. The held-out split and
seed robustness remain pending.


## IMPROVE-10 RoBERTa completion — 2026-12-26

RoBERTa completed all 3,753 steps on the fixed 10k-row sample.
Full FP32 validation F1 0.907988 (+1.225 pp versus IMPROVE-01,
+0.184 pp versus BERT); both criteria passed. RoBERTa is the leading
eligible candidate. BERT remains a smaller alternative and Scale
retains better MISC F1. Do not infer statistical significance from
one seed. See [RoBERTa results](docs/IMPROVE_10_ROBERTA_RESULTS.md).

Next: independently run `improve_10_deberta` and `improve_10_distilbert`.
Keep the fixed control and all original settings. The full test split
and seed robustness remain pending.


## IMPROVE-10 DeBERTa completion — 2026-12-26

DeBERTa completed three epochs (3,750/3,750 steps) and achieved
FP32 validation F1 0.911593 (+1.585 pp versus the immutable
IMPROVE-01 reference). Both gates passed. It is the leading eligible
candidate by F1, not yet the frozen model. RoBERTa remains an attractive
quality/resource alternative; preserve both along with BERT and Scale.
The dependency compatibility incident and confirmed venv repair are
documented in [DeBERTa results](docs/IMPROVE_10_DEBERTA_RESULTS.md).
Package metadata now pins the tested SentencePiece/Protobuf pair;
the Python source, registry and thresholds are unchanged.

Next: independently run `improve_10_distilbert` under the identical
raw 10k-row protocol. Do not carry over changes from earlier runs.
Held-out test and multi-seed robustness remain pending.


## IMPROVE-10 completed — 2026-12-26

All four English encoder comparisons completed. BERT, RoBERTa and
DeBERTa passed both gates; DistilBERT (0.890635) passed only the
per-type guard. DeBERTa (0.911593) leads quality; DistilBERT has the
smallest weight file. See [complete comparison](docs/IMPROVE_10_DISTILBERT_RESULTS.md).

An optional new DeBERTa 20k scaling profile is registered before
execution, based on validation (not test). Adopt only if the original
control gates pass AND F1 gains at least 0.5 pp versus 10k DeBERTa
with no class decline greater than 1 pp. The latter two are manual
review criteria, documented before training. Keep all prior profiles
unchanged. If GPU budget is tight, skip this optional stage. Next
complete the registered IMPROVE-11 parity/benchmark and seed
robustness on the selected training profile, then freeze and evaluate.


## Optional DeBERTa scaling completed — 2026-12-27

The 20k profile has the highest measured F1 (0.915831), with
+0.424 pp versus DeBERTa 10k and both control-based gates passing.
The additional predeclared +0.5 pp marginal-gain gate failed
(1/2 scaling-specific gates passed). Retain DeBERTa 10k for the
robustness/freeze stage; preserve the 20k result without altering
thresholds. See [full results](docs/DEBERTA_SCALE_RESULTS.md).
Fine-tuning exploration is complete. Next run improve_11, then
seeds 43/44 on improve_10_deberta (not scale), summarize, freeze,
and final held-out test/benchmark. Test remains reserved.

## IMPROVE-11 GPU FP16 completion — 2026-12-27

The registered optimization passed both gates: zero F1 delta
(0.902908 in both modes), 100% sentence- and word-tag agreement,
and 3.009x throughput (293.724 to 883.830 sentences/s) on Tesla T4.
The sample and reference identities match the earlier CPU INT8
benchmark, which remains rejected. Accept FP16 for the measured
XLM-R reference configuration; no new weights or evidence of
DeBERTa precision parity is claimed. See
[results](docs/IMPROVE_11_RESULTS.md).
All registered exploratory optimization/fine-tuning stages are
complete or explicitly skipped. Next: robustness of DeBERTa 10k
with seeds 43/44, keeping training sample seed 42 and the seed-42
export for eventual freeze; then summarize, freeze and held-out
test/benchmark. No threshold or source changes.

## Robustness seed 43 completed — 2026-12-27

DeBERTa 10k independently completed three epochs with seed 43 and
sample seed 42. Fixed train and validation identities match.
Full FP32 validation F1 0.910905 (-0.069 pp vs seed 42;
+1.516 pp vs IMPROVE-01); both original gates passed.
Preserve the original seed-42 model for eventual freeze and
the independent repeat for reproducibility. No settings or gates
changed. See [seed 43 results](docs/ROBUSTNESS_SEED43_RESULTS.md).
Next: seed 44, then three-seed descriptive statistics, summary,
freeze and held-out evaluation.

## Robustness and validation synthesis complete — 2026-12-27

Seed 44 finished 3,750/3,750 steps and passed both reference gates
(F1 0.909668). Seeds 42/43/44 mean
0.910722, sample SD 0.000975; fixed 10k data
and source identity confirmed. Original DeBERTa seed 42 remains the
pre-test choice. The existing CPU summary function was run against
all 19 archived comparison reports plus the reference (20 rows).
See [final validation synthesis](docs/ROBUSTNESS_RESULTS.md).
No further training or threshold changes. Next: generate and
review the actual unapproved Drive freeze for recovered baseline,
IMPROVE-01 and selected DeBERTa; approve explicitly, then run
the one frozen held-out comparison with inference benchmarks.
No post-test model tuning.

## Final Model Freeze and test evaluation completed — 2026-12-27

The reviewed freeze was explicitly approved and the final three-model
comparison completed on Tesla T4 with matching model identities,
source and expected environment. Full test FP32 micro F1:
recovered baseline 0.874248, IMPROVE-01 0.892930,
selected DeBERTa 0.910828. The selected model improves all
four types and is slower than XLM-R in the measured inference
benchmark, despite a smaller weight file. Its mixed FP16
throughput speedup is 2.133x; FP16 quality parity not measured.
[Final results](docs/FINAL_RESULTS.md), [approved freeze](results/final/freeze.json),
and [model card](MODEL_CARD.md) archive the outcome.
No further training, seed selection, or threshold changes based
on the test results. The original baseline test was historical;
later selection was validation-based. Next: clean release
notebooks, source/CI review and repository preparation.
