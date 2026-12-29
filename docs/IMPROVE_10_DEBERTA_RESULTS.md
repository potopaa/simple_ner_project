# IMPROVE-10 DeBERTa: encoder architecture comparison

**Reviewed:** 2026-12-26. **Decision:** eligible for review (2/2
registered criteria). DeBERTa is the highest measured eligible
validation candidate. RoBERTa is a smaller, faster-to-train alternative.
The final selection is not frozen; IMPROVE-01 remains the fixed control.

## Hypothesis and protocol

The independent `improve_10_deberta` profile changes the pretrained
checkpoint to `microsoft/deberta-v3-base`. Training uses 10,000 fixed
English WikiNEuRal rows, three epochs, seed 42, maximum length 256,
train batch size 8, eval batch size 16, learning rate 2e-5, linear
decay, ordinary cross-entropy and FP16 on Tesla T4. No prior
experiment's changes are carried over. Full FP32 argmax validation
uses 11,590 sentences and 19,621 gold spans. Families differ in
pretraining and tokenizer as well as model architecture; the common
schedule is not a family-specific optimized schedule.

## Tokenizer compatibility incident

The first attempt stopped before training during conversion of the
DeBERTa SentencePiece vocabulary to a fast tokenizer. The imported
SentencePiece generated protobuf code required runtime 7.36.1, while
the host installed protobuf 6.33.6 and project allowed protobuf <7.
All 61 offline unit tests in the submitted failure log passed; this
real-model tokenizer initialization was not covered.

The user installed `sentencepiece==0.2.1` in the existing isolated
Colab venv-base via pip --python, --no-deps and --only-binary=:all:,
then successfully imported sentencepiece_model_pb2 (exit code 0).
No Torch, dataset, hyperparameter, registry or Python package source
change was made. The successful rerun used MODE=new. The original
JSON reports omit SentencePiece and protobuf from the dependency
receipt, so the repair versions are documented from the conversation
and prior failure log, not independently present in the run JSON.

The cumulative repository now pins sentencepiece==0.2.1 and
protobuf==6.33.6 in pyproject.toml for future installs. This is a
packaging-only change, not a new measured experiment; the source
fingerprint of src/simple_ner remains unchanged. The successful Colab
rerun is evidence for the environment repair, not a fresh-install or
cross-platform qualification of the updated package metadata.
A full offline suite and tokenizer smoke probe should be repeated
after a fresh installation before final publication.

## Evidence verification

Both ZIP layers passed CRC validation. All four outer JSON reports
match their inner copies byte-for-byte. The ten raw inner records are
preserved unmodified in [results/improve_10_deberta](../results/improve_10_deberta/).
The registry profile and resolved settings match; train and validation
data fingerprints, source fingerprint, reference metrics and candidate
metrics agree with previous verified records and current error
analysis. The reported weight identity matches the export manifest.
All five attached manifest-covered files match lengths and SHA-256
digests. Actual weight bytes are not included and were not rehashed.

- Run: `wikineural_improve_10_deberta`; report session
  `20261226T183158436675Z`; preflight passed.
- Train SHA-256: `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Python source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Exported weight SHA-256 (reported): `3369bf0a7547dd43887bc05e9fe62c1c51af1827cd93b9cc2269bc54efac3a39`.
- Recorded runtime: Python 3.13.18, torch 2.14.1+cu130,
  transformers 4.57.6, datasets 4.8.5, accelerate 1.16.0,
  tokenizers 0.22.2, NumPy 2.4.6, PEFT 0.22.0 (LoRA disabled).

## Full exact-span validation

| Entity | Control P | DeBERTa P | Control R | DeBERTa R | Control F1 | DeBERTa F1 | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.892119 | 0.906470 | 0.899394 | 0.916773 | 0.895741 | 0.911593 | +1.585 |
| PER | 0.947616 | 0.957557 | 0.937790 | 0.955846 | 0.942677 | 0.956701 | +1.402 |
| LOC | 0.908443 | 0.929875 | 0.927676 | 0.932080 | 0.917959 | 0.930976 | +1.302 |
| ORG | 0.866370 | 0.894174 | 0.886105 | 0.904613 | 0.876126 | 0.899363 | +2.324 |
| MISC | 0.824394 | 0.827104 | 0.826719 | 0.859033 | 0.825555 | 0.842766 | +1.721 |

| Entity F1 | Control (10k) | Scale (20k) | BERT (10k) | RoBERTa (10k) | DeBERTa (10k) | vs RoBERTa (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ALL | 0.895741 | 0.903919 | 0.906152 | 0.907988 | 0.911593 | +0.360 |
| PER | 0.942677 | 0.946016 | 0.948632 | 0.948267 | 0.956701 | +0.843 |
| LOC | 0.917959 | 0.921871 | 0.925019 | 0.926371 | 0.930976 | +0.461 |
| ORG | 0.876126 | 0.890173 | 0.903317 | 0.904234 | 0.899363 | -0.487 |
| MISC | 0.825555 | 0.841475 | 0.834499 | 0.839249 | 0.842766 | +0.352 |

DeBERTa gains 1.585 pp over IMPROVE-01, 0.767 pp over Scale,
0.544 pp over BERT and 0.360 pp over RoBERTa. All four classes
improve against the control. DeBERTa also exceeds the 20k Scale
MISC F1 by 0.129 pp. RoBERTa retains the best ORG F1 (0.904234),
0.487 pp above DeBERTa. This single-seed ranking is not a statistical
significance claim.

## Error analysis

| Exact-span counts | Control | Scale | BERT | RoBERTa | DeBERTa |
|---|---:|---:|---:|---:|---:|
| True positives | 17,647 | 17,828 | 17,911 | 17,891 | 17,988 |
| False positives | 2,134 | 1,997 | 2,000 | 1,896 | 1,856 |
| False negatives | 1,974 | 1,793 | 1,710 | 1,730 | 1,633 |
| Predicted spans | 19,781 | 19,825 | 19,911 | 19,787 | 19,844 |
| Sentences with entity errors | 1,952 | 1,784 | 1,737 | 1,737 | 1,680 |

DeBERTa increases exact true positives by 341 and decreases exact
false positives by 278 and false negatives by 341 versus control.
Compared with RoBERTa it finds 97 more exact entities, produces
40 fewer false positives and has 57 fewer error-containing sentences.
Wrong-type alignments drop from 1,071 to 1,026, wrong-boundary
alignments from 259 to 246, and missed spans from 342 to 301.
Unaligned spurious spans increase from 508 to 524.
MISC-to-LOC alignments fall from 159 to 140 (control 207).
ORG remains weaker than BERT/RoBERTa and will be a target for review.

## Convergence and resource use

Training completed all 3,750/3,750 scheduled steps from step zero,
three epochs; the final checkpoint was best. Other 10k profiles used
3,753 steps. Identical raw row fingerprints and different tokenizer
families are consistent with different overflow-window counts; the
exact window counts were not included in the report. This is not an
interrupted run. Trainer F1 by epoch: 0.897920, 0.907888, 0.911616;
independent FP32 evaluation: 0.911593 (-0.002 pp).

| Measure | Control | Scale | BERT | RoBERTa | DeBERTa |
|---|---:|---:|---:|---:|---:|
| Training rows | 10,000 | 20,000 | 10,000 | 10,000 | 10,000 |
| Parameters | 277,459,977 | 277,459,977 | 107,726,601 | 124,061,961 | 183,838,473 |
| Trainer runtime (s) | 1,219.3596 | 2,303.8026 | 482.1855 | 475.0521 | 967.3086 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 | 496,271,772 | 735,378,268 |

DeBERTa has all parameters trainable. The training runtime is about
2.04x RoBERTa's and 0.79x the XLM-R reference's. The weight file
is 33.74% smaller than XLM-R's and 48.18% larger than RoBERTa's.
These are separate observed runs, not a controlled speed benchmark.
No dedicated inference latency or peak memory result is claimed.

## Registered acceptance

| Criterion | Observed | Decision |
|---|---|---|
| Micro F1 gain at least 0.5 pp | +1.585 pp | PASS |
| Per-type F1 drop at most 1 pp | All types improved | PASS |

Preserve DeBERTa, RoBERTa, BERT, Scale and IMPROVE-01 weights and
receipts. Run the remaining independent `improve_10_distilbert`
profile next. The test split and additional-seed robustness remain
pending. No registered settings or thresholds changed.
