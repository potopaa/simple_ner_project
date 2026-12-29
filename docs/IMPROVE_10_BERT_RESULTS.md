# IMPROVE-10 BERT: encoder architecture comparison

**Reviewed:** 2026-12-26. **Decision:** eligible for review (2/2 registered
criteria). BERT is the leading eligible candidate as of this experiment.
IMPROVE-01 remains the immutable reference for every registered ablation.
Final model selection is not frozen.

## Hypothesis and protocol

An English-specific pretrained encoder may improve entity recognition on
English WikiNEuRal compared with multilingual XLM-R. The independently
registered `improve_10_bert` profile replaces the pretrained checkpoint
with `bert-base-cased`, without carrying over LoRA, Scale, weighting or
scheduler changes. It uses the fixed 10,000 English training sentences,
three epochs, seed 42, maximum length 256, batch size 8 (evaluation 16),
learning rate 2e-5, linear decay, cross-entropy and FP16 training on Tesla
T4. The full FP32 argmax validation evaluation contains 11,590 sentences
and 19,621 gold spans. Models use their respective tokenizers and
pretraining; this is a comparison of checkpoint families under a fixed
training protocol, not an isolated causal test of architecture or an
architecture-specific hyperparameter search.

## Evidence verification

The uploaded outer and nested ZIP archives passed CRC validation. The
four duplicated JSON reports match byte-for-byte. All ten inner JSON
records are preserved unmodified in [results/improve_10_bert](../results/improve_10_bert/).
Profile and resolved settings match the registry, train and validation
fingerprints match the reference, and candidate and control metrics match
their error analysis reports. The Python source digest matches the
recomputed digest of the archived package. The reported model identity
matches its export manifest; all five attached manifest-covered files
match byte counts and SHA-256 digests. The model weights themselves are
not included, so the actual weight bytes have not been independently
verified here.

- Run: `wikineural_improve_10_bert`, report session
  `20261226T173956755120Z`; preflight passed.
- Train SHA-256: `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Exported weight identity SHA-256: `8cfdaef280751720a880d1747f9f44c6be87b590f2aebb8369a6663fe2ce8cc1`.
- Runtime: Python 3.13.18, torch 2.14.1+cu130, transformers 4.57.6,
  datasets 4.8.5, accelerate 1.16.0, tokenizers 0.22.2, NumPy 2.4.6,
  PEFT 0.22.0 (LoRA disabled).

## Exact-span validation results

| Entity | Control P | BERT P | Control R | BERT R | Control F1 | BERT F1 | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.892119 | 0.899553 | 0.899394 | 0.912848 | 0.895741 | 0.906152 | +1.041 |
| PER | 0.947616 | 0.958235 | 0.937790 | 0.939221 | 0.942677 | 0.948632 | +0.595 |
| LOC | 0.908443 | 0.913187 | 0.927676 | 0.937161 | 0.917959 | 0.925019 | +0.706 |
| ORG | 0.866370 | 0.899492 | 0.886105 | 0.907175 | 0.876126 | 0.903317 | +2.719 |
| MISC | 0.824394 | 0.815828 | 0.826719 | 0.854045 | 0.825555 | 0.834499 | +0.894 |

| Entity F1 | IMPROVE-01 (10k) | Scale (20k) | BERT (10k) | BERT vs Scale (pp) |
|---|---:|---:|---:|---:|
| ALL | 0.895741 | 0.903919 | 0.906152 | +0.223 |
| PER | 0.942677 | 0.946016 | 0.948632 | +0.262 |
| LOC | 0.917959 | 0.921871 | 0.925019 | +0.315 |
| ORG | 0.876126 | 0.890173 | 0.903317 | +1.314 |
| MISC | 0.825555 | 0.841475 | 0.834499 | -0.698 |

BERT gains 1.041 pp over the equal-data XLM-R reference. It also exceeds
Scale by 0.223 pp with half the training rows, although that comparison
does not isolate architecture at equal sample size. BERT improves all
four classes against the reference, most notably ORG (+2.719 pp).
MISC recall increases 2.733 pp while MISC precision decreases 0.857 pp.
Scale remains better for MISC F1 by 0.698 pp.

## Error analysis

| Exact-span counts | Control | Scale | BERT |
|---|---:|---:|---:|
| True positives | 17,647 | 17,828 | 17,911 |
| False positives | 2,134 | 1,997 | 2,000 |
| False negatives | 1,974 | 1,793 | 1,710 |
| Predicted spans | 19,781 | 19,825 | 19,911 |
| Sentences with entity errors | 1,952 | 1,784 | 1,737 |

Compared with IMPROVE-01, BERT finds 264 more correct entities, reduces
false positives by 134, false negatives by 264 and sentences with entity
errors by 215. Wrong-type alignments decrease from 1,242 to 1,061;
wrong-boundary alignments from 294 to 279. Unaligned spurious spans
increase from 533 to 594; missed spans decrease from 373 to 304.
MISC-to-LOC alignments decrease from 207 to 165. Despite improved
aggregate quality, there is still room for MISC precision improvement.

## Convergence and resource use

Training completed all 3,753 steps from step zero; the best checkpoint
was the final step. Trainer validation F1 by epoch: 0.896895, 0.902001,
0.906097. The independent FP32 result is 0.906152 (+0.006 pp).

| Measure | IMPROVE-01 | Scale | BERT |
|---|---:|---:|---:|
| Training rows | 10,000 | 20,000 | 10,000 |
| Parameters | 277,459,977 | 277,459,977 | 107,726,601 |
| Trainer runtime (s) | 1,219.3596 | 2,303.8026 | 482.1855 |
| Weight bytes | 1,109,863,956 | 1,109,863,956 | 430,929,740 |

All BERT parameters are trainable. Weight bytes decline by 61.173%;
observed runtime is 2.529x faster than the equal-row reference. These
are reported runtimes on separate runs, not a dedicated inference or
hardware-controlled speed benchmark. No peak memory or inference
latency result is claimed.

## Registered acceptance

| Criterion | Observed | Decision |
|---|---|---|
| Micro F1 increase at least 0.5 pp | +1.041 pp | PASS |
| Per-type F1 drop at most 1 pp | All types improved | PASS |

BERT is the new leading eligible candidate. Keep both BERT and Scale
weights; do not overwrite the control. Retain the negative LoRA result
and all other archived evidence. This is single-seed validation; selection
remains open until the remaining independent comparisons, robustness
and final freeze. Test evaluation remains reserved.

## Next step

Run `improve_10_roberta` (roberta-base), followed by the registered
DeBERTa and DistilBERT profiles. Each changes only the pretrained
checkpoint from the original 10k-row reference configuration. No runtime
source, notebook, experiment settings or thresholds were modified.
