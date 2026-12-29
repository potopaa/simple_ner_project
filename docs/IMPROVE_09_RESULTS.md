# IMPROVE-09: parameter-efficient fine-tuning (LoRA)

**Reviewed:** 2026-12-26. **Decision:** reject (one of three registered
criteria passed). Retain IMPROVE-01 as the immutable experimental control;
IMPROVE-06 Scale remains the leading eligible candidate.

## Hypothesis and protocol

Rank-8 LoRA may preserve full-fine-tuning quality while reducing trainable
parameters. The registered profile starts independently from
`xlm-roberta-base`; it is not a continuation of the trained control or
Scale. LoRA alpha=16, dropout=0, attention query/value projections,
classifier trainable, no adapter bias. The other settings are unchanged:
10,000 English WikiNEuRal training sentences, three epochs, seed 42,
maximum length 256, batch size 8 (evaluation 16), linear decay, learning
rate 2e-5, cross-entropy, FP16 training, Tesla T4. Standalone merged export
is produced after training. Independent exact-span validation uses FP32
and argmax on all 11,590 sentences (19,621 gold spans).

## Evidence verification

The supplied outer and nested ZIP archives passed CRC checks. All four
duplicated JSON reports match byte-for-byte. The ten nested JSON records
are saved unmodified in [results/improve_09](../results/improve_09/).
The profile and resolved settings agree with the registered configuration;
the train and validation fingerprints match IMPROVE-01. Control and
candidate comparisons match the archived control and candidate error
analysis, respectively. The reported source digest equals the recomputed
source digest of the project, and the model identity matches the export
manifest. All five attached manifest-covered files match reported lengths
and SHA-256 digests. The model weights themselves are not in the report
archive, so their actual bytes were not independently rehashed here.

- Run: `xlmr_wikineural_improve_09`, report session
  `20261226T170204498051Z`; preflight passed.
- Train SHA-256: `04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`.
- Validation SHA-256: `14cbfe40afcfb0f3562f0c282f37e60242e533fb1198bf4d51aca2c566e699f9`.
- Source SHA-256: `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Exported weight identity SHA-256: `7bf29436b4b410ea31cb4bcf79a953349d2ab507e7079b2246833802cf21c57b`.
- Runtime: Python 3.13.18, torch 2.14.1+cu130, transformers 4.57.6,
  datasets 4.8.5, accelerate 1.16.0, tokenizers 0.22.2, NumPy 2.4.6,
  PEFT 0.22.0.

## Full validation quality

| Entity | Control P | LoRA P | Control R | LoRA R | Control F1 | LoRA F1 | F1 delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.892119 | 0.412255 | 0.899394 | 0.544519 | 0.895741 | 0.469245 | -42.650 |
| PER | 0.947616 | 0.637410 | 0.937790 | 0.791920 | 0.942677 | 0.706314 | -23.636 |
| LOC | 0.908443 | 0.322098 | 0.927676 | 0.695969 | 0.917959 | 0.440384 | -47.757 |
| ORG | 0.866370 | 0.283868 | 0.886105 | 0.193907 | 0.876126 | 0.230418 | -64.571 |
| MISC | 0.824394 | 0.384252 | 0.826719 | 0.317502 | 0.825555 | 0.347702 | -47.785 |

The leading eligible Scale candidate has F1 0.903919. The LoRA run is
not competitive with either the fixed control or Scale on quality.

| Exact-span errors | Control | LoRA |
|---|---:|---:|
| True positives | 17,647 | 10,684 |
| False positives | 2,134 | 15,232 |
| False negatives | 1,974 | 8,937 |
| Predicted spans | 19,781 | 25,916 |
| Sentences with entity errors | 1,952 | 7,025 |
| Wrong type (aligned) | 1,242 | 3,829 |
| Wrong boundary (aligned) | 294 | 3,605 |
| Wrong boundary and type | 65 | 1,011 |
| Missed (unaligned) | 373 | 492 |
| Spurious (unaligned) | 533 | 6,787 |

LOC has 8,648 false positives (3,989 unaligned spurious LOC spans);
MISC-to-LOC and ORG-to-LOC alignments are 1,608 and 1,331 respectively
(including wrong-boundary alignments). ORG recall falls to 0.193907.
All four entity types deteriorate substantially. These aggregate findings
do not establish the cause of poor quality.

## Convergence and efficiency

Training completed 3,753/3,753 steps from step zero. Every scheduled
epoch completed; the best trainer checkpoint is the final step.

| Epoch | Trainer F1 (FP16) | Eval loss |
|---|---:|---:|
| 1 | 0.004205 | 0.300792 |
| 2 | 0.225133 | 0.245122 |
| 3 | 0.468974 | 0.186605 |

Independent FP32 F1 (0.469245) closely agrees with the trainer final F1
(0.468974; +0.027 pp). This is not a dedicated adapter-versus-merged
numerical parity test.

| Efficiency metric | Value |
|---|---:|
| Total pre-optimization parameters | 277,761,810 |
| Trainable parameters | 301,833 |
| Trainable fraction | 0.108666% |
| Trainer-reported runtime | 269.3142 s (4.49 min) |
| Control Trainer-reported runtime | 1,219.3596 s (20.32 min) |
| Observed control/LoRA runtime ratio | 4.528x |
| Merged model weight bytes | 1,109,863,956 |
| Control weight bytes | 1,109,863,956 |

The observed training runtime is about 4.53x faster than the prior
same-size control run, not a controlled throughput benchmark. Peak GPU
memory, inference latency and adapter-only storage were not measured.
Merged standalone weight size is identical to the control, so there is
no measured reduction in deployed weight size.

## Acceptance decisions

| Registered criterion | Observed | Decision |
|---|---|---|
| Micro F1 drop at most 1 pp | -42.650 pp | FAIL |
| Per-type F1 drop at most 1 pp | All four exceed 1 pp | FAIL |
| Trainable fraction at most 10% | 0.108666% | PASS |

The result rejects this particular rank, target-module and learning-rate
schedule, not LoRA as a method. F1 was still rising after three epochs,
consistent with insufficient adaptation under the fixed full-fine-tuning
schedule. Possible future experiments include an adapter-specific higher
learning rate, longer schedule, broader projections and ranks 16/32.
These are untested hypotheses; none is added to the current registry or
claimed to improve quality. A pre/post-merge parity test and explicit
trainable-gradient checks would further isolate potential implementation
issues before any follow-up. Preserve the negative result and do not
retune against the held-out split.

## Next step

Run IMPROVE-10 architecture comparisons independently, starting with
`improve_10_bert` (bert-base-cased), then the registered RoBERTa, DeBERTa
and DistilBERT profiles. Compare under the common 10k-row training
protocol, not architecture-specific optimized settings. No runtime code,
profile, thresholds or notebook changes are required. Held-out test
evaluation and multi-seed robustness remain pending.
