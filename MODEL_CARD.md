# Model card - Simple NER (DeBERTa-v3-base, English)

## Model details

- Task: token classification / named entity recognition (PER,
  LOC, ORG, MISC) with BIO tagging.
- Base checkpoint: `microsoft/deberta-v3-base`.
- Selected run: `wikineural_improve_10_deberta` (seed 42).
- Full fine-tuning: 183,838,473 trainable parameters.
- Model weights: 735,378,268 bytes (safetensors),
  reported SHA-256 `3369bf0a7547dd43887bc05e9fe62c1c51af1827cd93b9cc2269bc54efac3a39`.
- Software used for the measured training: Simple NER v1.4.0, source SHA-256
  `63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
- Model selection: validation only for the later study; frozen
  seed-42 10k model selected before final test. The larger 20k
  candidate failed the separate predeclared marginal-gain gate.

## Intended use

Extract the four supported entity categories from English text,
returning word-level tags and typed character-offset spans.
Designed for research, learning, reproducible experiments and
human-reviewed document processing. Not a validated high-stakes,
multilingual or production decision system. The model cannot
guarantee accurate entity boundaries, types or completeness.

## Training and evaluation data

English splits of `Babelscape/wikineural`: 10,000 deterministic
training sentences (seed 42), 11,590 validation sentences,
11,597 final test sentences. The full training pool contained
92,720 rows. The audit found no exact train/validation overlap
in the audited token sequences but found malformed BIO labels
(mainly MISC). This does not rule out near duplicates, broader
data leakage or noisy gold labels. No automatic relabeling was
used for the selected run. Dataset and model artifacts are
identified by SHA-256 in the linked reports.

Training: three epochs, 3,750 optimizer steps, LR 2e-5,
linear scheduler, zero warmup, batch size 8, evaluation batch
size 16, maximum token window 256, standard cross-entropy,
FP16 training on Tesla T4. Inference combines overflow windows
at word level and uses argmax in the selected model.

## Measured quality (full English test, FP32)

| Entity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.954171 | 0.955086 | 0.954628 | 5,210 |
| LOC | 0.925227 | 0.922586 | 0.923905 | 5,955 |
| ORG | 0.909324 | 0.924616 | 0.916906 | 3,449 |
| MISC | 0.833620 | 0.861292 | 0.847230 | 5,061 |
| ALL | 0.905928 | 0.915781 | 0.910828 | 19,675 |

Validation F1 (seed 42): 0.911593. Across three seeds with
fixed train membership, mean validation F1
0.910722 ±
0.000975 sample SD.
No claim of significance or cross-domain robustness.

Benchmark on Tesla T4 (600 test rows, batch size 16, three
repeats): FP32 189.32
sentences/s, FP16 403.73
sentences/s (2.13x).
FP16 prediction parity for this model was not measured.
Full details: [final report](docs/FINAL_RESULTS.md).

## Use with the repository

Install the project as documented in [README.md](README.md).
Provide the complete exported model directory (weights, tokenizer,
configuration and NER metadata). The model weights are not
bundled with this evidence ZIP. Example (FP32 quality-verified
default, use your own local path):

```bash
simple-ner predict --model /path/to/model --device cpu \
  --text "Ada Lovelace worked with Charles Babbage in London."
```

For an ordinary demonstration, use new input text rather than
repeated test-set optimization. The command is documented;
the example output is not claimed to be a measured prediction.

## Limitations and risk

- Evaluation is specific to English WikiNEuRal; informal,
  specialized, multilingual and out-of-distribution text may differ.
- MISC remains the weakest class (test F1 0.847230).
  Entity ambiguity, boundaries, missed and spurious entities,
  and noise in annotation are possible.
- NER predictions may reveal or miss personal identifiers.
  Use appropriate consent, privacy controls and human review.
- Test split was evaluated historically for the initial baseline;
  the later selection used validation. This is a frozen final
  evaluation, not an untouched test corpus across the entire
  history of the project.
- Single-hardware benchmarking cannot establish universal
  latency, memory, energy or production suitability.

## License and distribution

The [WikiNEuRal dataset card](https://huggingface.co/datasets/Babelscape/wikineural)
declares CC BY-NC-SA 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md)
for attribution, links to checkpoint licenses, and publication limitations.
