# Simple NER

[![CI](https://github.com/potopaa/simple_ner_project/actions/workflows/ci.yml/badge.svg)](https://github.com/potopaa/simple_ner_project/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10–3.13-blue)
![Tests](https://img.shields.io/badge/tests-70%20passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)
![Test F1](https://img.shields.io/badge/Test%20F1-91.08%25-blue)


This project trains and evaluates English named entity recognition (NER) models.
It compares XLM-R, BERT, RoBERTa, DeBERTa and DistilBERT on WikiNEuRal.
The selected model is DeBERTa-v3-base. Training and inference run locally or
in Colab. The repository includes code and measured results, but no weights
or dataset rows.

Version 1.5.0 has a local-only interface. The reported GPU measurements and
model selection remain those of v1.4.0 and earlier experiments.

## Results

**91.08% test micro F1** · **+3.66 pp vs recovered baseline** ·
**3 independent training seeds**

| Frozen model | Precision | Recall | Micro F1 |
|---|---:|---:|---:|
| XLM-R recovered baseline | 86.91% | 87.95% | 87.42% |
| XLM-R IMPROVE-01 (10k control) | 89.00% | 89.59% | 89.29% |
| **DeBERTa-v3-base (10k, seed 42)** | **90.59%** | **91.58%** | **91.08%** |

Same 11,597 English test sentences (19,675 entity spans), FP32, exact
entity boundaries and type, argmax. Model selection for the later study used validation.
The earlier baseline had already been evaluated on the test split. See
[final evaluation](docs/FINAL_RESULTS.md) for protocol, counts and evidence.

![Frozen test F1 per entity type](docs/assets/final_quality.png)

DeBERTa has 33.74% fewer serialized weight bytes than XLM-R, but lower
measured throughput on the reference Tesla T4. FP16 speed improves within
each model; prediction parity for DeBERTa was not measured.

![Final throughput in sentences per second](docs/assets/final_throughput.png)

The best observed validation F1 was 91.58% for DeBERTa 20k. The selected
10k configuration (91.16%) was kept because extra data improved F1
by less than the required 0.5 percentage points. Three seeds on fixed 10k membership:
91.07% mean validation F1, 0.098 pp sample standard deviation.

## Architecture

```mermaid
flowchart TD
    A["WikiNEuRal: English splits"] --> B["Train: data checks and sampling"]
    A --> V["Validation split"]
    A --> T["Held-out test split"]
    B --> C["Tokenization and label alignment"]
    C --> D["Encoder fine-tuning and checkpoints"]
    V --> E["Validation metrics and error analysis"]
    D --> E
    E --> F["Select and freeze the model"]
    F --> G["Verify and export model"]
    T --> J["Final evaluation and benchmark"]
    F --> J
    G --> H["Local inference: word scores and BIO decoding"]
    K["New English text"] --> H
    H --> I["CLI output: PER, LOC, ORG, MISC"]
    G --> L["Local sample comparison and throughput"]
    T --> L
```

The Python package handles training, inference, evaluation and checkpoints.
It also supports LoRA and CRF experiments. Colab notebooks set the Drive paths
and call Python scripts.

## Quick start

Python 3.10–3.13. For ordinary CPU use, install a CPU PyTorch build from the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).
For exact historical comparisons, use the pinned T4 environment in the
[reproducibility guide](docs/REPRODUCIBILITY.md).

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Install the appropriate PyTorch build first, then:
python -m pip install -e ".[dev,peft]"
simple-ner --help
python scripts/verify_release.py
```

**Inference:** provide your own complete exported model directory, including
weights, tokenizer and metadata. No API key is needed for local inference.

```bash
simple-ner predict --model /path/to/model --device cpu \
  --text "Ada Lovelace worked with Charles Babbage in London."
```

Observed CPU inference on the selected DeBERTa export (2026-12-27):

| Entity text | Type | Character span [start, end) | Confidence |
|---|---|---|---:|
| Ada Lovelace | PER | [0, 12) | 0.999 |
| Charles Babbage | PER | [25, 40) | 0.999 |
| London | LOC | [44, 50) | 0.999 |

All three spans match the input. See the actual
[smoke-check receipt](results/inference_smoke_20261227.json) for the
captured predictions and environment. These model confidence scores are
not calibrated; one example is not a benchmark.

To compare local models, run the same command for each exported model with the
same seed and sample size. The output includes exact-span scores, sample indices,
throughput and optional repeatability checks.

```bash
simple-ner compare --model /path/to/model --device cpu \
  --sample-size 600 --seed 42 --batch-size 16 --repeatability-runs 3
simple-ner cost --monthly-texts 1000000 \
  --sentences-per-second 100 --compute-price-per-hour 0.5
```

The cost example uses an assumed hourly rate. It is not a measured cloud price.
See [environment variables](.env.example) for optional Hugging Face access.

## Colab workflows

Copy the repository folder to Drive and open the notebook you need.
Training is intentionally disabled until explicitly confirmed.

| Notebook | Purpose | Hardware |
|---|---|---|
| [01 — Train DeBERTa](notebooks/01_Train_DeBERTa.ipynb) | Independent 10k reproduction, validation and model export | Reference T4 GPU |
| [02 — Inference](notebooks/02_Inference.ipynb) | New English text with an existing model | CPU or GPU |
| [03 — Controlled experiments](notebooks/03_Controlled_Experiments.ipynb) | Tests, data audit and report summary | CPU |

No additional training or final test evaluation is required to review the
completed study. The independent training run does not need the IMPROVE-01 weights.
Its results may differ. Use archived v1.4.0 source for exact historical replay.

## Experiment design and evidence

- [Experiment matrix and decisions](docs/EXPERIMENTS.md) — independent
  ablations, unsuccessful trials, scaling, seed repeats and inference modes.
- [Complete historical improvement plan](IMPROVEMENT_PLAN.md) and
  [chronology](EXPERIMENT_HISTORY.md).
- [Final results](docs/FINAL_RESULTS.md) and [model card](MODEL_CARD.md).
- [Raw result JSON and frozen manifest](results/final/) and
  [release integrity manifest](results/release_manifest.json).
- [Reproducibility and storage](docs/REPRODUCIBILITY.md).
- [Release review and verification status](docs/RELEASE_REVIEW.md).

## Layout

```text
src/simple_ner/    Python package: data, train, inference, evaluation, artifacts
configs/          Historical experiment registry
scripts/          Colab launchers, evidence verification, reproducible plots
notebooks/        Thin executable workflows
tests/            Offline unit and integration tests
results/          Aggregate measured evidence; no dataset or weights
docs/             Experiment reports, figures and reproduction instructions
.github/workflows/ GitHub Actions: tests, Ruff and integrity checks
```

## Quality checks

```bash
python scripts/verify_release.py
ruff check src tests scripts
ruff format --check src tests scripts
python -m unittest discover -s tests -v
```

The CI matrix runs the tests on CPU without Hugging Face network access.
See [test report](TEST_REPORT.md) for the current checks. Version 1.5.0 passed all 70 tests on CPU, with no skips. Ruff lint and
format checks also passed ([receipt](results/cpu_check_v1.5.0.json)).
The earlier v1.4.0 Colab CPU run passed 77 tests ([receipt](results/cpu_check_20261227T121025812917Z.json)).
GitHub Actions must still run on the published repository. Before publication, clear all
notebook outputs and execution counts; CI enforces this separately with
`python scripts/verify_release.py --require-clean-notebooks`. The ordinary
Colab check accepts executed cells and validates their source. CI runs on
every push and pull request. See the [release review](docs/RELEASE_REVIEW.md) for
what was and was not executed in the packaging environment.

## License, attribution and limitations

The code is provided under MIT for contributions that can be distributed
under that license. Check the [third-party notices](THIRD_PARTY_NOTICES.md)
before public distribution. The WikiNEuRal dataset is
licensed CC BY-NC-SA 4.0; upstream models have separate licenses. See
[third-party notices](THIRD_PARTY_NOTICES.md). No dataset or derived weights
are distributed here. Review the applicable rights before redistributing them.

This is a portfolio/research project, not a production-certified NER system.
Results apply to the English WikiNEuRal benchmark and the stated hardware.
MISC is still the weakest category. The project does not claim multilingual,
cross-domain or high-stakes reliability.
