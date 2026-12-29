# Test report — v1.5.0

The checks below ran on December 29, 2026, on CPU. Hugging Face offline
mode was enabled for tests. The test suite uses small local models and
does not download the training dataset or pretrained model weights.

## Environment

| Package | Version |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.14.1+cpu |
| Transformers | 4.57.6 |
| Datasets | 4.8.5 |
| Accelerate | 1.16.0 |
| PEFT | 0.22.0 |
| Ruff | 0.17.8 |

## Results

| Check | Result |
|---|---|
| Package build and installation | PASS |
| Unit and integration tests | 70 passed, 0 failures, 0 errors, 0 skipped |
| Ruff lint | PASS |
| Ruff format check | PASS — 39 Python files |
| Historical reports and current source verification | PASS |
| All three notebook sources and cleared outputs | PASS |

The tests cover BIO labels, exact entity spans, local sampling, cost
estimation, data audits, tokenizer alignment, tiny-model training,
checkpoint recovery, export and loading, CRF, LoRA, weighted loss,
quantization and local inference.

The [CPU receipt](results/cpu_check_v1.5.0.json) records the package
versions and source fingerprint. The earlier
[v1.4.0 receipt](results/cpu_check_20261227T121025812917Z.json) records
77 tests. Seven tests for features removed in v1.5.0 are no longer needed.

## Repeat the checks

From the repository root, with CPU PyTorch and the project installed:

```bash
python -m pip install -e ".[dev,peft]"
python scripts/verify_release.py --require-clean-notebooks
ruff check src tests scripts
ruff format --check src tests scripts
python -m unittest discover -s tests -v
```

## Limits

The tests do not repeat the full WikiNEuRal training or final test
evaluation. Current GPU performance and full Colab runs have not been
measured. The original metrics remain historical evidence. GitHub Actions
still needs to run after the repository is pushed.
