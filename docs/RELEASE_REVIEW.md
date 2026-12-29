# Release review

Version 1.5.0 keeps the local NER training and inference features. It also
keeps sample comparison, diagnostics, throughput and compute cost estimation.

The GPU experiment reports and registry are unchanged. The current code
has its own SHA-256 fingerprint, and the archived v1.4.0 manifest records
the measured version. Run `python scripts/verify_release.py` to check both
sets of records. The command does not load a model or run a GPU benchmark.

Notebook outputs are cleared. CI checks source, notebooks, Ruff and tests.
See [test report](../TEST_REPORT.md) for actual checks run in this version.

The model weights and dataset are not part of the repository. Public
distribution also requires confirmation of the applicable source rights.
See [third-party notices](../THIRD_PARTY_NOTICES.md).
