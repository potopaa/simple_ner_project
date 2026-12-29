# Colab workflows

The notebooks call the Python code in the repository. Set your Drive paths in
the first cell. See [the reproduction guide](REPRODUCIBILITY.md) for details.

## CPU checks and audits

Open notebook 03 with a CPU runtime. Set ACTION to check and run all cells.
This installs the project, runs tests and checks Ruff. The receipt goes in
the Drive runs directory under _checks. Other CPU actions are audit,
audit_full and summarize. The data audit requires access to the English
dataset. The summary reads saved reports.

## Inference

Open notebook 02 and point MODEL_DIR to a complete model export. Keep
DEVICE set to cpu unless you want to measure GPU inference. No API key
or dataset is needed for inference on new text.

## New training

Open notebook 01 with a T4 GPU, use a new run name, check free space and
enable CONFIRM_STORAGE_AND_RUN. The selected DeBERTa profile trains on
10,000 examples and evaluates validation. It writes the exported model
and a small report to simple_ner_reproductions.

Use resume only while the matching local checkpoints still exist. Use
export to retry a completed local export. Do not mix checkpoints from
different package versions.

## Historical experiments

The original registry and measured reports are included for review.
To replay the historical ablations or resume their checkpoints, use the
matching v1.4.0 package and the original reference model, control receipt,
and dependencies. A new run with v1.5.0 is a separate measurement.

The final holdout results are already recorded. Do not rerun the final
evaluation simply to check the repository.
