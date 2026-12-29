# Reproducibility and Colab

## Review the completed study (no GPU)

The original evidence is included. From the project root, execute
`python scripts/verify_release.py`. This uses only the standard library:
it checks the current package, archived result files, both source fingerprints,
the freeze records and final metric arithmetic. It does
not download data, recreate predictions or rehash absent weights.

If you have all three original models, optionally verify the actual
serialized weight files with:

```bash
python scripts/verify_release.py --models-root /path/to/simple_ner_runs
```

The check reads roughly 3 GB; it does not require GPU. Preserve each complete
model directory, not only the weight file. The original baseline, control
and selected model should remain private unless redistribution rights are
established.

## Google Drive layout

```text
MyDrive/NER/
  simple_ner_project/              # this release folder
  simple_ner_runs/                 # historical model exports and reports; LEAVE INTACT
    xlmr_wikineural_baseline_recovered_01/model/
    xlmr_wikineural_improve_01/model/
    wikineural_improve_10_deberta/model/
  simple_ner_reproductions/        # new independent experiment outputs
```

All three notebooks default to the same paths, and
`/content/simple_ner_v150` for temporary compute and cache files.

## Independent selected-model reproduction

1. Copy this project directory to Drive, keeping historical runs separate.
2. Open `notebooks/01_Train_DeBERTa.ipynb` in Colab.
3. Select a T4 GPU runtime. The reference environment was Python 3.13.18,
   PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6,
   Datasets 4.8.5, Accelerate 1.16.0, Tokenizers 0.22.2 and
   NumPy 2.4.6. SentencePiece and Protobuf pins are in pyproject.toml.
   If Colab offers a different build, the launcher stops rather than
   replacing a working GPU torch. This is intentional.
4. Run the mount and integrity cells. Verify at least 20 GiB local disk
   and 2 GiB free Drive quota. Set a new run name and confirm execution.
5. Run training. It uses the registered DeBERTa 10k profile, verifies exact
   train/validation membership, runs offline preflight tests, trains,
   checks run provenance, exports with SHA-256 verification, and produces
   a full FP32 validation report. It does not load the test split.
6. Keep the complete exported model and the compact report ZIP. New
   training is not guaranteed to reproduce identical weights or F1.
   Compare with the observed validation distribution.

The bootstrap uses a local virtual environment with inherited host torch,
without ensurepip. It does not replace Colab CUDA PyTorch. Notebook 03 provides checks and data audits. Use the archived v1.4.0
package for the old ablations and checkpoint resumption.

### Interruption and storage

The local checkpoint directory is temporary; it survives only while the
runtime disk survives. In the same runtime, change MODE from new to resume
to restore the latest complete checkpoint. Keep the same run name and
absolute WORK_DIR. If training finished but export failed, use export;
if only a valid partial Drive export exists, export can continue from
surviving local files. Metadata or byte mismatches stop the operation.
If the local VM is lost with no completed export, training must restart
from scratch. This project does not promise cross-runtime or cross-account
checkpoint recovery. Do not delete original Drive folders, and do not
rerun final evaluation to diagnose a storage issue.

## Inference on CPU

Open `notebooks/02_Inference.ipynb`, mount Drive, and point MODEL_DIR
to a complete model. Use new input text. CPU inference defaults to FP32;
it does not need CUDA, an API key, or the dataset. The first installation
may require network access to package indexes. The bootstrap uses the
host CPU torch build without replacing it.

## Historical provenance and limits

All historical result JSON and the experiment registry are unchanged.
The original manifest is stored in results/release_manifest_v1.4.0.json.
Version 1.5.0 uses a new source fingerprint. Its GPU training wrapper has
not been run end-to-end with this version. Keep a separate copy of v1.4.0
for exact historical source and checkpoint recovery. The Hub
dataset and checkpoint IDs were not pinned to immutable revision hashes
in the original training profile. Ordered dataset fingerprints detect
changed membership/labels, but cannot guarantee upstream availability or
byte-identical initialization. Keep the original data and weight
identities as evidence; do not regenerate the manifest to conceal changes.

For measured metrics and compute settings see [final results](FINAL_RESULTS.md),
[model card](../MODEL_CARD.md), and [experiment matrix](EXPERIMENTS.md).
