# Saving Colab results

The [training notebook](notebooks/01_Train_DeBERTa.ipynb) runs the project
training script, exports the model, evaluates the validation split and saves
a compact report ZIP. The [inference notebook](notebooks/02_Inference.ipynb)
loads a complete exported model.

Keep the report ZIP and the full model directory in Drive. Report files
include training parameters, data identities, scores and runtime details.
Do not publish model weights or dataset rows without checking their licenses.

The completed study is documented in [final results](docs/FINAL_RESULTS.md),
[experiment history](EXPERIMENT_HISTORY.md) and the raw results directory.
The baseline and control measurements are historical; a new training run
uses its own report and source fingerprint.

For path setup, recovery and storage instructions see the
[Colab guide](docs/REPRODUCIBILITY.md).
