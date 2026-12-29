# GPU control qualification — 2026-12-25

The control check evaluated the existing IMPROVE-01 model on the full
English validation split with the v1.4.0 CPU-qualified code. There was no
training and no held-out test evaluation.

## Evidence

- [Control receipt](../results/control_v140/control_check.json)
- [Experiment manifest](../results/control_v140/experiment.json)
- [Data inspection](../results/control_v140/data_inspection.json)
- [Validation diagnostics](../results/control_v140/error_analysis.json)

The control passed: maximum absolute metric difference 0.0, tolerance
0.0001. Precision, recall and F1 for every entity category and overall,
as well as aggregate alignment counts, exactly equal the measured
IMPROVE-01 results. The ordered 10,000-row train subset and the full
11,590-row validation split match their registered SHA-256 fingerprints.
The original IMPROVE-01 weights file (1,109,863,956 bytes) matches the
recorded SHA-256, so this is a check of the original saved model, not a
replacement trained checkpoint.

| Metric | IMPROVE-01 | Control |
|---|---:|---:|
| Micro precision | 0.8921186997623982 | 0.8921186997623982 |
| Micro recall | 0.899393506956832 | 0.899393506956832 |
| Micro F1 | 0.8957413329272625 | 0.8957413329272625 |
| PER F1 | 0.9426774483378256 | 0.9426774483378256 |
| LOC F1 | 0.9179586021955919 | 0.9179586021955919 |
| ORG F1 | 0.8761261261261262 | 0.8761261261261262 |
| MISC F1 | 0.8255549539794261 | 0.8255549539794261 |

Environment: Tesla T4, CUDA 13.0, PyTorch 2.14.1+cu130, Transformers
4.57.6, Python 3.13.18, FP32 diagnostic inference, argmax decoder.

The package fingerprint equals the CPU receipt:
`63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
This confirms parity of the reported validation evaluation; it does not
establish that all future training outcomes are deterministic.

## Decision

Proceed with the preregistered IMPROVE-02 MISC-weighted training experiment
(1.5 weight for MISC, no other changes to the standard training settings).
Preserve the control report and reference weights. Use the existing
Drive code unmodified; keep FORMAT_SOURCE=False. Confirm free space before
training. The reference model and control report are required by the gate.
