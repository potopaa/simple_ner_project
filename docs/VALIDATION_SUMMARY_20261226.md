# Validation summary — 2026-12-26

The user-provided summary report (session `20261226T085351179847Z`)
contains all eight expected full-validation training results:
IMPROVE-01, IMPROVE-02, IMPROVE-03, four IMPROVE-04 variants
and IMPROVE-05. Every metric, registered criterion and candidate decision
matches the previously archived individual reports. All seven
candidate training-data identities match the same 10,000-row control.

| Profile | Precision | Recall | F1 | Delta F1 (pp) | Decision |
|---|---:|---:|---:|---:|---|
| improve_01 | 0.892119 | 0.899394 | 0.895741 | +0.000 | reference |
| improve_02 | 0.887115 | 0.897966 | 0.892508 | -0.323 | retain_control |
| improve_03 | 0.890716 | 0.900158 | 0.895412 | -0.033 | retain_control |
| improve_04_lr_high | 0.892724 | 0.900413 | 0.896552 | +0.081 | retain_control |
| improve_04_lr_low | 0.883515 | 0.893736 | 0.888596 | -0.715 | retain_control |
| improve_04_scheduler | 0.890256 | 0.899648 | 0.894928 | -0.081 | retain_control |
| improve_04_warmup | 0.888850 | 0.897457 | 0.893132 | -0.261 | retain_control |
| improve_05 | 0.887310 | 0.897304 | 0.892279 | -0.346 | retain_control |

The high-LR variant has the highest measured F1, +0.081 pp, below the
predeclared +0.5 pp acceptance threshold. IMPROVE-01 remains the
accepted reference. Each candidate has one run; no between-seed
sample standard deviation can be estimated. This is not a statistical
significance claim and the held-out test remains reserved.
The separately completed CPU INT8 experiment is not in this table,
because it uses a 600-row sample rather than full validation.

Raw evidence: [summary_20261226.json](../results/summary_20261226.json).
Next: [full training-pool CPU audit](FULL_POOL_AUDIT.md).
