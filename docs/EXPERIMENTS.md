# Experiment matrix and decisions

The controlled study used the same full English validation set (11,590 sentences, 19,621 entities). Each ablation was compared with the fixed IMPROVE-01 10k control; the initial recovered baseline was tracked separately. F1 is exact entity-span micro F1, not token accuracy. The ordinary gate required +0.5 pp micro F1 and no entity-type F1 drop above 1 pp; specific experiments used additional/alternative gates.

| Profile | Method | Seed | Validation F1 | Δ vs control (pp) | Decision |
|---|---|---:|---:|---:|---|
| improve_01 | Control: XLM-R 10k | 42 | 89.574% | +0.000 | Reference |
| improve_02 | MISC-weighted cross-entropy | 42 | 89.251% | -0.323 | Rejected |
| improve_03 | Five epochs + early stopping | 42 | 89.541% | -0.033 | Rejected |
| improve_04_lr_high | Higher learning rate | 42 | 89.655% | +0.081 | Rejected |
| improve_04_lr_low | Lower learning rate | 42 | 88.860% | -0.715 | Rejected |
| improve_04_scheduler | Cosine scheduler | 42 | 89.493% | -0.081 | Rejected |
| improve_04_warmup | Warmup | 42 | 89.313% | -0.261 | Rejected |
| improve_05 | Focal loss | 42 | 89.228% | -0.346 | Rejected |
| improve_06_sampling | Entity-aware sampling | 42 | 89.442% | -0.132 | Rejected |
| improve_06_scale | XLM-R 20k | 42 | 90.392% | +0.818 | Eligible |
| improve_07 | Constrained BIO decoding | 42 | 89.887% | +0.313 | Rejected |
| improve_08 | Frozen-emission CRF | 42 | 89.926% | +0.351 | Rejected |
| improve_09 | LoRA | 42 | 46.924% | -42.650 | Rejected |
| improve_10_bert | BERT base cased | 42 | 90.615% | +1.041 | Eligible |
| improve_10_deberta | DeBERTa v3 base 10k | 42 | 91.159% | +1.585 | **Selected** |
| improve_10_deberta | DeBERTa v3 base 10k | 43 | 91.091% | +1.516 | Seed repeat passed |
| improve_10_deberta | DeBERTa v3 base 10k | 44 | 90.967% | +1.393 | Seed repeat passed |
| improve_10_deberta_scale | DeBERTa v3 base 20k | 42 | 91.583% | +2.009 | Not selected (scale gate) |
| improve_10_distilbert | DistilBERT | 42 | 89.064% | -0.511 | Rejected |
| improve_10_roberta | RoBERTa base | 42 | 90.799% | +1.225 | Eligible |

**Unrun profile:** exact deduplication was not justified by the full-pool audit (no exact duplicate rows in 92,720 training rows); no training result is claimed. Full-pool audit evidence is available in [the audit report](FULL_POOL_AUDIT_RESULTS.md).

**Final selection:** DeBERTa 10k seed 42. The 20k model had a higher observed validation F1 (91.583%) but its gain over DeBERTa 10k was +0.424 pp, below the prespecified +0.5 pp marginal threshold. No post-test selection or tuned combination is claimed. See [scaling](DEBERTA_SCALE_RESULTS.md) and [robustness](ROBUSTNESS_RESULTS.md).

## Inference optimization (separate validation subset)

| Profile | Comparison | F1 | Speed (sentences/s) | Decision |
|---|---|---|---|---|
| IMPROVE-11 | XLM-R FP32 → FP16 (T4) | 90.291% → 90.291% | 293.72 → 883.83 | Accepted on 600 rows |
| IMPROVE-11 INT8 | XLM-R FP32 → dynamic INT8 (CPU) | 90.291% → 71.033% | 5.21 → 7.17 | Rejected |

These 600-row validation results are not ranked against full-validation training metrics. Selected DeBERTa final test quality was measured in FP32; its FP16 benchmark did not measure prediction parity. See [FP16](IMPROVE_11_RESULTS.md), [INT8](IMPROVE_11_INT8_RESULTS.md), and [final results](FINAL_RESULTS.md).

## Evidence

- [Registry](../configs/experiments.json), [aggregated validation summary](../results/summary_20261227.json) (historical pre-freeze status), [approved freeze](../results/final/freeze.json).
- [Chronology](../EXPERIMENT_HISTORY.md) and [complete improvement plan](../IMPROVEMENT_PLAN.md), including links to individual reports.
- [Final measured comparison](FINAL_RESULTS.md) and [model card](../MODEL_CARD.md).
