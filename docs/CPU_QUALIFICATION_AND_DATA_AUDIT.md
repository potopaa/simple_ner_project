# CPU qualification and data audit — 2026-12-25

## Verified CPU checkpoint

The user ran the full CPU suite in Colab using Python 3.13. The first
full test run reported 63 passed tests in 30.511 seconds; Ruff found ten
style issues. The user applied the four specific Ruff rule fixes
(I001, PLR0402, RUF007 and ISC004) and formatted the source. The subsequent
[CPU receipt](../results/cpu_check_20261225.json) records all discovered
tests passed without skips, Ruff check passed and Ruff format check passed.
The supplied Drive archive was checked against its package SHA-256:
`63532594a24d22faec444b6cafc7d45910238ca3b9bc09af45a7e5419fb985c5`.
It matches exactly. The receipt fingerprints src/simple_ner Python files;
it is not a cryptographic attestation of every test or script. The archive
preserves the user's formatted code, scripts and tests byte for byte.
The earlier authoring-only validation in TEST_REPORT.md remains historical.
No additional GPU training or held-out evaluation has occurred.

## Data audit

[Machine-readable audit](../results/data_audit_20261225.json).

The audit covers the seeded 10,000-sentence English training subset and
the 11,590-sentence full English validation split, not the entire training
pool. Both ordered data fingerprints match IMPROVE-01 and the registered
reference identities.

| Quantity | Training subset | Validation |
|---|---:|---:|
| Sentences | 10,000 | 11,590 |
| Unique exact token sequences | 10,000 | 11,590 |
| Exact duplicate annotated rows | 0 | 0 |
| Token-sequence groups with conflicting annotations | 0 | 0 |
| Exact validation token sequences also in training | — | 0 |
| Invalid BIO transitions | 405 | 439 |
| Word positions | 237,292 | 267,839 |
| O tags | 209,394 | 234,662 |
| Entity-tagged word positions | 27,898 | 33,177 |
| Entity-tagged word share | 11.76% | 12.39% |

Invalid BIO transitions count individual I-tag positions without a preceding
B/I of the same type, not sentences or entities. They represent 0.171% of
training word positions and 0.164% of validation word positions. This audit
is non-destructive. Exact overlap of zero is not evidence against near-
duplicates, semantic overlap or all possible forms of leakage.

| Entity type | Training B + I tags | Validation B + I tags |
|---|---:|---:|
| LOC | 8,105 | 8,274 |
| PER | 7,522 | 9,700 |
| MISC | 7,264 | 8,728 |
| ORG | 5,007 | 6,475 |

The O/entity imbalance motivates testing focal loss, but does not establish
that it will improve exact-span F1. MISC weighting is motivated by residual
recall/type confusion, not by MISC being the rarest entity class.
The invalid BIO transitions provide a reason to investigate constrained
decoding and the frozen-emission CRF. Preserve validation labels and existing
span interpretation; correcting validation annotations would change the
comparison target. Deduplication is lower priority for the current subset.
Audit the full source training pool before deciding whether to run the
registered deduplication experiment; do not assume the complete pool is
duplicate-free or change its settings after seeing validation results.

## Next steps

The code and data are qualified on CPU; the next GPU action remains
`control_check`, using the refactored FP32 evaluator on the original
IMPROVE-01 saved model and matching GPU/runtime. Only after reference parity
passes should `improve_02` start. Keep FORMAT_SOURCE=False. Do not replace
the existing project on Drive merely to update this evidence checkpoint.
No new model metrics are claimed.
