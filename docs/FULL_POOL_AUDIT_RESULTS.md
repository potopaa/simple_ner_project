# Full English WikiNEuRal pool audit — completed 2026-12-26

## Evidence and scope

The user-provided CPU report (session `20261226T091347727536Z`)
covers the complete English train pool, complete validation split, the
fixed 10k reference and exact registered IMPROVE-06 policy previews.
The outer and inner ZIP contents match and pass CRC verification.
Reported reference train, validation, package source and audit script
SHA-256 identities match the archived manifest and files. All preview
changes match the registered settings. No model training or test
evaluation occurred. The raw dataset was not supplied for independent
rerunning or rehashing.

Dataset: `Babelscape/wikineural`, config default, English only,
seed 42, datasets 4.8.5, NumPy 2.4.6, Python 3.13.18.

## Dataset integrity

| Metric | Full train | Validation | Reference 10k | Scale 20k | MISC sampling 10k | Dedup 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sentences | 92,720 | 11,590 | 10,000 | 20,000 | 10,000 | 10,000 |
| Words | 2,193,679 | 267,839 | 237,292 | 473,674 | 239,897 | 237,292 |
| Unique ordered token sequences | 92,720 | 11,590 | 10,000 | 20,000 | 10,000 | 10,000 |
| Exact duplicate surplus rows | 0 | 0 | 0 | 0 | 0 | 0 |
| Conflicting label groups | 0 | 0 | 0 | 0 | 0 | 0 |
| Invalid BIO transitions | 3,840 | 439 | 405 | 814 | 389 | 405 |
| Sentences with invalid BIO | 2,642 | 301 | 291 | 570 | 285 | 291 |
| Sentences without entities | 0 | 0 | 0 | 0 | 0 | 0 |
| Sentences with invalid BIO (%) | 2.849 | 2.597 | 2.910 | 2.850 | 2.850 | 2.910 |

There are no exact token-sequence overlaps between full training and
validation, and no matching or conflicting annotations across them;
all three previews also have zero overlap. This is exact ordered
token matching, not a semantic or near-duplicate leakage assessment.
The full train pool contains 92,720 rows, of which the 10,000-row
reference represents 10.785%. Every sentence has at least one span
under the existing evaluator. This positive-only corpus may limit
generalization to texts without named entities; no additional
negatives or external data are added here.

## Span distribution and preview trade-offs

Span counts use the existing evaluator BIO-to-span rule, including an
orphan or type-mismatched I-tag starting a new entity.

| Type | Full train spans | Validation spans | Reference 10k | Scale 20k | MISC sampling 10k | Sampling delta vs. 10k |
|---|---:|---:|---:|---:|---:|---:|
| LOC | 54,903 | 5,904 | 6,063 | 11,943 | 5,038 | -16.91% |
| PER | 40,270 | 5,594 | 4,316 | 8,756 | 3,796 | -12.05% |
| MISC | 39,995 | 4,611 | 4,219 | 8,440 | 6,252 | +48.19% |
| ORG | 24,226 | 3,512 | 2,661 | 5,298 | 2,292 | -13.87% |

O tags comprise 88.258% of full training words and 87.613% of validation
words. Among full-train spans, LOC is 34.445%, PER 25.264%, MISC
25.092%, ORG 15.199%. MISC is not the least represented entity
type; low MISC F1 cannot be attributed to minority status alone.
The 10k MISC-aware selection increases MISC span count 48.19%;
its fraction among spans is 35.977% vs 24.445% for the reference.
It reduces LOC, ORG and PER coverage, so per-type acceptance checks
are necessary. The 20k random selection has a similar class
distribution to the reference and almost twice as many spans.

## BIO annotation finding

The full train set has 3,840 invalid BIO transitions across 2,642
sentences (2.849%). Validation has 439 across 301 (2.597%).
For this label mapping and evaluator, an invalid I-tag starts a new
span instead of attaching to a previous matching entity. The difference
between MISC span counts and B-MISC tag counts is 3,832 in full train
(99.79% of all invalid transitions), 438 in validation (99.77%),
404 in the 10k reference (99.75%). This is evidence that malformed
I-tag transitions are concentrated in MISC. It is not proof of a
causal explanation for model errors. Do not relabel gold validation
or test or assume that all annotation errors can be fixed mechanically.

A possible later, separately preregistered training-only study would
compare legal-BIO normalization (replace invalid I-X with B-X) at
fixed 10k membership and unchanged evaluation. This preserves the
existing evaluator's span interpretation but changes token-level
training targets. It is a hypothesis, not a measured improvement, and
is not part of the current registry or scheduled GPU queue.

## GPU resource decision

| Profile | Evidence | Decision |
|---|---|---|
| `improve_06_scale` | 20k rows; 34,437 spans; similar relative class mix | Run first when GPU is available |
| `improve_06_sampling` | 10k rows; MISC 4,219 to 6,252 spans; reduced other-type counts | Run second; check all entity types |
| `improve_06_dedup` | Exact duplicate count zero; preview data identity and statistics identical to reference | SKIPPED (no-op), no GPU training |

The dedup preview and reference share ordered SHA-256
`04227ca7397313a409d78b468d27d3fde58d74985c03ac01718464069115ea5a`; all preview statistics and
overlap records also match. Deduplication implementation and
registry entry remain available, but the hypothesis has no
intervention on this dataset. Do not attribute a nondeterministic
training difference to deduplication. Preserve the raw report and
mark this run skipped rather than inventing a trained candidate or
F1 score.

The scale profile uses 20k rows for three epochs with reference
settings; compute increases with data volume, so differences
cannot be interpreted as a fixed-compute scaling study. Sampling
remains the independent 10k, seed-42 MISC-aware intervention.
Both start from the pretrained checkpoint rather than continuing
a previous candidate. Keep all acceptance thresholds unchanged.
After the two quality runs, follow the planned decoder/CRF and
remaining GPU sequence, reviewing results and resource availability
at each step.

Full train ordered SHA-256:
`030169709519e08f4c055aa1b1fe15bbf0fc7ca0bd233581b3f04b569e92d765`.
Scale preview SHA-256: `078e2c3ddfe10c89aa5cfa4570b1a05d7e68e443a00fc39810618ca9e1fcbf62`.
Sampling preview SHA-256: `befd63b0428054bfcaeb0e06d2d31d36c4bcb8772546d3d57411e616a09f6d91`.

Raw evidence: [full_pool_audit.json](../results/full_pool_audit_20261226.json).
Execution method: [full-pool audit](FULL_POOL_AUDIT.md).
