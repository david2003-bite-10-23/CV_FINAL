# Paper experiments

The [machine-readable manifest](../registry/paper_experiments.json) enumerates 9 CARGO and 10 LAGPeR runs. Each entry links the locked configuration, run ID, training commit, evaluator SHA, train and test split hashes, checkpoint hash, exact weight URL, evidence files and their hashes, canonical efficiency and the read-only replay command.

| Dataset | Official reproduction | Controls | Proposed | Ablations | Frozen |
| --- | --- | --- | --- | --- | --- |
| CARGO | M01 JX8 | M02 PV8, M03 PV4 | M14 768D | M15 fixed subtraction, M16 w/o GRL, M17 w/o alignment | M18 native PV8, M19 Proposed |
| LAGPeR | M00 JX8 Top-3, prompt 8 | M01 JX8 Top-2, M02 PV8, M03 PV4 | M14 768D | M15 fixed subtraction, M16 w/o GRL, M17 w/o alignment | M18 native PV8, M19 Proposed |

Use [read-only official Plain reproduction](../report/REPRODUCIBILITY.md). Match the dataset and model IDs when downloading weights. The original ViSA variants retain their native readout. See [the Frozen controls audit](FROZEN_V3_LIMITS.md) for the interpretation of low scores. The source archive and removed paths are indexed in [SUBMISSION_ARCHIVE.json](SUBMISSION_ARCHIVE.json) and [SUBMISSION_CLEANUP.json](SUBMISSION_CLEANUP.json).
