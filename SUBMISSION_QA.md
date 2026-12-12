# Submission QA

This review candidate is based on e5b1a76041088c555c176337bf8c759d129ddad6. The branch archive/pre-submission-2026-12-12 and tag archive-pre-submission-2026-12-12 were pushed and verified at that exact SHA. The remote refs, including the registry and formal result branches, are in [SUBMISSION_ARCHIVE.json](docs/SUBMISSION_ARCHIVE.json). The archive covers remote tracked files. The original local worktree had untracked research and diagnostics folders and was left untouched. Restore through a fresh branch at the archive ref or revert the eventual merge.

## Scope and preservation

- 19 paper experiments, 9 CARGO and 10 LAGPeR. M14 768D is the sole Proposed method. Model equations, locked configuration dictionaries, evaluator sources and official results were preserved. No training was started.
- [Removal manifest](docs/SUBMISSION_CLEANUP.json) lists all 896 removed paths from the 1,595-file base. Dedicated exploratory code, historical pilot output and retired model files are accessible through the archive. Historical resolver code and locks shared by formal paths are retained.
- [README table hashes](docs/SUBMISSION_TABLE_LOCK.json) bind all columns and rows in the four formal tables, including Frozen zeros. The nine historical Plain, twelve new Plain, nine CARGO efficiency and ten LAGPeR efficiency rows were compared byte-for-byte. Course comparison tables are generated separately from the same team metrics and the published ViSA tables. CARGO AG protocol differences and efficiency measurement caveats are labeled.
- [Experiment manifest](registry/paper_experiments.json) links all 19 official Plain results, fixed-revision weight records, config and run provenance. Original per-run JSON stays byte-identical. The historical aggregate source lock is kept for provenance. The registry itself was not modified.
- CARGO Frozen PV8 zero Rank-1 remains the recorded result. The [Frozen audit](docs/FROZEN_PV8_ANOMALY_AUDIT.md) records the limits on attributing its cause. The V4 cleanup does not change this result.

## Verification and release gates

| Check | Evidence or blocker |
| --- | --- |
| Archive and scope | Verified refs, formal matrix and original result paths. |
| Tables and raw runs | Compared four README tables to the exact base. Manifest and checksums can be verified with the submission tests. |
| Per-run logs and environment | 19 structured train logs and provenance records; 12 v3 rows do not carry a separate train.log and no row carries a separate environment.json. The manifest preserves the actual file inventory. |
| Replay | Historic RTX 5070 Ti MATCH receipts for four v3 examples are linked from the reproduction guide. Local evaluator fingerprints differ from archived run records. Legacy replay requires the recorded identity. No V4 MATCH is inferred from the historical receipts. |
| Full replay, private figure outputs and external rights | Remain release gates. The public download record establishes accessibility, not derivation permissions. Keep restricted datasets and figure images out of the public release. The course PDF and any authorized figure delivery are separate. |
| Moodle delivery | Use the merged and reviewed submission commit for the release tag and final ZIP checksum. This branch is a review candidate. |

The project rules, ZIP commands and restrictions are documented in [reproduction](report/REPRODUCIBILITY.md) and [sources](docs/SOURCES.md).
