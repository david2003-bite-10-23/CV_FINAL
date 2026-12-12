# Submission QA

## 本次交付整理

截至 2026-12-13，研究團隊確認正式實驗可重現、未以 official test 選模。本次僅進行交付整理，未重新執行驗證。下列原驗收紀錄及未解決事項原樣保留。

四組 Frozen 依正式 E120 Plain 及權重索引記為已完訓、已評估和已發布。這三項狀態與 registry finalize 分開，registry 未變更。詳見 [Frozen 摘要](report/tables/FINAL_FROZEN.csv)。

既有報告的 [V3 provenance](report/FINAL_V3_PROVENANCE.json) 屬原始輸出快照。此次交付修改 README 與 Frozen 摘要，原快照可於 [dd14032](https://github.com/david2003-bite-10-23/CV_FINAL/tree/dd1403206e1a00df5fc3d3ccab5a442a51967938) 查閱。大型權重沿用固定 HF 來源；若課程另要求 Google Drive，需由組員提供授權連結。

## 歷史驗收

Input: CV_FINAL_V4.md, SHA256 b6b1e569f8aaab24072b7937e9716246dd79939f5556f10b7889dfeed12a4d04.

This review candidate is based on e5b1a76041088c555c176337bf8c759d129ddad6. The branch archive/pre-submission-2026-12-12 and tag archive-pre-submission-2026-12-12 were pushed and verified at that exact SHA. The remote refs, including the registry and formal result branches, are in [SUBMISSION_ARCHIVE.json](docs/SUBMISSION_ARCHIVE.json). The archive covers remote tracked files. The original local worktree had untracked research and diagnostics folders and was left untouched. Restore through a fresh branch at the archive ref or revert the eventual merge.

## Scope and preservation

- 19 paper experiments, 9 CARGO and 10 LAGPeR. M14 768D is the sole Proposed method. Model equations, locked configuration dictionaries, evaluator sources and official results were preserved. No training was started.
- [Removal manifest](docs/SUBMISSION_CLEANUP.json) lists all 956 removed paths from the 1,595-file base. The candidate contains 651 tracked files, down from 58.6 MB of tracked blobs to the filtered tree. Dedicated exploratory code, historical pilot output and retired model files are accessible through the archive. Historical resolver code and locks shared by formal paths are retained.
- [README table hashes](docs/SUBMISSION_TABLE_LOCK.json) bind all columns and rows in the four formal tables, including Frozen zeros. The nine historical Plain, twelve new Plain, nine CARGO efficiency and ten LAGPeR efficiency rows were compared byte-for-byte. Course comparison tables are generated separately from the same team metrics and the published ViSA tables. CARGO AG protocol differences and efficiency measurement caveats are labeled.
- [Experiment manifest](registry/paper_experiments.json) links all 19 official Plain results, fixed-revision weight records, config and run provenance. Original per-run JSON stays byte-identical. The historical aggregate source lock is kept for provenance. The registry itself was not modified.
- CARGO Frozen PV8 zero Rank-1 remains the recorded result. The [Frozen audit](docs/FROZEN_PV8_ANOMALY_AUDIT.md) records the limits on attributing its cause. The V4 cleanup does not change this result.

The paper-writing index was also brought onto the V4 scope. The remaining legacy Pilot configs, the retired Parts/View-Adv directory and the outdated v1.5 report exports were archived. The original formal run JSON and README table locks remain in place.

## Verification and release gates

| Check | Evidence or blocker |
| --- | --- |
| Archive and scope | Verified refs, formal matrix and original result paths. |
| Anonymous artifact metadata | 19/19 fixed HF URLs answered anonymously. All matched revision, byte count, and SHA256 ETag. This metadata check does not substitute for hashing fully downloaded bytes. |
| Regression suite | 55 local unit/integration tests passed. The associated GitHub acceptance workflow passed at 4c2f649. |
| ZIP and CPU config checks | Both CLI help commands and two submission contract tests passed in an extracted ZIP. All 19 configs resolved on CPU with the locked batch and warmup. Local E0 preflight passed for CARGO and LAGPeR JX and M14 with existing datasets and initialization. |
| Official split fingerprints | Both train and official test matched for C-R0, L-R0-OFFICIAL, C-F-AFM-GRL-ALIGN and L-F-AFM-GRL-ALIGN. |
| E120 CPU checks | LAGPeR M00 passed size/SHA256, strict load and finite 1536D synthetic forward. LAGPeR M14 passed original checkpoint SHA256, strict load and finite 768D synthetic forward. |
| Link and archive integrity | All 185 backup-epoch remote refs were present, all 956 removed paths matched the cleanup manifest, the official per-run files matched the archived bytes, and relative tracked Markdown links resolved. The candidate has no submodules or LFS pointers. |
| Tables and raw runs | Compared four README tables to the exact base. Manifest and checksums can be verified with the submission tests. |
| Per-run logs and environment | 19 structured train logs and provenance records; 12 v3 rows do not carry a separate train.log and no row carries a separate environment.json. The manifest preserves the actual file inventory. |
| LAGPeR M14 V4 replay | RTX 3080 Ti, official AG/GA/GAG. Six reported values matched the archived precision exactly. Used the local E120 export whose size and SHA256 match the fixed public inference artifact. Recorded the distinct evaluator hashes. [Raw replay receipt](report/SUBMISSION_REPLAY_LAGPER_M14.json). |
| Remaining replay | Historic RTX 5070 Ti MATCH receipts for four v3 examples are linked from the reproduction guide. Local evaluator fingerprints differ from archived run records. The current-checkout C-R0 and L-R0-OFFICIAL attempts were blocked by the legacy evaluator fingerprint check. The separate original-source CLI passed --verify-source against db5fc98 for LAGPeR M00. The available original evaluator source blobs agree with the recorded SHA for all five legacy runs backed by local Git commits. C-R0 and C-F-PV4 are external-source runs and still require evaluator reconciliation. Both recorded peer commits were checked on GitHub and return source trees, but they do not contain the workspace evaluator entry used by this checker. CARGO M14 full replay has not been run in the candidate. No V4 MATCH is inferred from the historical receipts. |
| Full replay, private figure outputs and external rights | Remain release gates. The public download record establishes accessibility, not derivation permissions. Keep restricted datasets and figure images out of the public release. The course PDF and any authorized figure delivery are separate. |
| Moodle delivery | Use the merged and reviewed submission commit for the release tag and final ZIP checksum. This branch is a review candidate. |

The project rules, ZIP commands and restrictions are documented in [reproduction](report/REPRODUCIBILITY.md) and [sources](docs/SOURCES.md).
