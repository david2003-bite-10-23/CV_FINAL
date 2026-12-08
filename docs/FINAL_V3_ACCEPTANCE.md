# Final v3 acceptance and GitHub review

This branch implements the v3 engineering migration on the pinned main revision. It carries no remote registry updates or historical artifact replacements. No E120 training or new official test run was launched.

| Scope | State |
| --- | --- |
| G01 | Added 12 new schema-versioned specs and retained 22 exact legacy specs. |
| G02–G05 | Added the v3 model, isolated Teacher tensor-origin audit and real optimizer/storage checks. Legacy FastReID optimizer and native baseline code stay intact. The B2 H/F E0 decision is recorded in the resolved method. |
| G06 | Added a v3 native Trainer adapter, auditable E0 and independent bank checkpoint state. The updated physical probes exercise native restore from an isolated epoch cut, along with early AFM gradients. |
| G07 | Added Plain-only official evaluation with the v3 identity and native cosine evaluator. Exact legacy evaluator source remains unchanged. No new E120 exists for execution. |
| G08 | Added 12 experiment configs, smoke wrappers and the guarded v3 operator. |
| G09 | New IDs are locally staged, with registration guarded by readiness and the reviewed GitHub spec. The old six IDs remain readable for historical purposes and are excluded from new claims and active display. No existing lease was changed. |
| G10 | Added v3 matrix, historical SHA, exclusion, GRL sign and bank-state tests. Physical probes and aggregate evidence are indexed in the local smoke report. |
| G11 | The generator owns the active README and checks every prohibited ID and extra comparison label. The original template and legacy renderer remain available. |
| G12 | Removed additional scoring from the v3 method and current report views. Pinned legacy reproduction code and committed historical results remain available. |
| G13 | Added independent efficiency entry, policy, and GPU probe. Owner, approved hardware, and complete canonical evidence transport are pending. |
| G14 | Added separate main, ablation, Frozen, efficiency and provenance artifacts, and a private official Plain success/failure image path. Final diagnostics and images require locked E120 artifacts. |
| G15 | Added v1.6 with both spec SHAs, source snapshot and non-destructive migration. |

## Evidence boundaries

- The initial engineering sweep recorded all twelve physical probes passing on the RTX 3080 Ti Laptop GPU, with B256 for CARGO and B128 for LAGPeR. Each reached five actual optimizer updates. Per-run evidence includes FP32/AMP loss and probe-gradient parity, layer AC/recompute calls, and small train-source inference. The w/o AFM H vector was also compared to the native fixed subtraction on the same images.
- The initial combined CPU/contract suite finished 47 tests successfully. Archived v1.5, results, weights pointers, evaluator source and FastReID sources matched the pinned Git baseline in the protected-path diff.
- Existing normal comparison scores retain the original published run IDs. Current CARGO uses its archived JX8 and PV8, and LAGPeR uses its archived official Top-3 and PV8. Treat those as score-reference reuse, with separate canonical efficiency work still required.
- A successful `PHYSICAL_PROBE_PASS` records real optimizer step calls and trainable parameter deltas. It is a narrower result than F01–F16 sign-off. The later owner decision opens non-Frozen launch after normal preflight. Frozen launch follows the [normalized Triplet amendment](specs/FROZEN_NORMALIZED_TRIPLET.md).
- E0 CARGO AFM and View CE classifier initial tensors were compared to the local S14-derived Pilot inventory. All four AFM tensors and the View CE weight matched. Within each dataset the six v3 probes shared the same verified Teacher-backed encoder hash and both View Token initial hashes.
- The B2 H/F decision, new physical evidence and open F15 items are detailed in [the B2 decision acceptance report](FINAL_V3_B2_ACCEPTANCE.md).
