# Historical Frozen PV8 anomaly

**F15 status: BLOCKED_AUDIT.** The old CARGO run identity, archived numbers and optimizer/frozen-name receipts were confirmed. Root cause remains open.

| Dataset | Protocol | Rank-1 / mAP (%) |
| --- | --- | ---: |
| CARGO | ALL | 0 / 0.0993015995 |
| CARGO | AG | 0 / 0.0376722515 |
| CARGO | GG | 0 / 0.2011932290 |
| CARGO | AA | 0 / 0.1493903915 |
| LAGPeR | AG | 19.69796 / 12.93268 |
| LAGPeR | GA | 15.79120 / 14.98144 |
| LAGPeR | GAG | 5.38411 / 4.52723 |

- CARGO is PR #33 head `5bb88eec64929e6e06fed16e4dec03d2e08c0ab0`, run `867ff53a0dc24c11926d2a793679628e`, training `f92e208a2cab45f1d7892d07bc08cfdd33b055ab`. Published checkpoint identity begins `d656d31e`; official test split and query counts match the archived protocol. [Raw evidence](https://github.com/david2003-bite-10-23/CV_FINAL/pull/33)
- Both released optimizer receipts put View Tokens at 0.0016 and exclude the 164 Teacher-backed parameters, including the copied b1 and CLS. These are configuration and membership observations; the historical per-step gradients are unavailable in the published receipts.
- Direct downloads timed out at 84,349,193 / 1,102,575,528 bytes for CARGO and 78,627,793 / 1,103,521,680 for LAGPeR. The Safetensors headers and first available complete tensor ranges were readable. In those unverified prefixes, 33 of 164 frozen tensors per dataset matched the corresponding converted Teacher tensors, with no differences in the sampled range. The complete export SHA, strict model load and the remaining encoder tensors were not verified in this pass.
- The read-only CLI verifies the public export's pinned file SHA before comparing its frozen tensors to Teacher and the original aggregate encoder hash. It also inspects BN buffers. An exact historical Plain replay under the original evaluator, feature collapse checks and a paired code smoke are separate gates.
- New M18 physical probes use the new model ID, isolated E0 state and the locked physical batch. They provide no historical E120 reproducibility or root-cause evidence.

See the Frozen command in [migration operations](FINAL_V3_MIGRATION.md). No historic Frozen run has been assigned to a new ID.
