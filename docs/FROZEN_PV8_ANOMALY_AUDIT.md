# Historical Frozen PV8 anomaly

**F15 finding: feature collapse during training.** The CARGO zero is a real result of the recorded recipe. No freezing, checkpoint loading or scoring error was found. Short probes point to the unnormalized Triplet loss as the main cause. The archived numbers stay unchanged.

| Dataset | Protocol | Rank-1 / mAP (%) |
| --- | --- | ---: |
| CARGO | ALL | 0 / 0.0993015995 |
| CARGO | AG | 0 / 0.0376722515 |
| CARGO | GG | 0 / 0.2011932290 |
| CARGO | AA | 0 / 0.1493903915 |
| LAGPeR | AG | 19.69796 / 12.93268 |
| LAGPeR | GA | 15.79120 / 14.98144 |
| LAGPeR | GAG | 5.38411 / 4.52723 |

CARGO is PR #33 head `5bb88eec64929e6e06fed16e4dec03d2e08c0ab0`, run `867ff53a0dc24c11926d2a793679628e`, training `f92e208a2cab45f1d7892d07bc08cfdd33b055ab`. [Raw evidence](https://github.com/david2003-bite-10-23/CV_FINAL/pull/33)

## Checks on the original E120 files

These used the private original checkpoints and stored test features on the training machine.

| Check | CARGO Frozen | LAGPeR Frozen | CARGO normal PV8 |
| --- | --- | --- | --- |
| Checkpoint SHA256 prefix | `d656d31e` | `9c646154` | `0f6f208f` |
| Strict model load | pass | pass | pass |
| Encoder hash, E0 and E120 | identical | identical | changed, as expected |
| Separate scoring code on stored features | matches Plain | matches Plain | 74.36 / 69.31 on ALL |

Spread is the mean distance from the average feature divided by the mean feature norm. A value near 0 means that all images give nearly the same feature. The sample has both views and comes from the training split, so its retrieval scores are not test results.

| E120 tap, training images | CARGO Frozen | LAGPeR Frozen | CARGO normal PV8 |
| --- | ---: | ---: | ---: |
| INV pre-BN spread | 0.055 | 0.130 | 0.585 |
| Local pre-BN spread | 0.046 | 0.954 | 0.841 |

Both branches collapsed on CARGO. On LAGPeR only INV shrank.

## Short training probes

Each probe starts from E0 with the v3 model and optimizer, CARGO B256, AMP, AC and seed 0. It writes no checkpoint. Cross-view mAP uses 900 training images from 150 identities.

| Model | Triplet | Steps | Pre-BN spread | mAP |
| --- | --- | ---: | --- | ---: |
| M18 | before training | 0 | INV 0.70, Local 0.91 | 5.1 |
| M18 | original | 1,000 | INV 0.08, Local 0.03 | 2.8 |
| M18 | removed | 1,000 | INV 0.70, Local 0.69 | 12.5 |
| M18 | normalized | 1,000 | INV 0.64, Local 0.12 | 16.0 |
| M19 | before training | 0 | H 0.84, F 0.84 | 6.5 |
| M19 | original | 1,000 | H 0.21, F 0.16 | 3.3 |
| M19 | original | 2,000 | H 0.19, F 0.14 | 4.7 |
| M19 | removed | 1,000 | H 0.68, F 0.65 | 6.8 |
| M19 | normalized | 1,000 | H 0.45, F 0.30 | 7.1 |

- The original M18 recipe reproduces the historical first epoch: mean loss 52.50 against the recorded 52.55.
- At step 50 the M18 global Triplet is about 33, against about 7.9 for identity CE. The encoder cannot adapt, so pulling all features together is an easy way to lower that distance.
- Changing only the Triplet changes the outcome in both models. The encoder hash stayed unchanged in every probe.

## Limits

- One seed and at most 2,000 steps. The fix has no E120 evidence and was not trained on LAGPeR.
- The M19 normalized F spread was still falling at step 1,000.
- Scoring was repeated on stored features. Test features were not extracted again.
- The probes use v3 code. A separate run of the historical training code and the small-batch overfit check from F15 step 4 were not done.

The proposed change is in [the Frozen Triplet amendment](specs/FROZEN_NORMALIZED_TRIPLET.md). No historical Frozen run has been assigned to a new ID.

The new CARGO M19 result and the decision not to tune Frozen further are in [CARGO Frozen 結果與限制](FROZEN_V3_LIMITS.md).
