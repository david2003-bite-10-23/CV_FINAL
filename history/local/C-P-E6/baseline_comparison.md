# PersonViT + 4 Experts E20 Plain reference

Baseline E20 figures come from the pinned upstream posthoc JSON using its base cosine evaluation.
The local E6 evaluator uses the Pilot rank backend. The upstream JSON has no checkpoint or split fingerprint.
The available AA valid query list matches 249/249 local valid query paths. The external gallery and other query lists lack the same level of verification.

| Protocol | Reference R1 | Reference mAP | E6 R1 | E6 mAP | Δ R1 (pp) | Δ mAP (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ALL | 94.00 | 87.88 | 94.20 | 87.91 | +0.20 | +0.03 |
| AG | 89.60 | 86.00 | 91.20 | 86.33 | +1.60 | +0.33 |
| AA | 91.16 | 84.60 | 91.97 | 84.83 | +0.80 | +0.23 |
| GG | 96.80 | 92.98 | 96.40 | 92.98 | -0.40 | -0.01 |

The deltas are descriptive comparisons to the published reference, with one seed per run.
Upstream raw metrics SHA256 `1151b5436a674b9fb226594177b937c8175afbba8ae0e05d437306fc8a0a1199`.
