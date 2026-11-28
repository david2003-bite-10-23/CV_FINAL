# E6 SRCPS

E020 Plain on the frozen CARGO train-derived validation split. Values are Rank-1 / mAP.
Source configurations and the per-protocol sample counts are recorded in the JSON outputs.

| Run | ALL | AG | AA | GG |
|---|---|---|---|---|
| PersonViT + 4E | — | — | — | — |
| E3 Depth B3 | 93.40 / 87.77 | 90.00 / 85.99 | 89.96 / 84.64 | 96.80 / 92.85 |
| E4 Token Mask | 93.80 / 87.72 | 90.40 / 85.74 | 90.76 / 84.53 | 96.40 / 92.85 |
| E5 Lightweight Experts | 93.40 / 87.72 | 90.00 / 85.88 | 89.96 / 84.15 | 96.40 / 92.81 |
| E6 SRCPS | 94.20 / 87.91 | 91.20 / 86.33 | 91.97 / 84.83 | 96.40 / 92.98 |
| E7 MLP Switch Router | 93.80 / 88.05 | 90.00 / 86.40 | 90.76 / 84.55 | 96.00 / 93.03 |

Baseline deltas remain unavailable without a verified baseline result under the same protocol.
Selection is the sole research change. See config/diff.json and preflight/regression.json.

## Training-sample selector diagnostics

shared PersonViT E240 initialization; no verified baseline E20 checkpoint available

| Population | n | INV redundancy Δ | SPE redundancy Δ | INV raw cosine Δ | SPE raw cosine Δ | INV replaced | SPE replaced | Overlap count Δ | Union Δ | Fallbacks INV / SPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | 260 | -0.0198 | -0.0140 | -0.0002 | -0.0001 | 2.6192 | 2.1346 | -0.0769 | 0.0769 | 0 / 0 |
| Aerial | 100 | -0.0188 | -0.0123 | -0.0002 | -0.0001 | 2.6000 | 1.9600 | -0.0800 | 0.0800 | 0 / 0 |
| Ground | 160 | -0.0205 | -0.0151 | -0.0002 | -0.0001 | 2.6313 | 2.2437 | -0.0750 | 0.0750 | 0 / 0 |

## B256 AMP + AC optimizer preflight

| Selector | Mean measured step (ms) | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|
| original | 3371.75 | 10.216 | 10.602 |
| srcps | 3422.05 | 10.223 | 10.541 |

The selector diagnostics describe feature selection. E020 mAP determines retrieval performance.
The project uses one seed. A 120-epoch decision needs the verified baseline and measured E020 metrics.
