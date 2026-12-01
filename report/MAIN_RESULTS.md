# 正式主結果

以下每格均為 Rank-1 / mAP。ViSA published 列為原論文的對照結果。空值代表正式結果待驗收。

## CARGO 正式 Plain 主表

| 模型 | ALL | AG | GG | AA |
|---|---|---|---|---|
| ViSA published（Table 1） | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 |
| M01 JX8 † | 68.91 / 64.59 | 69.15 / 68.16 | 85.71 / 82.02 | 77.50 / 66.99 |
| M02 PV8 | 73.08 / 69.31 | 72.34 / 71.02 | 87.50 / 84.43 | 82.50 / 69.76 |
| M03 PV4 † | 74.04 / 69.90 | 73.40 / 72.24 | 86.61 / 84.13 | 80.00 / 69.70 |
| M04 E6 SRCPS | — | — | — | — |
| M05 E7 MLP/Switch | — | — | — | — |
| M06 Full | 72.44 / 68.73 | 72.34 / 70.04 | 86.61 / 83.83 | 80.00 / 69.04 |
| M07 Frozen PV8 | — | — | — | — |
| M09 Frozen Full | — | — | — | — |

† 外部訓練：M01 來自 `wyw211/cv-final-project@22ff906`，與鎖定規格的差異見該 run 的 provenance.json；M03 來自 `wyw211/cv-final-project@a477b54`，與鎖定規格的差異見該 run 的 provenance.json。

## LAGPeR 正式 Plain 主表

| 模型 | AG | GA | GAG |
|---|---|---|---|
| ViSA published（Table 4） | 41.37 / 30.42 | 35.06 / 33.59 | 25.61 / 20.31 |
| M01 JX8 | 39.63 / 29.05 | 34.01 / 32.42 | 22.72 / 18.30 |
| M02 PV8 | — | — | — |
| M03 PV4 | — | — | — |
| M04 E6 SRCPS | — | — | — |
| M05 E7 MLP/Switch | — | — | — |
| M06 Full | — | — | — |
| M07 Frozen PV8 | — | — | — |
| M09 Frozen Full | — | — | — |
| M00 Official JX8 Top-3 | — | — | — |
