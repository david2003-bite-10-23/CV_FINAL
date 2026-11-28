# ViSA 空地行人重辨識

在 CARGO 和 LAGPeR 檢驗較少的 Expert、PersonViT 初始化、SRCPS 與 MLP/Switch Router。正式結果使用鎖定 E120 的 Plain 指標。研究約定截止 2026-12-16。

[方法圖](report/figures/model_flow.svg) · [規格](EXPERIMENT_PLAN.md) · [環境](ENVIRONMENT.md) · [來源](docs/SOURCES.md) · [歷史](docs/HISTORICAL_EXPERIMENTS.md) · [論文資料包](report/REPORT_DATA.md)

## 進度

完成 **0/16（0%）**。TODO 16 · RUNNING 0 · COMPLETED 0。

狀態來源 本機初始化盤點，同步時間 待首次遠端同步。

## CARGO 進度

| 模型 | 方法 | 負責人 | Epoch /120 | Plain | QE | RR | 效率 | HF | 狀態 | 缺口 |
|---|---|---|---|---|---|---|---|---|---|---|
| M01 | JX8 | — | — | — | — | — | — | — | TODO | Peer E120 checkpoint and last training hook need verification |
| M02 | PV8 | — | — | — | — | — | — | — | TODO | Verify both owners' inventory before starting a duplicate training run |
| M03 | PV4 | — | — | — | — | — | — | — | TODO | Peer E120 checkpoint and last training hook need verification |
| M04 | E6 SRCPS | — | — | — | — | — | — | — | TODO | Verify both owners' inventory before starting a duplicate training run |
| M05 | E7 MLP/Switch | — | — | — | — | — | — | — | TODO | Verify both owners' inventory before starting a duplicate training run |
| M06 | Full | — | — | — | — | — | — | — | TODO | Verify both owners' inventory before starting a duplicate training run |
| M07 | Frozen PV8 | — | — | — | — | — | — | — | TODO | Verify both owners' inventory before starting a duplicate training run |
| M09 | Frozen Full | — | — | — | — | — | — | — | TODO | Verify both owners' inventory before starting a duplicate training run |

## LAGPeR 進度

| 模型 | 方法 | 負責人 | Epoch /120 | Plain | QE | RR | 效率 | HF | 狀態 | 缺口 |
|---|---|---|---|---|---|---|---|---|---|---|
| M01 | JX8 | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M02 | PV8 | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M03 | PV4 | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M04 | E6 SRCPS | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M05 | E7 MLP/Switch | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M06 | Full | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M07 | Frozen PV8 | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M09 | Frozen Full | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |

## CARGO 正式 Plain 主表

| 模型 | ALL | AG | GG | AA |
|---|---|---|---|---|
| ViSA published（Table 1） | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 |
| TA B64（規格轉錄） | 68.59 / 62.98 | 70.21 / 70.20 | 85.71 / 78.14 | 82.50 / 66.98 |
| M01 JX8 | — | — | — | — |
| M02 PV8 | — | — | — | — |
| M03 PV4 | — | — | — | — |
| M04 E6 SRCPS | — | — | — | — |
| M05 E7 MLP/Switch | — | — | — | — |
| M06 Full | — | — | — | — |
| M07 Frozen PV8 | — | — | — | — |
| M09 Frozen Full | — | — | — | — |

## LAGPeR 正式 Plain 主表

| 模型 | AG | GA | GAG |
|---|---|---|---|
| ViSA published（Table 4） | 41.37 / 30.42 | 35.06 / 33.59 | 25.61 / 20.31 |
| M01 JX8 | — | — | — |
| M02 PV8 | — | — | — |
| M03 PV4 | — | — | — |
| M04 E6 SRCPS | — | — | — |
| M05 E7 MLP/Switch | — | — | — |
| M06 Full | — | — | — |
| M07 Frozen PV8 | — | — | — |
| M09 Frozen Full | — | — | — |

## 實驗矩陣

| 資料集 | ID | 模型 | E6 | E7 | Frozen | 預訓練 | Experts／組 | LR 倍率 |
|---|---|---|---|---|---|---|---|---|
| CARGO | C-R0 | M01 JX8 | False | False | False | JX | 8 | 1 |
| CARGO | C-F-PV8 | M02 PV8 | False | False | False | E240 | 8 | 0.2 |
| CARGO | C-F-PV4 | M03 PV4 | False | False | False | E240 | 4 | 0.2 |
| CARGO | C-F-E6 | M04 E6 SRCPS | True | False | False | E240 | 4 | 0.2 |
| CARGO | C-F-E7 | M05 E7 MLP/Switch | False | True | False | E240 | 4 | 0.2 |
| CARGO | C-F-FULL | M06 Full | True | True | False | E240 | 4 | 0.2 |
| CARGO | C-Z-PV8 | M07 Frozen PV8 | False | False | True | E240 | 8 | 0 |
| CARGO | C-Z-FULL | M09 Frozen Full | True | True | True | E240 | 4 | 0 |
| LAGPeR | L-R0 | M01 JX8 | False | False | False | JX | 8 | 1 |
| LAGPeR | L-F-PV8 | M02 PV8 | False | False | False | E240 | 8 | 0.2 |
| LAGPeR | L-F-PV4 | M03 PV4 | False | False | False | E240 | 4 | 0.2 |
| LAGPeR | L-F-E6 | M04 E6 SRCPS | True | False | False | E240 | 4 | 0.2 |
| LAGPeR | L-F-E7 | M05 E7 MLP/Switch | False | True | False | E240 | 4 | 0.2 |
| LAGPeR | L-F-FULL | M06 Full | True | True | False | E240 | 4 | 0.2 |
| LAGPeR | L-Z-PV8 | M07 Frozen PV8 | False | False | True | E240 | 8 | 0 |
| LAGPeR | L-Z-FULL | M09 Frozen Full | True | True | True | E240 | 4 | 0 |

## CARGO 消融差值（R1 / mAP 百分點）

| 比較 | ALL | AG | GG | AA |
|---|---|---|---|---|
| 預訓練組合與 LR | — / — | — / — | — / — | — / — |
| 4 vs 8 Experts | — / — | — / — | — / — | — / — |
| E6−PV4 | — / — | — / — | — / — | — / — |
| E7−PV4 | — / — | — / — | — / — | — / — |
| Full−E7 | — / — | — / — | — / — | — / — |
| Full−E6 | — / — | — / — | — / — | — / — |
| 交互作用 | — / — | — / — | — / — | — / — |
| Frozen Full−Frozen PV8 | — / — | — / — | — / — | — / — |
| Frozen PV8−PV8 | — / — | — / — | — / — | — / — |
| Frozen Full−Full | — / — | — / — | — / — | — / — |

## LAGPeR 消融差值（R1 / mAP 百分點）

| 比較 | AG | GA | GAG |
|---|---|---|---|
| 預訓練組合與 LR | — / — | — / — | — / — |
| 4 vs 8 Experts | — / — | — / — | — / — |
| E6−PV4 | — / — | — / — | — / — |
| E7−PV4 | — / — | — / — | — / — |
| Full−E7 | — / — | — / — | — / — |
| Full−E6 | — / — | — / — | — / — |
| 交互作用 | — / — | — / — | — / — |
| Frozen Full−Frozen PV8 | — / — | — / — | — / — |
| Frozen PV8−PV8 | — / — | — / — | — / — |
| Frozen Full−Full | — / — | — / — | — / — |

## 後處理附表

| 模型 | 方法 | 每協議 Rank-1 / mAP 與檢索時間 |
|---|---|---|
| C-R0 | plain | ALL — · AG — · GG — · AA — |
| C-R0 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-R0 | reranking | ALL — · AG — · GG — · AA — |
| C-F-PV8 | plain | ALL — · AG — · GG — · AA — |
| C-F-PV8 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-PV8 | reranking | ALL — · AG — · GG — · AA — |
| C-F-PV4 | plain | ALL — · AG — · GG — · AA — |
| C-F-PV4 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-PV4 | reranking | ALL — · AG — · GG — · AA — |
| C-F-E6 | plain | ALL — · AG — · GG — · AA — |
| C-F-E6 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-E6 | reranking | ALL — · AG — · GG — · AA — |
| C-F-E7 | plain | ALL — · AG — · GG — · AA — |
| C-F-E7 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-E7 | reranking | ALL — · AG — · GG — · AA — |
| C-F-FULL | plain | ALL — · AG — · GG — · AA — |
| C-F-FULL | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-FULL | reranking | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | plain | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | reranking | ALL — · AG — · GG — · AA — |
| C-Z-FULL | plain | ALL — · AG — · GG — · AA — |
| C-Z-FULL | alpha_qe | ALL — · AG — · GG — · AA — |
| C-Z-FULL | reranking | ALL — · AG — · GG — · AA — |
| L-R0 | plain | AG — · GA — · GAG — |
| L-R0 | alpha_qe | AG — · GA — · GAG — |
| L-R0 | reranking | AG — · GA — · GAG — |
| L-F-PV8 | plain | AG — · GA — · GAG — |
| L-F-PV8 | alpha_qe | AG — · GA — · GAG — |
| L-F-PV8 | reranking | AG — · GA — · GAG — |
| L-F-PV4 | plain | AG — · GA — · GAG — |
| L-F-PV4 | alpha_qe | AG — · GA — · GAG — |
| L-F-PV4 | reranking | AG — · GA — · GAG — |
| L-F-E6 | plain | AG — · GA — · GAG — |
| L-F-E6 | alpha_qe | AG — · GA — · GAG — |
| L-F-E6 | reranking | AG — · GA — · GAG — |
| L-F-E7 | plain | AG — · GA — · GAG — |
| L-F-E7 | alpha_qe | AG — · GA — · GAG — |
| L-F-E7 | reranking | AG — · GA — · GAG — |
| L-F-FULL | plain | AG — · GA — · GAG — |
| L-F-FULL | alpha_qe | AG — · GA — · GAG — |
| L-F-FULL | reranking | AG — · GA — · GAG — |
| L-Z-PV8 | plain | AG — · GA — · GAG — |
| L-Z-PV8 | alpha_qe | AG — · GA — · GAG — |
| L-Z-PV8 | reranking | AG — · GA — · GAG — |
| L-Z-FULL | plain | AG — · GA — · GAG — |
| L-Z-FULL | alpha_qe | AG — · GA — · GAG — |
| L-Z-FULL | reranking | AG — · GA — · GAG — |

## 效率

| 模型 | 共同硬體 | 視角 | Total | Trainable | GFLOPs | Latency (ms) | GPU |
|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — |

## 歷史研究

| 模型 | 來源 | 協議 | 方法 | R1 | mAP | 證據 |
|---|---|---|---|---|---|---|
| C-P-E3 | local | AA | aqe | 91.57 | 89.94 | IMPORTED |
| C-P-E3 | local | AA | plain | 89.96 | 84.64 | IMPORTED |
| C-P-E3 | local | AA | reranking | 90.36 | 88.13 | IMPORTED |
| C-P-E3 | local | AG | aqe | 88.80 | 89.65 | IMPORTED |
| C-P-E3 | local | AG | plain | 90.00 | 85.99 | IMPORTED |
| C-P-E3 | local | AG | reranking | 89.60 | 89.89 | IMPORTED |
| C-P-E3 | local | ALL | aqe | 93.60 | 92.15 | IMPORTED |
| C-P-E3 | local | ALL | plain | 93.40 | 87.77 | IMPORTED |
| C-P-E3 | local | ALL | reranking | 94.00 | 93.33 | IMPORTED |
| C-P-E3 | local | GG | aqe | 96.00 | 95.12 | IMPORTED |
| C-P-E3 | local | GG | plain | 96.80 | 92.85 | IMPORTED |
| C-P-E3 | local | GG | reranking | 96.80 | 95.50 | IMPORTED |
| C-P-E4 | local | AA | aqe | 91.97 | 90.03 | IMPORTED |
| C-P-E4 | local | AA | plain | 90.76 | 84.53 | IMPORTED |
| C-P-E4 | local | AA | reranking | 91.16 | 88.27 | IMPORTED |
| C-P-E4 | local | AG | aqe | 88.80 | 89.19 | IMPORTED |
| C-P-E4 | local | AG | plain | 90.40 | 85.74 | IMPORTED |
| C-P-E4 | local | AG | reranking | 90.80 | 90.40 | IMPORTED |
| C-P-E4 | local | ALL | aqe | 94.20 | 92.42 | IMPORTED |
| C-P-E4 | local | ALL | plain | 93.80 | 87.72 | IMPORTED |
| C-P-E4 | local | ALL | reranking | 94.00 | 93.24 | IMPORTED |
| C-P-E4 | local | GG | aqe | 95.60 | 95.21 | IMPORTED |
| C-P-E4 | local | GG | plain | 96.40 | 92.85 | IMPORTED |
| C-P-E4 | local | GG | reranking | 96.40 | 95.47 | IMPORTED |
| C-P-E5 | local | AA | plain | 89.96 | 84.15 | IMPORTED |
| C-P-E5 | local | AG | plain | 90.00 | 85.88 | IMPORTED |
| C-P-E5 | local | ALL | plain | 93.40 | 87.72 | IMPORTED |
| C-P-E5 | local | GG | plain | 96.40 | 92.81 | IMPORTED |
| C-P-E6 | local | AA | plain | 91.97 | 84.83 | IMPORTED |
| C-P-E6 | local | AG | plain | 91.20 | 86.33 | IMPORTED |
| C-P-E6 | local | ALL | plain | 94.20 | 87.91 | IMPORTED |
| C-P-E6 | local | GG | plain | 96.40 | 92.98 | IMPORTED |
| C-P-E7 | local | AA | plain | 90.76 | 84.55 | IMPORTED |
| C-P-E7 | local | AG | plain | 90.00 | 86.40 | IMPORTED |
| C-P-E7 | local | ALL | plain | 93.80 | 88.05 | IMPORTED |
| C-P-E7 | local | GG | plain | 96.00 | 93.03 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | base | 94.00 | 87.88 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | flip | 94.00 | 88.46 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.2 a=0.5 (agree 74%) | 93.80 | 87.89 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.2 a=1.0 (agree 74%) | 94.20 | 87.61 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.25 a=0.5 (agree 83%) | 94.00 | 87.90 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.25 a=1.0 (agree 83%) | 94.00 | 87.61 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.3 a=0.5 (agree 86%) | 94.00 | 87.91 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.3 a=1.0 (agree 86%) | 94.20 | 87.64 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | cam-center a=0.5 | 94.00 | 88.09 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | cam-center a=1.0 | 94.60 | 87.89 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=1 alpha=1.0 | 94.00 | 92.05 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=1 alpha=3.0 | 94.20 | 92.07 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=2 alpha=1.0 | 93.60 | 92.33 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=2 alpha=3.0 | 93.60 | 92.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=3 alpha=1.0 | 93.60 | 92.54 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=3 alpha=3.0 | 93.80 | 92.67 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | base | 89.60 | 86.00 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | flip | 90.00 | 86.69 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.2 a=0.5 (agree 76%) | 91.20 | 86.13 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.2 a=1.0 (agree 76%) | 90.00 | 85.83 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.25 a=0.5 (agree 83%) | 90.80 | 86.09 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.25 a=1.0 (agree 83%) | 90.00 | 85.89 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.3 a=0.5 (agree 84%) | 90.80 | 86.17 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.3 a=1.0 (agree 84%) | 90.00 | 85.97 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | cam-center a=0.5 | 90.80 | 86.03 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | cam-center a=1.0 | 90.00 | 85.80 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=1 alpha=1.0 | 89.20 | 89.74 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=1 alpha=3.0 | 89.20 | 89.76 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=2 alpha=1.0 | 88.80 | 89.70 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=2 alpha=3.0 | 88.80 | 89.92 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=3 alpha=1.0 | 89.60 | 89.67 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=3 alpha=3.0 | 89.60 | 89.65 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | base | 91.16 | 84.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | flip | 90.36 | 85.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.2 a=0.5 (agree 71%) | 90.76 | 84.42 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.2 a=1.0 (agree 71%) | 91.16 | 84.28 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.25 a=0.5 (agree 84%) | 91.16 | 84.54 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.25 a=1.0 (agree 84%) | 90.76 | 84.06 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.3 a=0.5 (agree 91%) | 90.76 | 84.52 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.3 a=1.0 (agree 91%) | 90.36 | 83.87 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | cam-center a=0.5 | 91.57 | 84.82 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | cam-center a=1.0 | 91.97 | 84.67 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=1 alpha=1.0 | 89.56 | 88.75 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=1 alpha=3.0 | 89.96 | 88.78 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=2 alpha=1.0 | 91.16 | 89.47 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=2 alpha=3.0 | 91.57 | 89.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=3 alpha=1.0 | 90.76 | 89.31 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=3 alpha=3.0 | 91.16 | 89.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | base | 96.80 | 92.98 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | flip | 97.20 | 93.50 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.2 a=0.5 (agree 75%) | 96.40 | 92.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.2 a=1.0 (agree 75%) | 96.40 | 92.70 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.25 a=0.5 (agree 82%) | 96.40 | 92.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.25 a=1.0 (agree 82%) | 96.40 | 92.70 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.3 a=0.5 (agree 83%) | 96.40 | 92.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.3 a=1.0 (agree 83%) | 96.40 | 92.65 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | cam-center a=0.5 | 96.40 | 93.06 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | cam-center a=1.0 | 96.40 | 92.90 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=1 alpha=1.0 | 97.20 | 95.62 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=1 alpha=3.0 | 97.20 | 95.65 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=2 alpha=1.0 | 96.40 | 95.45 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=2 alpha=3.0 | 96.40 | 95.46 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=3 alpha=1.0 | 96.40 | 95.42 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=3 alpha=3.0 | 96.40 | 95.43 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | base | 94.00 | 87.88 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k2 a3 | 93.60 | 92.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | rerank k1=20 k2=6 l=0.3 | 94.60 | 93.76 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe -> rerank k1=20 k2=6 l=0.3 | 93.00 | 92.82 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe -> rerank k1=10 k2=6 l=0.3 | 92.60 | 91.69 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | base | 89.60 | 86.00 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k2 a3 | 88.80 | 89.92 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | rerank k1=20 k2=6 l=0.3 | 90.40 | 90.03 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe -> rerank k1=20 k2=6 l=0.3 | 89.60 | 89.23 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe -> rerank k1=10 k2=6 l=0.3 | 89.60 | 90.04 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | base | 91.16 | 84.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k2 a3 | 91.57 | 89.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | rerank k1=20 k2=6 l=0.3 | 90.76 | 88.52 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe -> rerank k1=20 k2=6 l=0.3 | 91.16 | 88.43 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe -> rerank k1=10 k2=6 l=0.3 | 90.76 | 88.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | base | 96.80 | 92.98 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k2 a3 | 96.40 | 95.46 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | rerank k1=20 k2=6 l=0.3 | 96.80 | 95.62 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe -> rerank k1=20 k2=6 l=0.3 | 96.80 | 94.62 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe -> rerank k1=10 k2=6 l=0.3 | 96.80 | 95.44 | IMPORTED |
| C-P-JX8 | peer | ALL | plain | 90.80 | 80.55 | REPORTED_ONLY |
| C-P-JX8 | peer | AG | plain | 85.20 | 78.55 | REPORTED_ONLY |
| C-P-JX8 | peer | AA | plain | 81.53 | 74.78 | REPORTED_ONLY |
| C-P-JX8 | peer | GG | plain | 95.20 | 89.41 | REPORTED_ONLY |
| C-P-JX8 | peer | ALL | plain | 90.80 | 81.55 | REPORTED_ONLY |
| C-P-JX8 | peer | AG | plain | 86.40 | 79.91 | REPORTED_ONLY |
| C-P-JX8 | peer | AA | plain | 82.73 | 76.16 | REPORTED_ONLY |
| C-P-JX8 | peer | GG | plain | 95.60 | 89.84 | REPORTED_ONLY |
| expert_input_fix | peer | ALL | plain | 92.00 | 82.42 | REPORTED_ONLY |
| expert_input_fix | peer | AG | plain | 87.20 | 81.06 | REPORTED_ONLY |
| expert_input_fix | peer | AA | plain | 85.14 | 77.57 | REPORTED_ONLY |
| expert_input_fix | peer | GG | plain | 95.60 | 90.38 | REPORTED_ONLY |
| expert_attn_v2 | peer | ALL | plain | 89.60 | 79.33 | REPORTED_ONLY |
| expert_attn_v2 | peer | AG | plain | 84.40 | 77.56 | REPORTED_ONLY |
| expert_attn_v2 | peer | AA | plain | 80.32 | 73.60 | REPORTED_ONLY |
| expert_attn_v2 | peer | GG | plain | 94.80 | 88.83 | REPORTED_ONLY |
| router_v3 | peer | ALL | plain | 91.40 | 81.66 | REPORTED_ONLY |
| router_v3 | peer | AG | plain | 86.00 | 79.84 | REPORTED_ONLY |
| router_v3 | peer | AA | plain | 83.13 | 75.94 | REPORTED_ONLY |
| router_v3 | peer | GG | plain | 94.80 | 89.99 | REPORTED_ONLY |
| pcl_p1 | peer | ALL | plain | 92.60 | 83.93 | REPORTED_ONLY |
| pcl_p1 | peer | AG | plain | 87.60 | 82.77 | REPORTED_ONLY |
| pcl_p1 | peer | AA | plain | 84.74 | 78.17 | REPORTED_ONLY |
| pcl_p1 | peer | GG | plain | 95.60 | 91.05 | REPORTED_ONLY |
| experts4_p3 | peer | ALL | plain | 92.00 | 82.87 | REPORTED_ONLY |
| experts4_p3 | peer | AG | plain | 88.80 | 81.92 | REPORTED_ONLY |
| experts4_p3 | peer | AA | plain | 83.13 | 77.30 | REPORTED_ONLY |
| experts4_p3 | peer | GG | plain | 95.60 | 90.48 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | ALL | plain | 77.20 | 61.17 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | AG | plain | 69.20 | 57.93 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | AA | plain | 64.26 | 54.27 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | GG | plain | 86.40 | 77.21 | REPORTED_ONLY |
| C-P-PV8 | peer | ALL | plain | 94.40 | 87.91 | REPORTED_ONLY |
| C-P-PV8 | peer | AG | plain | 89.20 | 86.05 | REPORTED_ONLY |
| C-P-PV8 | peer | AA | plain | 90.36 | 84.47 | REPORTED_ONLY |
| C-P-PV8 | peer | GG | plain | 96.80 | 92.89 | REPORTED_ONLY |
| personvit_v1 | peer | ALL | plain | 94.20 | 88.02 | REPORTED_ONLY |
| personvit_v1 | peer | AG | plain | 89.20 | 86.00 | REPORTED_ONLY |
| personvit_v1 | peer | AA | plain | 89.96 | 84.46 | REPORTED_ONLY |
| personvit_v1 | peer | GG | plain | 96.80 | 93.09 | REPORTED_ONLY |
| personvit_pcl | peer | ALL | plain | 94.20 | 87.99 | REPORTED_ONLY |
| personvit_pcl | peer | AG | plain | 89.20 | 86.12 | REPORTED_ONLY |
| personvit_pcl | peer | AA | plain | 90.76 | 84.34 | REPORTED_ONLY |
| personvit_pcl | peer | GG | plain | 96.40 | 92.86 | REPORTED_ONLY |
| light_l1 | peer | ALL | plain | 92.00 | 85.27 | REPORTED_ONLY |
| light_l1 | peer | AG | plain | 91.60 | 83.92 | REPORTED_ONLY |
| light_l1 | peer | AA | plain | 86.75 | 81.90 | REPORTED_ONLY |
| light_l1 | peer | GG | plain | 95.60 | 91.27 | REPORTED_ONLY |
| light_l2 | peer | ALL | plain | 93.40 | 87.62 | REPORTED_ONLY |
| light_l2 | peer | AG | plain | 90.00 | 85.53 | REPORTED_ONLY |
| light_l2 | peer | AA | plain | 88.35 | 84.22 | REPORTED_ONLY |
| light_l2 | peer | GG | plain | 95.60 | 92.88 | REPORTED_ONLY |
| light_l3 | peer | ALL | plain | 93.80 | 87.52 | REPORTED_ONLY |
| light_l3 | peer | AG | plain | 89.20 | 85.67 | REPORTED_ONLY |
| light_l3 | peer | AA | plain | 90.76 | 84.50 | REPORTED_ONLY |
| light_l3 | peer | GG | plain | 96.40 | 92.72 | REPORTED_ONLY |

## Model Zoo

| 模型 | 權重 | 大小 | SHA256 |
|---|---|---|---|
| C-R0 | Pending | — | — |
| C-F-PV8 | Pending | — | — |
| C-F-PV4 | Pending | — | — |
| C-F-E6 | Pending | — | — |
| C-F-E7 | Pending | — | — |
| C-F-FULL | Pending | — | — |
| C-Z-PV8 | Pending | — | — |
| C-Z-FULL | Pending | — | — |
| L-R0 | Pending | — | — |
| L-F-PV8 | Pending | — | — |
| L-F-PV4 | Pending | — | — |
| L-F-E6 | Pending | — | — |
| L-F-E7 | Pending | — | — |
| L-F-FULL | Pending | — | — |
| L-Z-PV8 | Pending | — | — |
| L-Z-FULL | Pending | — | — |

## 專案完整性

| 項目 | 狀態 |
|---|---|
| 正式資料稽核 | CARGO 已核對官方 train 51,451 張／2,500 ID／200 步。完整測試稽核和 LAGPeR 資料待補。 |
| 四項跨模型診斷 | 待正式模型 |
| 七協議檢索圖 | 待正式模型及圖片散布許可 |
| 共同硬體 benchmark | 待 E120 及共同硬體 |
| GitHub/HF 真實測試 | 本機 Git 雙客戶端和 HF 公開測試檔匿名驗證已通過。目標 repo 和權限待確認。 |
| GPT 論文資料包 | 初始化版，正式數據待驗收 |
| 乾淨 clone 與繳交 | 待發布與完整實驗 |


## 固定訓練條件

CARGO 使用完整官方 train，B256、4 instances/ID、預期 200 steps/epoch、prompt 16。LAGPeR B128、8 instances/ID、prompt 8，實際步數待合法完整資料核對。兩資料集均為 120 epochs、seed0、SGD LR 0.008、momentum 0.9、warmup 2000、cosine、weight decay 0.0001、Expert Top-2、Graph Top-64、AMP、AC。PV pretrained LR 乘 0.2，Frozen encoder 排出 optimizer。正式訓練每 2 epochs 儲存，僅保留最新 checkpoint，完訓保留 E120。模型 E6/E7 開關與全部固定參數見 [實驗計畫](EXPERIMENT_PLAN.md)。

## 重現 Quickstart

取得新工作區和合法資料，依 [環境](ENVIRONMENT.md) 配置 Python／PyTorch。權重公開後檢查 Model Zoo。

LAGPeR 由使用者從課程 Moodle 手動下載及解壓，工作區讀取設定的本機路徑。

```text
python scripts/download_weights.py --dataset CARGO --model M06
python scripts/workspace.py reproduce --id C-F-FULL --dataset-root <CARGO> --output <output>
```

重現輸出為 Plain、αQE、RR 每協議 Rank-1、mAP、樣本數與成本。Published 的口徑差異見 [來源](docs/SOURCES.md)。引用請使用 [文獻資料](report/references.bib)。
