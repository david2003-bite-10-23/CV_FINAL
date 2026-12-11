# ViSA 空地行人重辨識

## 題目與課程目標

以 CVPR 2026 ViSA 為基礎，檢驗逐層視角去偏、對抗式視角監督與跨域對齊。保留官方復現、控制組、消融、凍結對照、共同效能及成功／失敗檢索圖。 [論文與來源](docs/SOURCES.md)

## 正式訓練 Checklist

沿用既有認領與訓練進度。新版可認領條件見下節；歷史 Frozen ViSA 仍遵循[正規化 Triplet 修訂](docs/specs/FROZEN_NORMALIZED_TRIPLET.md)。

### 正式 1536D 訓練認領

本版採用 Global／Local post-BN 1536D 串接。開放狀態由已審核的實體 batch 證據與遠端 registry 決定。
[設定、認領、前置驗收與續訓指令](docs/FINAL_1536_OPERATIONS.md)

| 資料集 | 實驗 ID | 方法 | 負責人 | 狀態 | Epoch／維度 | Code ref | 認領入口 | 正式結果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CARGO | C-F-1536-FULL | Proposed 1536D | — | BLOCKED | 0/120 · 1536D | main / 固定 training commit | — | — |
| LAGPeR | L-F-1536-FULL | Proposed 1536D | — | BLOCKED | 0/120 · 1536D | main / 固定 training commit | — | — |

### CARGO

| 模型／任務 | 是否可以認領 | 負責人 | 狀態 | Epoch | 完訓 | 驗收 |
| --- | --- | --- | --- | --- | --- | --- |
| M01 JX8 (`C-R0`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M02 PV8 (`C-F-PV8`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M03 PV4 (`C-F-PV4`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M04 E6 SRCPS (`C-F-E6`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M05 P04 DMGF V2 (`C-F-E7`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M10 PV4 Asym 6/2/2 (`C-F-PV622`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M13 Parts + View-Adv (`C-F-PARTS`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M14 Proposed (`C-F-AFM-GRL-ALIGN`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M15 w/o AFM (fixed subtraction) (`C-F-NOAFM`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M16 w/o GRL (`C-F-NOGRL`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M17 w/o Alignment (`C-F-NOALIGN`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M18 Frozen ViSA PV8 (`C-Z-VISA-E240`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M19 Frozen Proposed (`C-Z-AFM-GRL-ALIGN`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M20 Proposed 1536D (`C-F-1536-FULL`) | 否 | — | BLOCKED | 0 | ☐ | ☐ |

### LAGPeR

| 模型／任務 | 是否可以認領 | 負責人 | 狀態 | Epoch | 完訓 | 驗收 |
| --- | --- | --- | --- | --- | --- | --- |
| M01 JX8 (`L-R0`) | 否 | david2003-bite-10-23 | RUNNING | 120 | ☑ | ☐ |
| M02 PV8 (`L-F-PV8`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M03 PV4 (`L-F-PV4`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M04 E6 SRCPS (`L-F-E6`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M05 P04 DMGF V2 (`L-F-E7`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M00 Official JX8 Top-3 (`L-R0-OFFICIAL`) | 否 | david2003-bite-10-23 | RUNNING | 120 | ☑ | ☐ |
| M12 PersonViT Asym 7/4/7 (`L-F-PV747`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M13 Parts + View-Adv (`L-F-PARTS`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M14 Proposed (`L-F-AFM-GRL-ALIGN`) | 否 | david2003-bite-10-23 | RUNNING | 120 | ☑ | ☐ |
| M15 w/o AFM (fixed subtraction) (`L-F-NOAFM`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M16 w/o GRL (`L-F-NOGRL`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M17 w/o Alignment (`L-F-NOALIGN`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M18 Frozen ViSA PV8 (`L-Z-VISA-E240`) | 否 | david2003-bite-10-23 | RUNNING | 48 | ☐ | ☐ |
| M19 Frozen Proposed (`L-Z-AFM-GRL-ALIGN`) | 否 | wyw211 | RUNNING | 120 | ☑ | ☐ |
| M20 Proposed 1536D (`L-F-1536-FULL`) | 否 | — | BLOCKED | 0 | ☐ | ☐ |

## 原始 ViSA

VAB 產生 G 與 V，ETGM 路由 Shared／Aerial／Ground Experts，DLFM 聚合局部資訊。原生特徵串接後以 cosine 排名。CARGO 論文 A↔G 與原始程式單向 A→G 分列。 [官方版本與差異](docs/SOURCES.md)

## 資料集與受控 Baseline

CARGO 官方 ALL／AG／GG／AA，LAGPeR 官方 AG／GA／GAG。LAGPeR 的官方 JX8 Top-3 與團隊 Top-2 使用各自的既有 run。兩組 PersonViT 控制沿用 E240 和各資料集原生網格。

## 正式實驗的驗證集 Pilot

CARGO train 切出的驗證集，E20 Plain Rank-1 / mAP（%）。PV4／PV4 + GRL 使用原生讀出，其餘使用 pre-BN。對應欄標示設計關聯。 [數據與來源](results/historical/v3_validation_pilots.json)

| Pilot | 對應正式組 | ALL | AG | GG | AA |
| --- | --- | --- | --- | --- | --- |
| VAB Only (G-V) | M15 | 93.80 / 86.77 | 90.00 / 85.16 | 96.00 / 92.22 | 89.96 / 83.09 |
| S14 V-only AFM | M14/M17 | 95.00 / 89.18 | 90.40 / 87.05 | 96.00 / 93.94 | 91.57 / 85.38 |
| B2 / S19A | M14/M17 | 95.20 / 89.66 | 91.60 / 87.69 | 96.40 / 94.20 | 91.16 / 85.88 |
| B4 (VD-SSM) | M14 | 95.20 / 89.67 | 91.60 / 87.60 | 96.40 / 94.12 | 91.57 / 85.92 |
| B5 (No SSM) | M14 | 95.00 / 89.68 | 91.20 / 87.59 | 96.40 / 94.06 | 91.57 / 86.07 |
| PV4 (native) | M14/M16 | 94.00 / 87.88 | 89.60 / 86.00 | 96.80 / 92.98 | 91.16 / 84.60 |
| PV4 + GRL 0.1 | M14/M16 | 93.00 / 87.95 | 90.00 / 86.38 | 96.00 / 92.92 | 89.56 / 84.14 |

## Proposed 方法

```mermaid
flowchart LR
 I[影像] --> E[PersonViT 與 VAB]
 E --> A["12 次共享 V-only AFM"]
 A --> H["H：最後 AFM 後的 G′"]
 H --> M[跨域 Mapper]
 M --> F["F：pre-BN 768d"]
 H --> D[Intra Loss]
 H --> R[GRL]
 A --> V[View CE]
 F --> C[跨域 GCPA]
 H --> L[原版 PV8 ETGM 與 DLFM]
 F --> B[Global BNNeck]
 L --> N[Local BNNeck]
 B --> J[1536D 串接與 L2]
 N --> J
 J --> P[Plain cosine]
```

CARGO 與 LAGPeR 使用同一套完整方法，各自使用本資料集的原生配置。D2 Pilot 的 pair loss 不納入正式方法。

## 固定訓練條件

120 epochs，SGD，cosine，warmup 2,000，seed 0，AC 與 AMP 強制開啟。CARGO B256／200 steps，LAGPeR B128／318 steps。可訓練的 PersonViT encoder 與 View Tokens 用 0.0016，AFM、GRL、Mapper 與 ReID heads 用 0.008。固定 E120 後評估完整官方測試集。正式方法的檢索輸出為 1536D post-BN concat。

## Main results

每格為 Rank-1 / mAP（%）。

### 歷史 Plain

| 資料集 | 模型 | ALL | AG | GG | AA | GA | GAG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CARGO | [ViSA published（Table 1）](https://arxiv.org/html/2605.18192v1) | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 | — | — |
| CARGO | M01 JX8 | 68.91 / 64.59 | 69.15 / 68.16 | 85.71 / 82.02 | 77.50 / 66.99 | — | — |
| CARGO | M02 PV8 | 74.36 / 69.31 | 76.60 / 72.38 | 88.39 / 84.95 | 85.00 / 71.22 | — | — |
| CARGO | M03 PV4 | 74.04 / 69.90 | 73.40 / 72.24 | 86.61 / 84.13 | 80.00 / 69.70 | — | — |
| CARGO | M04 E6 SRCPS | 72.76 / 68.55 | 74.47 / 71.74 | 87.50 / 83.85 | 82.50 / 69.22 | — | — |
| CARGO | M05 P04 DMGF V2 | 73.40 / 68.80 | 74.47 / 71.35 | 88.39 / 84.28 | 85.00 / 70.17 | — | — |
| CARGO | M10 PV4 Asym 6/2/2 | 74.68 / 69.55 | 74.47 / 72.87 | 88.39 / 84.71 | 85.00 / 71.87 | — | — |
| CARGO | M13 Parts + View-Adv | 78.85 / 72.35 | 77.66 / 73.62 | 86.61 / 83.91 | 75.00 / 74.19 | — | — |
| CARGO | M14 Proposed | 80.77 / 75.06 | 78.72 / 75.68 | 91.07 / 88.08 | 80.00 / 76.02 | — | — |
| CARGO | M15 w/o AFM (fixed subtraction) | 78.53 / 73.63 | 77.66 / 74.06 | 90.18 / 87.49 | 80.00 / 74.65 | — | — |
| CARGO | M16 w/o GRL | 79.81 / 74.73 | 78.72 / 75.63 | 90.18 / 88.10 | 80.00 / 76.42 | — | — |
| CARGO | M17 w/o Alignment | 80.13 / 75.42 | 76.60 / 75.01 | 90.18 / 88.61 | 80.00 / 76.35 | — | — |
| CARGO | M18 Frozen ViSA PV8 | 0.00 / 0.37 | 0.00 / 0.32 | 0.00 / 0.68 | 0.00 / 0.95 | — | — |
| CARGO | M19 Frozen Proposed | 2.88 / 3.00 | 4.26 / 4.19 | 4.46 / 5.64 | 10.00 / 6.07 | — | — |
| LAGPeR | [ViSA published（Table 4）](https://arxiv.org/html/2605.18192v1) | — | 41.37 / 30.42 | — | — | 35.06 / 33.59 | 25.61 / 20.31 |
| LAGPeR | M00 Official JX8 Top-3 | — | 40.64 / 29.49 | — | — | 33.95 / 32.52 | 22.52 / 18.19 |
| LAGPeR | M02 PV8 | — | 68.78 / 54.13 | — | — | 57.09 / 55.99 | 47.21 / 40.04 |
| LAGPeR | M01 JX8 | — | 39.63 / 29.05 | — | — | 34.01 / 32.42 | 22.72 / 18.30 |
| LAGPeR | M03 PV4 | — | 69.30 / 54.10 | — | — | 57.94 / 56.40 | 47.01 / 40.06 |
| LAGPeR | M04 E6 SRCPS | — | 69.73 / 54.10 | — | — | 57.94 / 56.38 | 47.05 / 40.00 |
| LAGPeR | M05 P04 DMGF V2 | — | 69.24 / 54.14 | — | — | 57.75 / 56.36 | 46.65 / 39.98 |
| LAGPeR | M12 PersonViT Asym 7/4/7 | — | 69.47 / 54.08 | — | — | 57.91 / 56.33 | 47.05 / 39.99 |
| LAGPeR | M13 Parts + View-Adv | — | 69.73 / 55.15 | — | — | 58.80 / 56.88 | 48.88 / 41.77 |
| LAGPeR | M14 Proposed | — | 68.75 / 53.42 | — | — | 57.94 / 55.22 | 46.29 / 39.12 |
| LAGPeR | M15 w/o AFM (fixed subtraction) | — | 69.24 / 53.72 | — | — | 56.60 / 55.13 | 46.03 / 38.66 |
| LAGPeR | M16 w/o GRL | — | 68.15 / 53.01 | — | — | 55.84 / 54.69 | 44.85 / 38.32 |
| LAGPeR | M17 w/o Alignment | — | 68.98 / 54.19 | — | — | 57.68 / 55.61 | 48.03 / 40.50 |
| LAGPeR | M19 Frozen Proposed | — | 26.40 / 17.15 | — | — | 20.62 / 19.41 | 7.78 / 6.53 |

### 新版正式 Plain

固定 E120 後填入官方測試結果。— 代表尚無結果或該資料集無此協議。

| 資料集 | 模型 | ALL | AG | GG | AA | GA | GAG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CARGO | M20 Proposed 1536D | — | — | — | — | — | — |
| LAGPeR | M20 Proposed 1536D | — | — | — | — | — | — |

## 三模組消融

歷史 v3 實驗。1536D 本次只發布 Full。

| 資料集 | 實驗 | 變體 | 驗收 |
| --- | --- | --- | --- |
| CARGO | C-F-AFM-GRL-ALIGN | Proposed | READY_FOR_USER_RUN |
| CARGO | C-F-NOAFM | w/o AFM (fixed subtraction) | READY_FOR_USER_RUN |
| CARGO | C-F-NOGRL | w/o GRL | READY_FOR_USER_RUN |
| CARGO | C-F-NOALIGN | w/o Alignment | READY_FOR_USER_RUN |
| LAGPeR | L-F-AFM-GRL-ALIGN | Proposed | READY_FOR_USER_RUN |
| LAGPeR | L-F-NOAFM | w/o AFM (fixed subtraction) | READY_FOR_USER_RUN |
| LAGPeR | L-F-NOGRL | w/o GRL | READY_FOR_USER_RUN |
| LAGPeR | L-F-NOALIGN | w/o Alignment | READY_FOR_USER_RUN |

## Frozen 比較

歷史 v3 實驗。

| 資料集 | 實驗 | 變體 | 驗收 |
| --- | --- | --- | --- |
| CARGO | C-Z-VISA-E240 | Frozen ViSA PV8 | READY_FOR_USER_RUN |
| CARGO | C-Z-AFM-GRL-ALIGN | Frozen Proposed | READY_FOR_USER_RUN |
| LAGPeR | L-Z-VISA-E240 | Frozen ViSA PV8 | READY_FOR_USER_RUN |
| LAGPeR | L-Z-AFM-GRL-ALIGN | Frozen Proposed | READY_FOR_USER_RUN |

## 機制診斷與成功／失敗檢索圖

保留原生 cosine 的圖像展示。前期資料見上方來源，正式新方法圖與機制診斷待 E120。

## 獨立 Efficiency Table

沿用 `EFFICIENCY-CANONICAL` 的既有負責人和共用硬體設定。
集中測量 Params／GFLOPs／Latency，分列 trainable、inference-active、throughput 與峰值顯存。

### CARGO 效能

| 資料集 | 實驗 | 視角 | Params | GFLOPs | Latency ms |
| --- | --- | --- | --- | --- | --- |
| CARGO | C-R0 | — | — | — | — |
| CARGO | C-F-PV8 | — | — | — | — |
| CARGO | C-F-AFM-GRL-ALIGN | — | — | — | — |
| CARGO | C-F-NOAFM | — | — | — | — |
| CARGO | C-F-NOGRL | — | — | — | — |
| CARGO | C-F-NOALIGN | — | — | — | — |
| CARGO | C-Z-VISA-E240 | — | — | — | — |
| CARGO | C-Z-AFM-GRL-ALIGN | — | — | — | — |
| CARGO | C-F-1536-FULL | — | — | — | — |

### LAGPeR 效能

| 資料集 | 實驗 | 視角 | Params | GFLOPs | Latency ms |
| --- | --- | --- | --- | --- | --- |
| LAGPeR | L-F-PV8 | — | — | — | — |
| LAGPeR | L-R0-OFFICIAL | — | — | — | — |
| LAGPeR | L-F-AFM-GRL-ALIGN | — | — | — | — |
| LAGPeR | L-F-NOAFM | — | — | — | — |
| LAGPeR | L-F-NOGRL | — | — | — | — |
| LAGPeR | L-F-NOALIGN | — | — | — | — |
| LAGPeR | L-Z-VISA-E240 | — | — | — | — |
| LAGPeR | L-Z-AFM-GRL-ALIGN | — | — | — | — |
| LAGPeR | L-F-1536-FULL | — | — | — | — |

## 可重現性與限制

單一 seed。基準組與新方法可能有 readout 與來源差異。新版一般組啟動時仍會檢查資料、初始化權重與 CUDA。
[1536D 定案](docs/specs/ViSA_Final_1536D_GitHub_Release_Codex.md) · [環境](ENVIRONMENT.md) · [操作入口](docs/FINAL_1536_OPERATIONS.md) · [歷史 v3 報告](report/FINAL_V3.md)

### 權重

| 實驗 | E120 |
| --- | --- |
| C-R0 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/030d9302434ea9aab1dad4126102c780331e6e57/CARGO/M01/242b146640844582b79d845f8c9f98cd/model.safetensors) |
| C-F-PV8 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/68865206ecadc85349d8bdb22b56d9f01c0fc5e7/CARGO/M02/759a84b70f844310a6ca03af6dc79f74/model.safetensors) |
| C-F-PV4 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/8d0aaf8a95d6fcb450449444c64ed5b4b67ddb94/CARGO/M03/af3e142ecd1341419f38f4af3498354f/model.safetensors) |
| C-F-E6 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/087d8f023f6a9dd9afab76151b117158959af1e6/CARGO/M04/2fe616a54f354f3887fe6779fe800c1a/model.safetensors) |
| C-F-E7 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/183d37f8156e1daf64227207a849aa95bab90412/CARGO/M05/8638d9148718461bbc5567383d91fe0a/model.safetensors) |
| L-R0 | [固定版本](https://huggingface.co/david012555/visa-agreid/resolve/a9151d591d065f13535a3d6964a49abd8d7bd47f/LAGPeR/M01/0bb3efb8470e4f3893131ef146e3a339/model.safetensors) |
| L-F-PV8 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/4c56d03761bca4461d1e430f8cd7181b7c103740/LAGPeR/M02/30ea51d75cb342c7ba65d8dbd4e849d9/model.safetensors) |
| L-F-PV4 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/54a1aafc61771c645b5fd9dc6a5658ad70a7e2ac/LAGPeR/M03/eb29fefa82bf4f7192f76c4fcbcc9570/model.safetensors) |
| L-F-E6 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/f111aa132dc57fc7c2c5da54f9464704812d130b/LAGPeR/M04/aebf7d0cc572461ca2b48ebb47f50ecd/model.safetensors) |
| L-F-E7 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/38b3899a41463b94c4f82a88f96aa4fcd7587513/LAGPeR/M05/8e113f008e144f34a95ab97904db3965/model.safetensors) |
| L-R0-OFFICIAL | [固定版本](https://huggingface.co/david012555/visa-agreid/resolve/283bb43168639f145d18baccdbd085e8c000070b/LAGPeR/M00/0a3872dd32a54ac78743f45b9bed361b/model.safetensors) |
| C-F-PV622 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/7b74dd242cb6463b4a90e135b872a9e528faeed2/CARGO/M10/4fbbf54f5966441b825c1bef4291ae23/model.safetensors) |
| L-F-PV747 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/e47b02a6914b497d1a083f7e62248f9bde938681/LAGPeR/M12/ae6af8560db6445da30228fc2411d600/model.safetensors) |
| C-F-PARTS | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/60cd65b31c5f6e65be1d508815c2a54e523858e7/CARGO/M13/6a69d927abc649bdb9eb186b8e29648a/model.safetensors) |
| L-F-PARTS | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/0722a37ae0872745ec64a9a70d5064303183a7a9/LAGPeR/M13/0e77349eec7945cead463c84ebb7197d/model.safetensors) |
| C-F-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/59dc83fec6054051835d3e78c390cb5195ed39f3/CARGO/M14/5640da95b919460383ccde7a384cee48/model.safetensors) |
| C-F-NOAFM | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/c71af88eece6ebf8def23d8e9f6e2e7186efd526/CARGO/M15/e0f27bbd5d104cf28b3733f92be082cf/model.safetensors) |
| C-F-NOGRL | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/f407a9103557b73c930bac9f87d7e862acbba91d/CARGO/M16/cedaf5b0543e4cbe88d4d053c8a642a8/model.safetensors) |
| C-F-NOALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/c1e607b52f394542551c555e14c8a51fdf6daac1/CARGO/M17/d48dddebc9754fadbf514b2a67103bdb/model.safetensors) |
| C-Z-VISA-E240 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/2445c1bd15c5de9512bcc00427846c1836bb8506/CARGO/M18/3c2bccafc5d04929bf2e31029983375e/model.safetensors) |
| C-Z-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/ba54aa485ee5bdc90f506a2d293226c3f655ae0c/CARGO/M19/42b9ec03de994034b8257022294aa42f/model.safetensors) |
| L-F-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/david012555/visa-agreid/resolve/d9558897397918d0dcfb4547477b869b2ec70962/LAGPeR/M14/033082c1f10c4e4aba64c31c05ed69bb/model.safetensors) |
| L-F-NOAFM | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/4ae93c8424b807cf26b9a7ce8eaa4f19df2b591e/LAGPeR/M15/2d1e6220744e4a91a6076bfc3edea594/model.safetensors) |
| L-F-NOGRL | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/b96bd874a89f07219aa62ea1f691b8bae070487f/LAGPeR/M16/d387f3a8f072487c8ae524f939c5da1c/model.safetensors) |
| L-F-NOALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/b21ed941a07ec15875fe50d487b024ee464e1f1a/LAGPeR/M17/cb30f7affb5e4dcd8a0c9e6663241950/model.safetensors) |
| L-Z-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/9e8d8c90111e0cd3deb8ecceea6653aa68b50e72/LAGPeR/M19/0bcf0dc9ab4045ad89e4e8e0f86d12b1/model.safetensors) |

### 可直接複製的 Prompt

```text
閱讀 README、正式報告與來源紀錄。依資料集整理原版 ViSA、Proposed、消融和 Frozen 的 Plain 結果，保留原始協議並標註缺項。
```
