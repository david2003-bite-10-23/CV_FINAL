# ViSA 空地行人重辨識

## 題目與課程目標

以 CVPR 2026 ViSA 為基礎，檢驗逐層視角去偏、對抗式視角監督與跨域對齊。保留官方復現、控制組、消融、凍結對照、共同效能及成功／失敗檢索圖。 [論文與來源](docs/SOURCES.md)

## 正式訓練 Checklist

新版一般組已開放認領與訓練。新版 Frozen 組等待 F15 驗收。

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
| M14 Proposed (`C-F-AFM-GRL-ALIGN`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M15 w/o AFM (fixed subtraction) (`C-F-NOAFM`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M16 w/o GRL (`C-F-NOGRL`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M17 w/o Alignment (`C-F-NOALIGN`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M18 Frozen ViSA PV8 (`C-Z-VISA-E240`) | 否 | — | BLOCKED_AUDIT | 0 | ☐ | ☐ |
| M19 Frozen Proposed (`C-Z-AFM-GRL-ALIGN`) | 否 | — | BLOCKED_AUDIT | 0 | ☐ | ☐ |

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
| M14 Proposed (`L-F-AFM-GRL-ALIGN`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M15 w/o AFM (fixed subtraction) (`L-F-NOAFM`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M16 w/o GRL (`L-F-NOGRL`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M17 w/o Alignment (`L-F-NOALIGN`) | 是 | — | READY_FOR_USER_RUN | 0 | ☐ | ☐ |
| M18 Frozen ViSA PV8 (`L-Z-VISA-E240`) | 否 | — | BLOCKED_AUDIT | 0 | ☐ | ☐ |
| M19 Frozen Proposed (`L-Z-AFM-GRL-ALIGN`) | 否 | — | BLOCKED_AUDIT | 0 | ☐ | ☐ |

## 原始 ViSA

VAB 產生 G 與 V，ETGM 路由 Shared／Aerial／Ground Experts，DLFM 聚合局部資訊。原生特徵串接後以 cosine 排名。CARGO 論文 A↔G 與原始程式單向 A→G 分列。 [官方版本與差異](docs/SOURCES.md)

## 資料集與受控 Baseline

CARGO 官方 ALL／AG／GG／AA，LAGPeR 官方 AG／GA／GAG。LAGPeR 的官方 JX8 Top-3 與團隊 Top-2 使用各自的既有 run。兩組 PersonViT 控制沿用 E240 和各資料集原生網格。

## 前期分析與研究動機

| 模型 | ALL | AG | AA | GG | 來源 |
|---|---|---|---|---|---|
| JX8（seed 0） | 90.80 / 80.55 | 85.20 / 78.55 | 81.53 / 74.78 | 95.20 / 89.41 | [上游摘要](history/peer/results/val/pilot_ep20_summary.md) |
| PV8 | 94.40 / 87.91 | 89.20 / 86.05 | 90.36 / 84.47 | 96.80 / 92.89 | [上游摘要](history/peer/results/val/pilot_ep20_summary.md) |
| PV4 | 94.00 / 87.88 | 89.60 / 86.00 | 91.16 / 84.60 | 96.80 / 92.98 | [結果檔](history/peer/results/val/posthoc_variants_personvit_experts4.json) |
| PV4 + E6 | 94.20 / 87.91 | 91.20 / 86.33 | 91.97 / 84.83 | 96.40 / 92.98 | [結果檔](history/local/C-P-E6/val/E020_ALL_plain.json) |
| PV4 + E7 | 93.80 / 88.05 | 90.00 / 86.40 | 90.76 / 84.55 | 96.00 / 93.03 | [結果檔](history/local/C-P-E7/val/E020_ALL_plain.json) |

<!-- etgm-usage:begin -->

## ETGM Expert 使用率與容量決策

對 CARGO（51,451 張）與 LAGPeR（40,770 張）的官方 train 來源全量影像，統計三份原生 8/8/8、Top-2 E120 權重的真實選擇與混合係數。依 fitting 派送次數排序，於 held-out 計算保留派送占比（Slot）與兩個 Expert 均保留的影像比例（Pair）。

**R1** 要求 Slot ≥90%。**R2** 同時要求 Pair ≥85%。85% 是觀察 LAGPeR 後增加的探索門檻。下表使用固定 fitting 排序，列出 held-out 達標的最小 E（至少 2）。

| 權重 | R1 S/A/G | R2 S/A/G | R2 Slot（%） | R2 Pair（%） |
| --- | --- | --- | --- | --- |
| CARGO JX8 (C-R0) | 6/2/2 | **6/2/2** | 96.40 / 98.83 / 98.95 | 92.80 / 97.67 / 97.90 |
| CARGO PV8 (exploratory) (C02) | 6/2/2 | **6/2/2** | 92.55 / 99.73 / 97.60 | 85.09 / 99.46 / 95.20 |
| LAGPeR JX8 (L-R0) | 7/4/6 | **7/4/7** | 95.76 / 93.40 / 97.68 | 91.51 / 86.80 / 95.36 |

| 關鍵比較 | E | Slot（%） | Pair（%） | R2 |
| --- | --- | --- | --- | --- |
| C-R0 shared | 5 | 87.0378 | 74.0755 | 未達標 |
| C-R0 shared | 6 | 96.4005 | 92.8009 | 達標 |
| L-R0 ground | 6 | 92.0199 | 84.0398 | 未達標 |
| L-R0 ground | 7 | 97.6778 | 95.3557 | 達標 |

C-R0 Shared 的 5E 在歷史 held-out 自排序為 89.9685%，在 fitting 固定排序則為 87.0378%。兩種皆未達 90%。

![三組在 held-out 的累積派送覆蓋率](research/etgm_usage_allocation/figures/coverage_by_group.svg)

![關鍵容量的 Slot、Pair 與混合權重覆蓋](research/etgm_usage_allocation/figures/pair_weight_tradeoff.svg)

![Full 的逐影像 Top-1 與 Top-2 gate weight](research/etgm_usage_allocation/figures/rank_weight_comparison.svg)

**設計候選為 CARGO 6/2/2、LAGPeR 7/4/7。** LAGPeR Ground 在 6E 已達派送門檻，完整配對仍低於 85%。C02 的 View Token LR 不合規，且其 fitting Shared 的 R2 選到 **7E**，held-out 描述性最小值是 **6E**。L-R0 的警告來自 Shared 鄰接容量接近門檻。診斷使用 train 來源，正式 ReID 效能仍待獨立驗證。

[完整研究與圖表](research/etgm_usage_allocation/README.md) · [決策與敏感度](research/etgm_usage_allocation/DECISION.md) · [程式與重現](research/etgm_usage_allocation/reproduce.ps1) · [CSV 數據](research/etgm_usage_allocation/data/) · [原始報告與警告](research/etgm_usage_allocation/PROVENANCE.md)

<!-- etgm-usage:end -->

## CARGO Patch 與 Token 消融

PV4 E120 在正式訓練看過的 5,084 張 Pilot 影像上做固定權重推論。分數以 ALL Plain Rank-1／mAP（%）表示。

| 實驗 | 主要觀察 |
|---|---|
| [Patch 重要性](research/sgps_offline/results/patch-and-token-ablation/REPORT.md) | 原生、隨機與最低分 Top-64 的完整 embedding mAP 差異小於 0.002 個百分點。語意融合 α=0.1 將 INV／SPE 共選率由 46.66% 降到 43.56%。 |
| [Global／Local Token](research/sgps_offline/results/patch-and-token-ablation/REPORT.md) | 完整 embedding 100.00／99.75，Global 100.00／99.66，Local 原生選取 100.00／99.76。 |
| [Global Token 2×2](research/sgps_offline/results/global-token-2x2/REPORT.md) | 原生 g、g−v、BN(g)、BN(g−v) 的 mAP 分別為 95.78、99.78、92.21、99.66。G02／G04 官方測試待完成。 |

**SRCPS** 在 260 張 CARGO 訓練樣本上保留各分支 Top-48，INV／SPE 平均共選由 32.49 降至 28.49 個。M04 E120 官方測試 ALL Plain 為 **72.76／68.55**。 [SRCPS 結果、診斷與程式](research/srcps/README.md)

[SGPS 程式與重現方式](research/sgps_offline/README.md) · [α 掃描](research/sgps_offline/results/patch-alpha-sweep/REPORT.md) · [Patch 共選圖表](research/sgps_offline/results/REPORT.md)

### VAB Only E20 A/B/C/D

在 CARGO 候選驗證集的 5,084 張影像上重現 G12。ALL Rank-1／mAP 為 **93.80／86.77**，AG 為 **90.00／85.16**。G12 是四個協議中表現最佳的 G 層。固定 20% 的 AG 融合中，最佳 Patch 的 mAP 變化為 **−0.416 pp**，最佳較早 Global 為 **+0.011 pp**。

推論干預 C04 停用全部扣除時，AG mAP 變化為 **+0.371 pp**。這是同一權重、同一候選切分上的干預結果。 [完整數據](research/vab_only_pilot/results/abcd-e020/REPORT.md) · [程式與重現方式](research/vab_only_pilot/ABCD.md)



## Proposed 方法

```mermaid
flowchart LR
 I[影像] --> E[PersonViT 與 VAB]
 E --> A["12 次共享 V-only AFM"]
 A --> H["H：最後 AFM 後的 G′"]
 H --> M[跨域 Mapper]
 M --> F["F：pre-BN 768d"]
 H --> D[Intra Loss]
 H --> R[GRL 與 View CE]
 F --> C[跨域 GCPA]
 F --> P[Plain cosine]
```

最終 V 保留一般 View CE。移除 AFM 的組別恢復原版固定減法，移除 Alignment 的組別以 H 檢索。

## 固定訓練條件

120 epochs，SGD，cosine，warmup 2,000，seed 0，AC 與 AMP 強制開啟。CARGO B256／200 steps，LAGPeR B128／318 steps。可訓練的 PersonViT encoder 與 View Tokens 用 0.0016，AFM、GRL、Mapper 與 ReID heads 用 0.008。固定 E120 後評估完整官方測試集。新方法輸出 pre-BN 768d，原 ViSA 沿用 native readout。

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
| LAGPeR | [ViSA published（Table 4）](https://arxiv.org/html/2605.18192v1) | — | 41.37 / 30.42 | — | — | 35.06 / 33.59 | 25.61 / 20.31 |
| LAGPeR | M00 Official JX8 Top-3 | — | 40.64 / 29.49 | — | — | 33.95 / 32.52 | 22.52 / 18.19 |
| LAGPeR | M02 PV8 | — | 68.78 / 54.13 | — | — | 57.09 / 55.99 | 47.21 / 40.04 |
| LAGPeR | M01 JX8 | — | 39.63 / 29.05 | — | — | 34.01 / 32.42 | 22.72 / 18.30 |
| LAGPeR | M03 PV4 | — | 69.30 / 54.10 | — | — | 57.94 / 56.40 | 47.01 / 40.06 |
| LAGPeR | M04 E6 SRCPS | — | 69.73 / 54.10 | — | — | 57.94 / 56.38 | 47.05 / 40.00 |
| LAGPeR | M05 P04 DMGF V2 | — | 69.24 / 54.14 | — | — | 57.75 / 56.36 | 46.65 / 39.98 |
| LAGPeR | M12 PersonViT Asym 7/4/7 | — | 69.47 / 54.08 | — | — | 57.91 / 56.33 | 47.05 / 39.99 |
| LAGPeR | M13 Parts + View-Adv | — | 69.73 / 55.15 | — | — | 58.80 / 56.88 | 48.88 / 41.77 |

### 新版正式 Plain

固定 E120 後填入官方測試結果。— 代表尚無結果或該資料集無此協議。

| 資料集 | 模型 | ALL | AG | GG | AA | GA | GAG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CARGO | M14 Proposed | — | — | — | — | — | — |
| CARGO | M15 w/o AFM (fixed subtraction) | — | — | — | — | — | — |
| CARGO | M16 w/o GRL | — | — | — | — | — | — |
| CARGO | M17 w/o Alignment | — | — | — | — | — | — |
| CARGO | M18 Frozen ViSA PV8 | — | — | — | — | — | — |
| CARGO | M19 Frozen Proposed | — | — | — | — | — | — |
| LAGPeR | M14 Proposed | — | — | — | — | — | — |
| LAGPeR | M15 w/o AFM (fixed subtraction) | — | — | — | — | — | — |
| LAGPeR | M16 w/o GRL | — | — | — | — | — | — |
| LAGPeR | M17 w/o Alignment | — | — | — | — | — | — |
| LAGPeR | M18 Frozen ViSA PV8 | — | — | — | — | — | — |
| LAGPeR | M19 Frozen Proposed | — | — | — | — | — | — |

## 三模組消融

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

| 資料集 | 實驗 | 變體 | 驗收 |
| --- | --- | --- | --- |
| CARGO | C-Z-VISA-E240 | Frozen ViSA PV8 | BLOCKED_AUDIT |
| CARGO | C-Z-AFM-GRL-ALIGN | Frozen Proposed | BLOCKED_AUDIT |
| LAGPeR | L-Z-VISA-E240 | Frozen ViSA PV8 | BLOCKED_AUDIT |
| LAGPeR | L-Z-AFM-GRL-ALIGN | Frozen Proposed | BLOCKED_AUDIT |

## 機制診斷與成功／失敗檢索圖

保留原生 cosine 的圖像展示。前期資料見上方來源，正式新方法圖與機制診斷待 E120。

## 獨立 Efficiency Table

任務 `EFFICIENCY-CANONICAL`，benchmark 硬體及負責人待分配。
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

## 可重現性與限制

單一 seed。基準組與新方法可能有 readout 與來源差異。新版一般組啟動時仍會檢查資料、初始化權重與 CUDA。
[v3 規格](docs/specs/ViSA_Final_Locked_Implementation_Spec_v3.md) · [環境](ENVIRONMENT.md) · [操作入口](docs/FINAL_V3_MIGRATION.md) · [正式報告索引](report/FINAL_V3.md)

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

### 可直接複製的 Prompt

```text
閱讀 README、正式報告與來源紀錄。依資料集整理原版 ViSA、Proposed、消融和 Frozen 的 Plain 結果，保留原始協議並標註缺項。
```
