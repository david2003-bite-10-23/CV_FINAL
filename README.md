# ViSA 空地行人重辨識

研究以空拍與地面影像進行行人重辨識。目前 M05 採用 **P04 DMGF V2**，在 ViSA 的局部圖加入 Pilot 的 RGB 與深度雙圖增強。舊 MLP/Switch 屬 Full 歷史架構，Full 已暫停認領。正式比較涵蓋 CARGO 與 LAGPeR，主結果使用 E120 的 Plain Rank-1 和 mAP。

[正式訓練 Checklist](#正式訓練-checklist) · [共同效能 Checklist](#共同效能-checklist) · [模型架構](#模型架構) · [Pilot 驗證](#相關-pilot-驗證) · [正式結果](#正式結果) · [重現指令](#重現-quickstart) · [可直接複製的 Prompt](#可直接複製的-prompt) · [論文資料包](report/REPORT_DATA.md)

完成 **0/22（0%）**。TODO 4 · RUNNING 18 · COMPLETED 0。

狀態來源 e3b5788bd78b8bfa36f683f3c003ab379849cc01，同步時間 2026-12-08T03:22:05+00:00。

## 正式訓練 Checklist

表格顯示最近一次同步的進度。☑ 完訓表示已回報 E120，正式驗收另列。更新中的任務可查 [即時認領與進度](https://github.com/david2003-bite-10-23/CV_FINAL/tree/registry-state/states)。

### CARGO

| 模型／任務 | Expert Top-K | 是否可以認領 | 負責人 | 訓練狀態 | 已回報 Epoch | 完訓 | 驗收 |
|---|---|---|---|---|---|---|---|
| M01 JX8（`C-R0`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M02 PV8（`C-F-PV8`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M03 PV4（`C-F-PV4`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M04 E6 SRCPS（`C-F-E6`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M05 P04 DMGF V2（`C-F-E7`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M06 Full（`C-F-FULL`） | 2 | 否・停用 | — | 已暫停 | 0/120 | ☐ | ☐ |
| M07 Frozen PV8（`C-Z-PV8`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M09 Frozen Full（`C-Z-FULL`） | 2 | 否・停用 | — | 已暫停 | 0/120 | ☐ | ☐ |
| M10 PV4 Asym 6/2/2（`C-F-PV622`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M13 Parts + View-Adv（`C-F-PARTS`） | — | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |

### LAGPeR

| 模型／任務 | Expert Top-K | 是否可以認領 | 負責人 | 訓練狀態 | 已回報 Epoch | 完訓 | 驗收 |
|---|---|---|---|---|---|---|---|
| M01 JX8（`L-R0`） | 2 | 否 | david2003-bite-10-23 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M02 PV8（`L-F-PV8`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M03 PV4（`L-F-PV4`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M04 E6 SRCPS（`L-F-E6`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M05 P04 DMGF V2（`L-F-E7`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M06 Full（`L-F-FULL`） | 2 | 否・停用 | — | 已暫停 | 0/120 | ☐ | ☐ |
| M07 Frozen PV8（`L-Z-PV8`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M09 Frozen Full（`L-Z-FULL`） | 2 | 否・停用 | — | 已暫停 | 0/120 | ☐ | ☐ |
| M00 Official JX8 Top-3（`L-R0-OFFICIAL`） | 3 | 否 | david2003-bite-10-23 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M11 JX Asym 7/4/7（`L-F-JX747`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M12 PersonViT Asym 7/4/7（`L-F-PV747`） | 2 | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |
| M13 Parts + View-Adv（`L-F-PARTS`） | — | 否 | wyw211 | 已完訓・待驗收 | 120/120 | ☑ | ☐ |


## 共同效能 Checklist

| 任務 | 負責人 | 狀態 | 可用 E120 鎖 | 驗證量測 |
|---|---|---|---|---|
| PROJECT-EFFICIENCY | — | 未認領・待核對全部權重與共同硬體 | 18/18 | 0/18 |


## 模型架構

![M06 Full 結構圖。PersonViT 輸出全域、視角和 Patch 特徵；E7 路由產生語意 tokens，E6 選取局部 Patch；兩者進入共享 GCN，再與全域特徵串接成 1536 維向量。](report/figures/model_flow.svg)

| 模組 | M06 Full 的改動 |
|---|---|
| Backbone | 使用 PersonViT Teacher E240 初始化 ViT-B/16。Shared、Aerial、Ground 各 4 個 experts，每次選 Top-2。 |
| **E7／ETGM** | INV 走 Shared，SPE 依視角走 Aerial 或 Ground。三組各用獨立的 MLP Router。訓練時以實際派送頻率與路由機率計算 Switch 負載平衡。 |
| **E6／DLFM** | INV、SPE 各保留原始 cosine 排名前 48 個 Patch，再從第 49–96 名補選 16 個。SPE 補選時對 INV 已選的同位置 Patch 施加小幅懲罰。 |

[完整實驗計畫](EXPERIMENT_PLAN.md) · [訓練與評估協議](EXPERIMENT_PROTOCOL.md) · [論文與程式來源](docs/SOURCES.md)

### PersonViT 如何初始化 Backbone

![PersonViT Teacher E240 權重轉換後初始化 ViSA 的 ViT-B/16。RGB 影像通過這個 Backbone，產生全域、視角和 Patch 特徵。](report/figures/personvit-flow.svg)

先取 **PersonViT Teacher E240** 的 Backbone 權重，將位置編碼調整到 ViSA 在各資料集使用的 Patch 網格，再載入 ViT-B/16。每張 RGB 影像經同一個 Backbone 輸出全域特徵、視角特徵與局部 Patch 特徵。ViSA 用「全域減視角」得到 INV，用視角特徵作為 SPE。M06 Full 會微調 Backbone，M09 Frozen Full 則凍結指定的視覺編碼器參數。 [權重轉換程式](tools/convert_personvit.py)

### 4 Experts 每組怎麼選

![Shared、Aerial、Ground 各有四個 Experts。每張圖使用 Shared Top-2，並依空拍或地面視角從對應組再選 Top-2。](report/figures/four-experts-flow.svg)

**4E 是每組 4 個 Experts**。Shared、Aerial、Ground 三組合計 12 個。每張圖的 INV 進 Shared，SPE 則依視角進 Aerial 或 Ground。兩條路各選 Top-2，各自依路由權重聚合為語意 tokens，接到總圖的共享 GCN。原 MLP/Switch 路由保留在 Full 歷史架構。新版 M05 使用 ViSA 原版 Router、Aggregate 和 balance loss。PV8 與 PV4 都採 Top-2，這組對照用來檢查 Expert 總數減少後，參數量和檢索表現如何變化。

### Retrieval 如何產生排名

![Query 和 Gallery 用相同模型抽取 1536 維特徵，再以 cosine 距離由近到遠排列候選影像。](report/figures/retrieval-flow.svg)

**Query** 是要搜尋的行人影像，**Gallery** 是候選影像集合。每張圖獨立產生 1536 維向量。Plain 以 cosine 距離由小到大排序，再由對應協議排除不計分的候選。**Rank-1** 看第一名是否為同一人，**mAP** 則衡量有效的正確候選在整份排名中的位置。αQE 和 Re-ranking 的結果另列於後處理附表。 [評估程式](visa_workspace/evaluation.py)

## 相關 Pilot 驗證

以下是 **CARGO E20 驗證集**的 Plain 結果，每格為 **Rank-1 / mAP（%）**。PV8 和 PV4 對應 Expert 數量比較。E6、E7 各自展示單一改動的早期結果。不同來源的步數與證據層級見歷史索引。M06 Full 的比較以正式 E120 結果為準。

| 模型 | ALL | AG | AA | GG | 來源 |
|---|---|---|---|---|---|
| JX8（seed 0） | 90.80 / 80.55 | 85.20 / 78.55 | 81.53 / 74.78 | 95.20 / 89.41 | [上游摘要](history/peer/results/val/pilot_ep20_summary.md) |
| PV8 | 94.40 / 87.91 | 89.20 / 86.05 | 90.36 / 84.47 | 96.80 / 92.89 | [上游摘要](history/peer/results/val/pilot_ep20_summary.md) |
| PV4 | 94.00 / 87.88 | 89.60 / 86.00 | 91.16 / 84.60 | 96.80 / 92.98 | [結果檔](history/peer/results/val/posthoc_variants_personvit_experts4.json) |
| PV4 + E6 | 94.20 / 87.91 | 91.20 / 86.33 | 91.97 / 84.83 | 96.40 / 92.98 | [結果檔](history/local/C-P-E6/val/E020_ALL_plain.json) |
| PV4 + E7 | 93.80 / 88.05 | 90.00 / 86.40 | 90.76 / 84.55 | 96.00 / 93.03 | [結果檔](history/local/C-P-E7/val/E020_ALL_plain.json) |

[完整歷史索引](docs/HISTORICAL_EXPERIMENTS.md) · [全部 Pilot 指標 CSV](results/PILOT_MASTER_RESULTS.csv)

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

## 正式結果

[αQE 結果](#αqe-結果) · [Re-ranking 結果](#re-ranking-結果)

每格為 **Rank-1 / mAP（%）**。「—」表示尚無已驗證的正式結果。論文參考數值列於 Plain 主表，αQE 與 Re-ranking 各自呈現團隊 E120 的後處理結果。

## CARGO 正式 Plain 主表

| 模型 | ALL | AG | GG | AA |
|---|---|---|---|---|
| ViSA published（Table 1） | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 |
| M01 JX8 † | 68.91 / 64.59 | 69.15 / 68.16 | 85.71 / 82.02 | 77.50 / 66.99 |
| M02 PV8 | 74.36 / 69.31 | 76.60 / 72.38 | 88.39 / 84.95 | 85.00 / 71.22 |
| M03 PV4 † | 74.04 / 69.90 | 73.40 / 72.24 | 86.61 / 84.13 | 80.00 / 69.70 |
| M04 E6 SRCPS | 72.76 / 68.55 | 74.47 / 71.74 | 87.50 / 83.85 | 82.50 / 69.22 |
| M05 P04 DMGF V2 | 73.40 / 68.80 | 74.47 / 71.35 | 88.39 / 84.28 | 85.00 / 70.17 |
| M06 Full | — | — | — | — |
| M07 Frozen PV8 | — | — | — | — |
| M09 Frozen Full | — | — | — | — |
| M10 PV4 Asym 6/2/2 | 74.68 / 69.55 | 74.47 / 72.87 | 88.39 / 84.71 | 85.00 / 71.87 |
| M13 Parts + View-Adv † | 78.85 / 72.35 | 77.66 / 73.62 | 86.61 / 83.91 | 75.00 / 74.19 |

† 外部訓練：M01 來自 `wyw211/cv-final-project@22ff906`，與鎖定規格的差異見該 run 的 provenance.json；M03 來自 `wyw211/cv-final-project@a477b54`，與鎖定規格的差異見該 run 的 provenance.json；M13 來自 `wyw211/cv-final-project@768b863`，與鎖定規格的差異見該 run 的 provenance.json。

## LAGPeR 正式 Plain 主表

| 模型 | AG | GA | GAG |
|---|---|---|---|
| ViSA published（Table 4） | 41.37 / 30.42 | 35.06 / 33.59 | 25.61 / 20.31 |
| M01 JX8 | 39.63 / 29.05 | 34.01 / 32.42 | 22.72 / 18.30 |
| M02 PV8 | 68.78 / 54.13 | 57.09 / 55.99 | 47.21 / 40.04 |
| M03 PV4 | 69.30 / 54.10 | 57.94 / 56.40 | 47.01 / 40.06 |
| M04 E6 SRCPS | 69.73 / 54.10 | 57.94 / 56.38 | 47.05 / 40.00 |
| M05 P04 DMGF V2 | 69.24 / 54.14 | 57.75 / 56.36 | 46.65 / 39.98 |
| M06 Full | — | — | — |
| M07 Frozen PV8 | 19.70 / 12.93 | 15.79 / 14.98 | 5.38 / 4.53 |
| M09 Frozen Full | — | — | — |
| M00 Official JX8 Top-3 | 40.64 / 29.49 | 33.95 / 32.52 | 22.52 / 18.19 |
| M11 JX Asym 7/4/7 | 41.23 / 30.00 | 33.98 / 33.10 | 22.62 / 18.50 |
| M12 PersonViT Asym 7/4/7 | 69.47 / 54.08 | 57.91 / 56.33 | 47.05 / 39.99 |
| M13 Parts + View-Adv † | 69.73 / 55.15 | 58.80 / 56.88 | 48.88 / 41.77 |

† 外部訓練：M13 來自 `wyw211/cv-final-project@e50bb23`，與鎖定規格的差異見該 run 的 provenance.json。

## αQE 結果

### CARGO

| 模型 | ALL | AG | GG | AA |
|---|---|---|---|---|
| M01 JX8 † | 73.40 / 69.02 | 73.40 / 72.15 | 87.50 / 84.54 | 72.50 / 68.52 |
| M02 PV8 | 77.56 / 73.87 | 77.66 / 77.65 | 89.29 / 89.58 | 80.00 / 71.72 |
| M03 PV4 † | 77.88 / 73.38 | 74.47 / 75.79 | 91.07 / 89.03 | 80.00 / 73.12 |
| M04 E6 SRCPS | 76.92 / 72.66 | 75.53 / 75.70 | 90.18 / 88.74 | 82.50 / 71.34 |
| M05 P04 DMGF V2 | 78.21 / 73.27 | 78.72 / 75.80 | 91.07 / 90.04 | 85.00 / 71.65 |
| M06 Full | — | — | — | — |
| M07 Frozen PV8 | — | — | — | — |
| M09 Frozen Full | — | — | — | — |
| M10 PV4 Asym 6/2/2 | 80.45 / 74.72 | 80.85 / 78.94 | 91.96 / 90.09 | 85.00 / 71.91 |
| M13 Parts + View-Adv † | 79.17 / 75.65 | 74.47 / 75.82 | 90.18 / 87.40 | 75.00 / 71.74 |

### LAGPeR

| 模型 | AG | GA | GAG |
|---|---|---|---|
| M01 JX8 | 40.41 / 33.91 | 34.60 / 38.53 | 23.83 / 21.87 |
| M02 PV8 | 68.12 / 59.77 | 58.37 / 61.83 | 48.62 / 45.33 |
| M03 PV4 | 68.48 / 60.02 | 58.44 / 62.26 | 48.36 / 45.39 |
| M04 E6 SRCPS | 68.48 / 59.91 | 58.50 / 62.07 | 48.46 / 45.30 |
| M05 P04 DMGF V2 | 68.25 / 60.00 | 58.57 / 62.22 | 48.69 / 45.30 |
| M06 Full | — | — | — |
| M07 Frozen PV8 | 17.70 / 12.36 | 16.32 / 17.86 | 5.84 / 5.20 |
| M09 Frozen Full | — | — | — |
| M00 Official JX8 Top-3 | 40.54 / 34.08 | 34.50 / 38.34 | 23.87 / 21.75 |
| M11 JX Asym 7/4/7 | 41.27 / 34.65 | 35.03 / 39.06 | 24.43 / 22.17 |
| M12 PersonViT Asym 7/4/7 | 68.61 / 60.10 | 58.50 / 62.23 | 48.29 / 45.26 |
| M13 Parts + View-Adv † | 70.09 / 61.65 | 59.32 / 63.19 | 51.08 / 47.21 |

## Re-ranking 結果

### CARGO

| 模型 | ALL | AG | GG | AA |
|---|---|---|---|---|
| M01 JX8 † | 70.83 / 66.81 | 72.34 / 73.71 | 85.71 / 82.81 | 60.00 / 57.02 |
| M02 PV8 | 75.96 / 72.91 | 74.47 / 73.51 | 90.18 / 87.20 | 77.50 / 69.29 |
| M03 PV4 † | 79.81 / 74.32 | 73.40 / 73.72 | 92.86 / 87.19 | 72.50 / 66.60 |
| M04 E6 SRCPS | 76.92 / 71.38 | 72.34 / 72.34 | 85.71 / 84.38 | 72.50 / 66.98 |
| M05 P04 DMGF V2 | 77.56 / 71.76 | 75.53 / 73.52 | 87.50 / 85.23 | 77.50 / 70.08 |
| M06 Full | — | — | — | — |
| M07 Frozen PV8 | — | — | — | — |
| M09 Frozen Full | — | — | — | — |
| M10 PV4 Asym 6/2/2 | 78.21 / 73.14 | 77.66 / 74.98 | 88.39 / 86.40 | 65.00 / 64.71 |
| M13 Parts + View-Adv † | 77.56 / 74.81 | 75.53 / 74.62 | 87.50 / 84.11 | 80.00 / 76.43 |

### LAGPeR

| 模型 | AG | GA | GAG |
|---|---|---|---|
| M01 JX8 | 37.59 / 31.89 | 31.88 / 35.23 | 25.08 / 23.30 |
| M02 PV8 | 64.58 / 57.69 | 55.09 / 58.48 | 51.77 / 49.46 |
| M03 PV4 | 64.25 / 57.57 | 55.09 / 58.90 | 51.51 / 49.15 |
| M04 E6 SRCPS | 64.08 / 57.56 | 54.92 / 58.86 | 51.48 / 49.27 |
| M05 P04 DMGF V2 | 64.64 / 57.62 | 54.96 / 58.80 | 51.25 / 49.10 |
| M06 Full | — | — | — |
| M07 Frozen PV8 | 13.23 / 10.96 | 10.64 / 12.95 | 6.70 / 5.81 |
| M09 Frozen Full | — | — | — |
| M00 Official JX8 Top-3 | 37.79 / 32.11 | 31.06 / 34.98 | 25.25 / 23.32 |
| M11 JX Asym 7/4/7 | 38.31 / 32.64 | 32.21 / 35.89 | 24.29 / 23.23 |
| M12 PersonViT Asym 7/4/7 | 64.77 / 57.53 | 54.99 / 58.82 | 51.48 / 49.26 |
| M13 Parts + View-Adv † | 66.71 / 59.57 | 56.37 / 59.90 | 53.25 / 51.32 |

## LAGPeR E20 選參版後處理

固定 E20 驗證集選參版。αQE 使用 k=3、α=3，Re-ranking 使用 k1=20、k2=6、λ=0.15。下表使用 LAGPeR 官方測試集。差值以同一 E120 權重的原版後處理為基準。[共用設定與重現指令](docs/LAGPER_RETRIEVAL_E20.md) · [完整 CSV](results/MASTER_LAGPER_RETRIEVAL.csv)

| 模型 | Expert Top-K | 協議 | 方法 | Rank-1 / mAP | 相對原版差值（pp） | 證據 |
|---|---|---|---|---|---|---|
| L-R0 | 2 | AG | αQE | 40.74 / 34.20 | +0.33 / +0.28 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0/0bb3efb8470e4f3893131ef146e3a339/results.json) |
| L-R0 | 2 | GA | αQE | 35.23 / 39.16 | +0.62 / +0.63 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0/0bb3efb8470e4f3893131ef146e3a339/results.json) |
| L-R0 | 2 | GAG | αQE | 23.67 / 22.40 | -0.16 / +0.53 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0/0bb3efb8470e4f3893131ef146e3a339/results.json) |
| L-R0 | 2 | AG | Re-ranking | 36.24 / 31.03 | -1.35 / -0.86 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0/0bb3efb8470e4f3893131ef146e3a339/results.json) |
| L-R0 | 2 | GA | Re-ranking | 30.66 / 34.41 | -1.21 / -0.82 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0/0bb3efb8470e4f3893131ef146e3a339/results.json) |
| L-R0 | 2 | GAG | Re-ranking | 25.15 / 23.43 | +0.07 / +0.13 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0/0bb3efb8470e4f3893131ef146e3a339/results.json) |
| L-R0-OFFICIAL | 3 | AG | αQE | 41.10 / 34.54 | +0.56 / +0.46 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b/results.json) |
| L-R0-OFFICIAL | 3 | GA | αQE | 34.83 / 38.91 | +0.33 / +0.56 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b/results.json) |
| L-R0-OFFICIAL | 3 | GAG | αQE | 23.93 / 22.37 | +0.07 / +0.62 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b/results.json) |
| L-R0-OFFICIAL | 3 | AG | Re-ranking | 36.18 / 31.14 | -1.61 / -0.97 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b/results.json) |
| L-R0-OFFICIAL | 3 | GA | Re-ranking | 30.01 / 34.09 | -1.05 / -0.90 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b/results.json) |
| L-R0-OFFICIAL | 3 | GAG | Re-ranking | 25.31 / 23.44 | +0.07 / +0.12 | [JSON](results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b/results.json) |

<details>
<summary>展開進度、完整矩陣、消融、效率與下載</summary>

## CARGO 進度

| 模型 | 方法 | 負責人 | Epoch /120 | Plain | QE | RR | 效率 | HF | 狀態 | 缺口 |
|---|---|---|---|---|---|---|---|---|---|---|
| M01 | JX8 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M02 | PV8 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M03 | PV4 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M04 | E6 SRCPS | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M05 | P04 DMGF V2 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M06 | Full | — | — | — | — | — | — | — | TODO | — |
| M07 | Frozen PV8 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · sync: Merge the results PR before finalize: https://github.com/david2003-bite-10-23/CV_FINAL/pull/33 |
| M09 | Frozen Full | — | — | — | — | — | — | — | TODO | Retired by owner; Frozen Full remains disabled |
| M10 | PV4 Asym 6/2/2 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M13 | Parts + View-Adv | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | — |

## LAGPeR 進度

| 模型 | 方法 | 負責人 | Epoch /120 | Plain | QE | RR | 效率 | HF | 狀態 | 缺口 |
|---|---|---|---|---|---|---|---|---|---|---|
| M01 | JX8 | david2003-bite-10-23 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M02 | PV8 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M03 | PV4 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M04 | E6 SRCPS | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M05 | P04 DMGF V2 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | — |
| M06 | Full | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M07 | Frozen PV8 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | — |
| M09 | Frozen Full | — | — | — | — | — | — | — | TODO | Local dataset and approved effective baseline evidence are absent |
| M00 | Official JX8 Top-3 | david2003-bite-10-23 | 120 | — | — | — | — | — | RUNNING | stale · 等待原持有人確認 |
| M11 | JX Asym 7/4/7 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | stale · 等待原持有人確認 |
| M12 | PersonViT Asym 7/4/7 | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | — |
| M13 | Parts + View-Adv | wyw211 | 120 | ✓ | ✓ | ✓ | — | ✓ | RUNNING | — |

## 實驗矩陣

| 資料集 | ID | 模型 | E6 | E7 | Frozen | 預訓練 | Experts／組 | Expert Top-K | LR 倍率 |
|---|---|---|---|---|---|---|---|---|---|
| CARGO | C-R0 | M01 JX8 | False | False | False | JX | 8 | 2 | 1 |
| CARGO | C-F-PV8 | M02 PV8 | False | False | False | E240 | 8 | 2 | 0.2 |
| CARGO | C-F-PV4 | M03 PV4 | False | False | False | E240 | 4 | 2 | 0.2 |
| CARGO | C-F-E6 | M04 E6 SRCPS | True | False | False | E240 | 4 | 2 | 0.2 |
| CARGO | C-F-E7 | M05 P04 DMGF V2 | False | False | False | E240 | 4 | 2 | 0.2 |
| CARGO | C-F-FULL | M06 Full | True | True | False | E240 | 4 | 2 | 0.2 |
| CARGO | C-Z-PV8 | M07 Frozen PV8 | False | False | True | E240 | 8 | 2 | 0 |
| CARGO | C-Z-FULL | M09 Frozen Full | True | True | True | E240 | 4 | 2 | 0 |
| LAGPeR | L-R0 | M01 JX8 | False | False | False | JX | 8 | 2 | 1 |
| LAGPeR | L-F-PV8 | M02 PV8 | False | False | False | E240 | 8 | 2 | 0.2 |
| LAGPeR | L-F-PV4 | M03 PV4 | False | False | False | E240 | 4 | 2 | 0.2 |
| LAGPeR | L-F-E6 | M04 E6 SRCPS | True | False | False | E240 | 4 | 2 | 0.2 |
| LAGPeR | L-F-E7 | M05 P04 DMGF V2 | False | False | False | E240 | 4 | 2 | 0.2 |
| LAGPeR | L-F-FULL | M06 Full | True | True | False | E240 | 4 | 2 | 0.2 |
| LAGPeR | L-Z-PV8 | M07 Frozen PV8 | False | False | True | E240 | 8 | 2 | 0 |
| LAGPeR | L-Z-FULL | M09 Frozen Full | True | True | True | E240 | 4 | 2 | 0 |
| LAGPeR | L-R0-OFFICIAL | M00 Official JX8 Top-3 | False | False | False | JX | 8 | 3 | 1 |
| CARGO | C-F-PV622 | M10 PV4 Asym 6/2/2 | False | False | False | E240 | 6/2/2 | 2 | 0.2 |
| LAGPeR | L-F-JX747 | M11 JX Asym 7/4/7 | False | False | False | JX | 7/4/7 | 2 | 1 |
| LAGPeR | L-F-PV747 | M12 PersonViT Asym 7/4/7 | False | False | False | E240 | 7/4/7 | 2 | 0.2 |
| CARGO | C-F-PARTS | M13 Parts + View-Adv | False | False | False | E240 | — | — | 0.2 |
| LAGPeR | L-F-PARTS | M13 Parts + View-Adv | False | False | False | E240 | — | — | 0.2 |

## CARGO 消融差值（R1 / mAP 百分點）

| 比較 | ALL | AG | GG | AA |
|---|---|---|---|---|
| 預訓練組合與 LR | +5.45 / +4.73 | +7.45 / +4.22 | +2.68 / +2.93 | +7.50 / +4.23 |
| 4 vs 8 Experts | -0.32 / +0.59 | -3.19 / -0.14 | -1.79 / -0.82 | -5.00 / -1.52 |
| E6−PV4 | -1.28 / -1.35 | +1.06 / -0.50 | +0.89 / -0.28 | +2.50 / -0.48 |
| E7−PV4 | -0.64 / -1.10 | +1.06 / -0.90 | +1.79 / +0.15 | +5.00 / +0.47 |
| Full−E7 | — / — | — / — | — / — | — / — |
| Full−E6 | — / — | — / — | — / — | — / — |
| 交互作用 | — / — | — / — | — / — | — / — |
| Frozen Full−Frozen PV8 | — / — | — / — | — / — | — / — |
| Frozen PV8−PV8 | — / — | — / — | — / — | — / — |
| Frozen Full−Full | — / — | — / — | — / — | — / — |

## LAGPeR 消融差值（R1 / mAP 百分點）

| 比較 | AG | GA | GAG |
|---|---|---|---|
| Top-2 − Top-3（L-R0 − L-R0-OFFICIAL） | -1.02 / -0.43 | +0.07 / -0.11 | +0.20 / +0.11 |
| 預訓練組合與 LR | +29.15 / +25.08 | +23.08 / +23.57 | +24.49 / +21.74 |
| 4 vs 8 Experts | +0.53 / -0.04 | +0.85 / +0.42 | -0.20 / +0.02 |
| E6−PV4 | +0.43 / +0.00 | +0.00 / -0.02 | +0.03 / -0.06 |
| E7−PV4 | -0.07 / +0.04 | -0.20 / -0.04 | -0.36 / -0.08 |
| Full−E7 | — / — | — / — | — / — |
| Full−E6 | — / — | — / — | — / — |
| 交互作用 | — / — | — / — | — / — |
| Frozen Full−Frozen PV8 | — / — | — / — | — / — |
| Frozen PV8−PV8 | -49.08 / -41.20 | -41.30 / -41.01 | -41.83 / -35.51 |
| Frozen Full−Full | — / — | — / — | — / — |

## 檢索時間與相對 Plain 差值

| 模型 | 方法 | 每協議 Rank-1 / mAP 與檢索時間 |
|---|---|---|
| C-R0 | plain | ALL 68.91 / 64.59 (Δ +0.00/+0.00 pp, 0.107s, Δ +0.000s) · AG 69.15 / 68.16 (Δ +0.00/+0.00 pp, 0.038s, Δ +0.000s) · GG 85.71 / 82.02 (Δ +0.00/+0.00 pp, 0.042s, Δ +0.000s) · AA 77.50 / 66.99 (Δ +0.00/+0.00 pp, 0.019s, Δ +0.000s) |
| C-R0 | alpha_qe | ALL 73.40 / 69.02 (Δ +4.49/+4.43 pp, 74.390s, Δ +74.283s) · AG 73.40 / 72.15 (Δ +4.26/+3.98 pp, 29.520s, Δ +29.483s) · GG 87.50 / 84.54 (Δ +1.79/+2.52 pp, 29.640s, Δ +29.599s) · AA 72.50 / 68.52 (Δ -5.00/+1.53 pp, 9.762s, Δ +9.742s) |
| C-R0 | reranking | ALL 70.83 / 66.81 (Δ +1.92/+2.22 pp, 104.897s, Δ +104.790s) · AG 72.34 / 73.71 (Δ +3.19/+5.55 pp, 38.820s, Δ +38.783s) · GG 85.71 / 82.81 (Δ +0.00/+0.79 pp, 38.973s, Δ +38.932s) · AA 60.00 / 57.02 (Δ -17.50/-9.97 pp, 18.649s, Δ +18.629s) |
| C-F-PV8 | plain | ALL 74.36 / 69.31 (Δ +0.00/+0.00 pp, 0.062s, Δ +0.000s) · AG 76.60 / 72.38 (Δ +0.00/+0.00 pp, 0.027s, Δ +0.000s) · GG 88.39 / 84.95 (Δ +0.00/+0.00 pp, 0.032s, Δ +0.000s) · AA 85.00 / 71.22 (Δ +0.00/+0.00 pp, 0.015s, Δ +0.000s) |
| C-F-PV8 | alpha_qe | ALL 77.56 / 73.87 (Δ +3.21/+4.56 pp, 72.745s, Δ +72.683s) · AG 77.66 / 77.65 (Δ +1.06/+5.27 pp, 27.823s, Δ +27.796s) · GG 89.29 / 89.58 (Δ +0.89/+4.63 pp, 27.687s, Δ +27.655s) · AA 80.00 / 71.72 (Δ -5.00/+0.49 pp, 9.435s, Δ +9.420s) |
| C-F-PV8 | reranking | ALL 75.96 / 72.91 (Δ +1.60/+3.60 pp, 83.931s, Δ +83.869s) · AG 74.47 / 73.51 (Δ -2.13/+1.13 pp, 31.170s, Δ +31.144s) · GG 90.18 / 87.20 (Δ +1.79/+2.25 pp, 31.374s, Δ +31.343s) · AA 77.50 / 69.29 (Δ -7.50/-1.93 pp, 13.943s, Δ +13.928s) |
| C-F-PV4 | plain | ALL 74.04 / 69.90 (Δ +0.00/+0.00 pp, 0.108s, Δ +0.000s) · AG 73.40 / 72.24 (Δ +0.00/+0.00 pp, 0.037s, Δ +0.000s) · GG 86.61 / 84.13 (Δ +0.00/+0.00 pp, 0.044s, Δ +0.000s) · AA 80.00 / 69.70 (Δ +0.00/+0.00 pp, 0.019s, Δ +0.000s) |
| C-F-PV4 | alpha_qe | ALL 77.88 / 73.38 (Δ +3.85/+3.48 pp, 92.183s, Δ +92.075s) · AG 74.47 / 75.79 (Δ +1.06/+3.55 pp, 36.380s, Δ +36.342s) · GG 91.07 / 89.03 (Δ +4.46/+4.90 pp, 35.619s, Δ +35.575s) · AA 80.00 / 73.12 (Δ +0.00/+3.42 pp, 11.925s, Δ +11.906s) |
| C-F-PV4 | reranking | ALL 79.81 / 74.32 (Δ +5.77/+4.42 pp, 139.797s, Δ +139.689s) · AG 73.40 / 73.72 (Δ +0.00/+1.48 pp, 37.893s, Δ +37.856s) · GG 92.86 / 87.19 (Δ +6.25/+3.06 pp, 39.211s, Δ +39.168s) · AA 72.50 / 66.60 (Δ -7.50/-3.10 pp, 22.650s, Δ +22.631s) |
| C-F-E6 | plain | ALL 72.76 / 68.55 (Δ +0.00/+0.00 pp, 0.066s, Δ +0.000s) · AG 74.47 / 71.74 (Δ +0.00/+0.00 pp, 0.040s, Δ +0.000s) · GG 87.50 / 83.85 (Δ +0.00/+0.00 pp, 0.040s, Δ +0.000s) · AA 82.50 / 69.22 (Δ +0.00/+0.00 pp, 0.018s, Δ +0.000s) |
| C-F-E6 | alpha_qe | ALL 76.92 / 72.66 (Δ +4.17/+4.11 pp, 73.583s, Δ +73.517s) · AG 75.53 / 75.70 (Δ +1.06/+3.96 pp, 27.059s, Δ +27.018s) · GG 90.18 / 88.74 (Δ +2.68/+4.89 pp, 27.138s, Δ +27.098s) · AA 82.50 / 71.34 (Δ +0.00/+2.13 pp, 9.116s, Δ +9.098s) |
| C-F-E6 | reranking | ALL 76.92 / 71.38 (Δ +4.17/+2.83 pp, 83.361s, Δ +83.295s) · AG 72.34 / 72.34 (Δ -2.13/+0.60 pp, 31.195s, Δ +31.155s) · GG 85.71 / 84.38 (Δ -1.79/+0.53 pp, 31.446s, Δ +31.407s) · AA 72.50 / 66.98 (Δ -10.00/-2.24 pp, 13.897s, Δ +13.878s) |
| C-F-E7 | plain | ALL 73.40 / 68.80 (Δ +0.00/+0.00 pp, 0.072s, Δ +0.000s) · AG 74.47 / 71.35 (Δ +0.00/+0.00 pp, 0.029s, Δ +0.000s) · GG 88.39 / 84.28 (Δ +0.00/+0.00 pp, 0.033s, Δ +0.000s) · AA 85.00 / 70.17 (Δ +0.00/+0.00 pp, 0.015s, Δ +0.000s) |
| C-F-E7 | alpha_qe | ALL 78.21 / 73.27 (Δ +4.81/+4.47 pp, 73.002s, Δ +72.929s) · AG 78.72 / 75.80 (Δ +4.26/+4.45 pp, 27.348s, Δ +27.319s) · GG 91.07 / 90.04 (Δ +2.68/+5.76 pp, 27.472s, Δ +27.439s) · AA 85.00 / 71.65 (Δ +0.00/+1.48 pp, 9.370s, Δ +9.355s) |
| C-F-E7 | reranking | ALL 77.56 / 71.76 (Δ +4.17/+2.96 pp, 84.561s, Δ +84.489s) · AG 75.53 / 73.52 (Δ +1.06/+2.18 pp, 30.859s, Δ +30.830s) · GG 87.50 / 85.23 (Δ -0.89/+0.95 pp, 31.000s, Δ +30.967s) · AA 77.50 / 70.08 (Δ -7.50/-0.08 pp, 13.809s, Δ +13.794s) |
| C-F-FULL | plain | ALL — · AG — · GG — · AA — |
| C-F-FULL | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-FULL | reranking | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | plain | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | reranking | ALL — · AG — · GG — · AA — |
| C-Z-FULL | plain | ALL — · AG — · GG — · AA — |
| C-Z-FULL | alpha_qe | ALL — · AG — · GG — · AA — |
| C-Z-FULL | reranking | ALL — · AG — · GG — · AA — |
| L-R0 | plain | AG 39.63 / 29.05 (Δ +0.00/+0.00 pp, 0.703s, Δ +0.000s) · GA 34.01 / 32.42 (Δ +0.00/+0.00 pp, 0.219s, Δ +0.000s) · GAG 22.72 / 18.30 (Δ +0.00/+0.00 pp, 0.516s, Δ +0.000s) |
| L-R0 | alpha_qe | AG 40.41 / 33.91 (Δ +0.79/+4.86 pp, 25.813s, Δ +25.110s) · GA 34.60 / 38.53 (Δ +0.59/+6.11 pp, 6.766s, Δ +6.547s) · GAG 23.83 / 21.87 (Δ +1.12/+3.57 pp, 42.000s, Δ +41.484s) |
| L-R0 | reranking | AG 37.59 / 31.89 (Δ -2.04/+2.83 pp, 31.188s, Δ +30.485s) · GA 31.88 / 35.23 (Δ -2.13/+2.82 pp, 17.172s, Δ +16.953s) · GAG 25.08 / 23.30 (Δ +2.36/+5.00 pp, 46.344s, Δ +45.828s) |
| L-F-PV8 | plain | AG 68.78 / 54.13 (Δ +0.00/+0.00 pp, 0.120s, Δ +0.000s) · GA 57.09 / 55.99 (Δ +0.00/+0.00 pp, 0.063s, Δ +0.000s) · GAG 47.21 / 40.04 (Δ +0.00/+0.00 pp, 0.183s, Δ +0.000s) |
| L-F-PV8 | alpha_qe | AG 68.12 / 59.77 (Δ -0.66/+5.64 pp, 7.218s, Δ +7.098s) · GA 58.37 / 61.83 (Δ +1.28/+5.84 pp, 1.898s, Δ +1.836s) · GAG 48.62 / 45.33 (Δ +1.41/+5.29 pp, 12.221s, Δ +12.038s) |
| L-F-PV8 | reranking | AG 64.58 / 57.69 (Δ -4.20/+3.55 pp, 13.517s, Δ +13.397s) · GA 55.09 / 58.48 (Δ -2.00/+2.49 pp, 6.543s, Δ +6.480s) · GAG 51.77 / 49.46 (Δ +4.56/+9.42 pp, 19.426s, Δ +19.243s) |
| L-F-PV4 | plain | AG 69.30 / 54.10 (Δ +0.00/+0.00 pp, 0.160s, Δ +0.000s) · GA 57.94 / 56.40 (Δ +0.00/+0.00 pp, 0.082s, Δ +0.000s) · GAG 47.01 / 40.06 (Δ +0.00/+0.00 pp, 0.241s, Δ +0.000s) |
| L-F-PV4 | alpha_qe | AG 68.48 / 60.02 (Δ -0.82/+5.92 pp, 9.744s, Δ +9.584s) · GA 58.44 / 62.26 (Δ +0.49/+5.86 pp, 2.924s, Δ +2.842s) · GAG 48.36 / 45.39 (Δ +1.35/+5.32 pp, 15.985s, Δ +15.744s) |
| L-F-PV4 | reranking | AG 64.25 / 57.57 (Δ -5.06/+3.48 pp, 14.164s, Δ +14.004s) · GA 55.09 / 58.90 (Δ -2.86/+2.50 pp, 6.732s, Δ +6.650s) · GAG 51.51 / 49.15 (Δ +4.50/+9.08 pp, 19.836s, Δ +19.595s) |
| L-F-E6 | plain | AG 69.73 / 54.10 (Δ +0.00/+0.00 pp, 0.119s, Δ +0.000s) · GA 57.94 / 56.38 (Δ +0.00/+0.00 pp, 0.064s, Δ +0.000s) · GAG 47.05 / 40.00 (Δ +0.00/+0.00 pp, 0.203s, Δ +0.000s) |
| L-F-E6 | alpha_qe | AG 68.48 / 59.91 (Δ -1.25/+5.81 pp, 7.189s, Δ +7.070s) · GA 58.50 / 62.07 (Δ +0.56/+5.68 pp, 1.903s, Δ +1.839s) · GAG 48.46 / 45.30 (Δ +1.41/+5.29 pp, 11.814s, Δ +11.611s) |
| L-F-E6 | reranking | AG 64.08 / 57.56 (Δ -5.65/+3.46 pp, 13.676s, Δ +13.557s) · GA 54.92 / 58.86 (Δ -3.02/+2.48 pp, 6.469s, Δ +6.405s) · GAG 51.48 / 49.27 (Δ +4.43/+9.27 pp, 19.376s, Δ +19.173s) |
| L-F-E7 | plain | AG 69.24 / 54.14 (Δ +0.00/+0.00 pp, 0.157s, Δ +0.000s) · GA 57.75 / 56.36 (Δ +0.00/+0.00 pp, 0.085s, Δ +0.000s) · GAG 46.65 / 39.98 (Δ +0.00/+0.00 pp, 0.222s, Δ +0.000s) |
| L-F-E7 | alpha_qe | AG 68.25 / 60.00 (Δ -0.98/+5.86 pp, 9.496s, Δ +9.339s) · GA 58.57 / 62.22 (Δ +0.82/+5.86 pp, 2.808s, Δ +2.724s) · GAG 48.69 / 45.30 (Δ +2.04/+5.32 pp, 14.818s, Δ +14.597s) |
| L-F-E7 | reranking | AG 64.64 / 57.62 (Δ -4.60/+3.48 pp, 14.117s, Δ +13.960s) · GA 54.96 / 58.80 (Δ -2.79/+2.44 pp, 6.883s, Δ +6.798s) · GAG 51.25 / 49.10 (Δ +4.60/+9.12 pp, 19.774s, Δ +19.552s) |
| L-F-FULL | plain | AG — · GA — · GAG — |
| L-F-FULL | alpha_qe | AG — · GA — · GAG — |
| L-F-FULL | reranking | AG — · GA — · GAG — |
| L-Z-PV8 | plain | AG 19.70 / 12.93 (Δ +0.00/+0.00 pp, 0.128s, Δ +0.000s) · GA 15.79 / 14.98 (Δ +0.00/+0.00 pp, 0.063s, Δ +0.000s) · GAG 5.38 / 4.53 (Δ +0.00/+0.00 pp, 0.182s, Δ +0.000s) |
| L-Z-PV8 | alpha_qe | AG 17.70 / 12.36 (Δ -2.00/-0.57 pp, 7.497s, Δ +7.369s) · GA 16.32 / 17.86 (Δ +0.53/+2.88 pp, 1.864s, Δ +1.801s) · GAG 5.84 / 5.20 (Δ +0.46/+0.67 pp, 12.185s, Δ +12.004s) |
| L-Z-PV8 | reranking | AG 13.23 / 10.96 (Δ -6.47/-1.97 pp, 13.777s, Δ +13.650s) · GA 10.64 / 12.95 (Δ -5.15/-2.03 pp, 6.561s, Δ +6.498s) · GAG 6.70 / 5.81 (Δ +1.31/+1.28 pp, 19.806s, Δ +19.624s) |
| L-Z-FULL | plain | AG — · GA — · GAG — |
| L-Z-FULL | alpha_qe | AG — · GA — · GAG — |
| L-Z-FULL | reranking | AG — · GA — · GAG — |
| L-R0-OFFICIAL | plain | AG 40.64 / 29.49 (Δ +0.00/+0.00 pp, 0.718s, Δ +0.000s) · GA 33.95 / 32.52 (Δ +0.00/+0.00 pp, 0.203s, Δ +0.000s) · GAG 22.52 / 18.19 (Δ +0.00/+0.00 pp, 0.469s, Δ +0.000s) |
| L-R0-OFFICIAL | alpha_qe | AG 40.54 / 34.08 (Δ -0.10/+4.59 pp, 22.266s, Δ +21.548s) · GA 34.50 / 38.34 (Δ +0.56/+5.82 pp, 6.141s, Δ +5.938s) · GAG 23.87 / 21.75 (Δ +1.35/+3.56 pp, 31.594s, Δ +31.125s) |
| L-R0-OFFICIAL | reranking | AG 37.79 / 32.11 (Δ -2.86/+2.63 pp, 20.844s, Δ +20.126s) · GA 31.06 / 34.98 (Δ -2.89/+2.46 pp, 10.688s, Δ +10.485s) · GAG 25.25 / 23.32 (Δ +2.72/+5.13 pp, 34.640s, Δ +34.171s) |
| C-F-PV622 | plain | ALL 74.68 / 69.55 (Δ +0.00/+0.00 pp, 0.063s, Δ +0.000s) · AG 74.47 / 72.87 (Δ +0.00/+0.00 pp, 0.037s, Δ +0.000s) · GG 88.39 / 84.71 (Δ +0.00/+0.00 pp, 0.031s, Δ +0.000s) · AA 85.00 / 71.87 (Δ +0.00/+0.00 pp, 0.015s, Δ +0.000s) |
| C-F-PV622 | alpha_qe | ALL 80.45 / 74.72 (Δ +5.77/+5.17 pp, 72.208s, Δ +72.146s) · AG 80.85 / 78.94 (Δ +6.38/+6.07 pp, 27.415s, Δ +27.378s) · GG 91.96 / 90.09 (Δ +3.57/+5.37 pp, 27.693s, Δ +27.662s) · AA 85.00 / 71.91 (Δ +0.00/+0.04 pp, 9.294s, Δ +9.279s) |
| C-F-PV622 | reranking | ALL 78.21 / 73.14 (Δ +3.53/+3.59 pp, 78.047s, Δ +77.985s) · AG 77.66 / 74.98 (Δ +3.19/+2.11 pp, 29.408s, Δ +29.371s) · GG 88.39 / 86.40 (Δ +0.00/+1.69 pp, 29.738s, Δ +29.707s) · AA 65.00 / 64.71 (Δ -20.00/-7.17 pp, 13.336s, Δ +13.320s) |
| L-F-JX747 | plain | AG 41.23 / 30.00 (Δ +0.00/+0.00 pp, 0.123s, Δ +0.000s) · GA 33.98 / 33.10 (Δ +0.00/+0.00 pp, 0.065s, Δ +0.000s) · GAG 22.62 / 18.50 (Δ +0.00/+0.00 pp, 0.174s, Δ +0.000s) |
| L-F-JX747 | alpha_qe | AG 41.27 / 34.65 (Δ +0.03/+4.65 pp, 7.271s, Δ +7.147s) · GA 35.03 / 39.06 (Δ +1.05/+5.96 pp, 2.147s, Δ +2.082s) · GAG 24.43 / 22.17 (Δ +1.81/+3.66 pp, 12.285s, Δ +12.111s) |
| L-F-JX747 | reranking | AG 38.31 / 32.64 (Δ -2.92/+2.64 pp, 14.136s, Δ +14.012s) · GA 32.21 / 35.89 (Δ -1.77/+2.80 pp, 6.679s, Δ +6.614s) · GAG 24.29 / 23.23 (Δ +1.67/+4.73 pp, 19.710s, Δ +19.536s) |
| L-F-PV747 | plain | AG 69.47 / 54.08 (Δ +0.00/+0.00 pp, 0.144s, Δ +0.000s) · GA 57.91 / 56.33 (Δ +0.00/+0.00 pp, 0.083s, Δ +0.000s) · GAG 47.05 / 39.99 (Δ +0.00/+0.00 pp, 0.229s, Δ +0.000s) |
| L-F-PV747 | alpha_qe | AG 68.61 / 60.10 (Δ -0.85/+6.01 pp, 9.436s, Δ +9.293s) · GA 58.50 / 62.23 (Δ +0.59/+5.90 pp, 2.686s, Δ +2.603s) · GAG 48.29 / 45.26 (Δ +1.25/+5.28 pp, 15.129s, Δ +14.900s) |
| L-F-PV747 | reranking | AG 64.77 / 57.53 (Δ -4.69/+3.45 pp, 14.615s, Δ +14.472s) · GA 54.99 / 58.82 (Δ -2.92/+2.48 pp, 6.994s, Δ +6.911s) · GAG 51.48 / 49.26 (Δ +4.43/+9.27 pp, 20.723s, Δ +20.495s) |
| C-F-PARTS | plain | ALL 78.85 / 72.35 (Δ +0.00/+0.00 pp, 0.099s, Δ +0.000s) · AG 77.66 / 73.62 (Δ +0.00/+0.00 pp, 0.037s, Δ +0.000s) · GG 86.61 / 83.91 (Δ +0.00/+0.00 pp, 0.041s, Δ +0.000s) · AA 75.00 / 74.19 (Δ +0.00/+0.00 pp, 0.019s, Δ +0.000s) |
| C-F-PARTS | alpha_qe | ALL 79.17 / 75.65 (Δ +0.32/+3.31 pp, 72.371s, Δ +72.272s) · AG 74.47 / 75.82 (Δ -3.19/+2.20 pp, 28.568s, Δ +28.531s) · GG 90.18 / 87.40 (Δ +3.57/+3.49 pp, 28.642s, Δ +28.602s) · AA 75.00 / 71.74 (Δ +0.00/-2.44 pp, 9.361s, Δ +9.341s) |
| C-F-PARTS | reranking | ALL 77.56 / 74.81 (Δ -1.28/+2.47 pp, 95.482s, Δ +95.383s) · AG 75.53 / 74.62 (Δ -2.13/+1.00 pp, 33.916s, Δ +33.879s) · GG 87.50 / 84.11 (Δ +0.89/+0.20 pp, 33.967s, Δ +33.926s) · AA 80.00 / 76.43 (Δ +5.00/+2.24 pp, 15.352s, Δ +15.332s) |
| L-F-PARTS | plain | AG 69.73 / 55.15 (Δ +0.00/+0.00 pp, 0.201s, Δ +0.000s) · GA 58.80 / 56.88 (Δ +0.00/+0.00 pp, 0.138s, Δ +0.000s) · GAG 48.88 / 41.77 (Δ +0.00/+0.00 pp, 0.352s, Δ +0.000s) |
| L-F-PARTS | alpha_qe | AG 70.09 / 61.65 (Δ +0.36/+6.50 pp, 9.084s, Δ +8.883s) · GA 59.32 / 63.19 (Δ +0.53/+6.31 pp, 2.640s, Δ +2.502s) · GAG 51.08 / 47.21 (Δ +2.20/+5.45 pp, 14.644s, Δ +14.292s) |
| L-F-PARTS | reranking | AG 66.71 / 59.57 (Δ -3.02/+4.43 pp, 16.989s, Δ +16.788s) · GA 56.37 / 59.90 (Δ -2.43/+3.02 pp, 8.315s, Δ +8.177s) · GAG 53.25 / 51.32 (Δ +4.37/+9.55 pp, 24.581s, Δ +24.230s) |

## 效率

| 模型 | 共同硬體 | 視角 | Total | Trainable | GFLOPs | Latency (ms) | GPU |
|---|---|---|---|---|---|---|---|
| C-R0 | False | Aerial | 275618328 | 275616024 | 42.060 | 16.996 | NVIDIA GeForce RTX 5070 Ti |
| C-R0 | False | Ground | 275618328 | 275616024 | 42.060 | 16.952 | NVIDIA GeForce RTX 5070 Ti |
| C-F-PV4 | False | Aerial | 190397964 | 190395660 | 42.060 | 18.347 | NVIDIA GeForce RTX 5070 Ti |
| C-F-PV4 | False | Ground | 190397964 | 190395660 | 42.060 | 19.107 | NVIDIA GeForce RTX 5070 Ti |

LAGPeR 共用硬體效率差值（Top-2 − Top-3）

| 視角 | 參數量差 | GFLOPs 差 | Latency 差 (ms) |
|---|---|---|---|
| Aerial | — | — | — |
| Ground | — | — | — |

## Model Zoo

| 模型 | 權重 | 大小 | SHA256 |
|---|---|---|---|
| C-R0 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/030d9302434ea9aab1dad4126102c780331e6e57/CARGO/M01/242b146640844582b79d845f8c9f98cd/model.safetensors) | 1051.5 MiB | `79ed8d316757` |
| C-F-PV8 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/68865206ecadc85349d8bdb22b56d9f01c0fc5e7/CARGO/M02/759a84b70f844310a6ca03af6dc79f74/model.safetensors) | 1051.5 MiB | `1c8794ae69ef` |
| C-F-PV4 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/8d0aaf8a95d6fcb450449444c64ed5b4b67ddb94/CARGO/M03/af3e142ecd1341419f38f4af3498354f/model.safetensors) | 726.4 MiB | `45d45db8033c` |
| C-F-E6 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/087d8f023f6a9dd9afab76151b117158959af1e6/CARGO/M04/2fe616a54f354f3887fe6779fe800c1a/model.safetensors) | 726.4 MiB | `5298982553e7` |
| C-F-E7 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/183d37f8156e1daf64227207a849aa95bab90412/CARGO/M05/8638d9148718461bbc5567383d91fe0a/model.safetensors) | 742.3 MiB | `6c5c9ef9067d` |
| C-F-FULL | Pending | — | — |
| C-Z-PV8 | Pending | — | — |
| C-Z-FULL | Pending | — | — |
| L-R0 | [E120](https://huggingface.co/david012555/visa-agreid/resolve/a9151d591d065f13535a3d6964a49abd8d7bd47f/LAGPeR/M01/0bb3efb8470e4f3893131ef146e3a339/model.safetensors) | 1052.4 MiB | `1188cab45a55` |
| L-F-PV8 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/4c56d03761bca4461d1e430f8cd7181b7c103740/LAGPeR/M02/30ea51d75cb342c7ba65d8dbd4e849d9/model.safetensors) | 1052.4 MiB | `d3407f833f29` |
| L-F-PV4 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/54a1aafc61771c645b5fd9dc6a5658ad70a7e2ac/LAGPeR/M03/eb29fefa82bf4f7192f76c4fcbcc9570/model.safetensors) | 727.6 MiB | `e4c97c96127c` |
| L-F-E6 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/f111aa132dc57fc7c2c5da54f9464704812d130b/LAGPeR/M04/aebf7d0cc572461ca2b48ebb47f50ecd/model.safetensors) | 727.6 MiB | `68ae3ff7fedc` |
| L-F-E7 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/38b3899a41463b94c4f82a88f96aa4fcd7587513/LAGPeR/M05/8e113f008e144f34a95ab97904db3965/model.safetensors) | 743.5 MiB | `dad7d45e72ec` |
| L-F-FULL | Pending | — | — |
| L-Z-PV8 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/e476d092d1314847206d0d2a0525014acf71d31f/LAGPeR/M07/21ddc99fe387469497eece8975de6da3/model.safetensors) | 1052.4 MiB | `79b852be32f1` |
| L-Z-FULL | Pending | — | — |
| L-R0-OFFICIAL | [E120](https://huggingface.co/david012555/visa-agreid/resolve/283bb43168639f145d18baccdbd085e8c000070b/LAGPeR/M00/0a3872dd32a54ac78743f45b9bed361b/model.safetensors) | 1052.4 MiB | `8f1264924cbf` |
| C-F-PV622 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/7b74dd242cb6463b4a90e135b872a9e528faeed2/CARGO/M10/4fbbf54f5966441b825c1bef4291ae23/model.safetensors) | 672.2 MiB | `26e8dec776d8` |
| L-F-JX747 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/ed2e46962324fafa0fe04af204aff0d3fde6d545/LAGPeR/M11/ec52df29de634b99933056652082e645/model.safetensors) | 890.0 MiB | `b2ae4e7d011a` |
| L-F-PV747 | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/e47b02a6914b497d1a083f7e62248f9bde938681/LAGPeR/M12/ae6af8560db6445da30228fc2411d600/model.safetensors) | 890.0 MiB | `cf05af5a6e84` |
| C-F-PARTS | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/60cd65b31c5f6e65be1d508815c2a54e523858e7/CARGO/M13/6a69d927abc649bdb9eb186b8e29648a/model.safetensors) | 738.4 MiB | `eccfb95d6f25` |
| L-F-PARTS | [E120](https://huggingface.co/WYW211/visa-agreid/resolve/0722a37ae0872745ec64a9a70d5064303183a7a9/LAGPeR/M13/0e77349eec7945cead463c84ebb7197d/model.safetensors) | 739.6 MiB | `b2a503e50bb6` |

## 專案完整性

| 項目 | 狀態 |
|---|---|
| 正式資料稽核 | CARGO 已核對官方 train 51,451 張／2,500 ID／200 步。完整測試稽核和 LAGPeR 資料待補。 |
| 四項跨模型診斷 | 待正式模型 |
| 七協議檢索圖 | 待正式模型及圖片散布許可 |
| 共同硬體 benchmark | 由獨立任務 PROJECT-EFFICIENCY 管理，等待全部正式 E120 及共同硬體。 |
| GitHub/HF 真實測試 | 本機 Git 雙客戶端和 HF 公開測試檔匿名驗證已通過。目標 repo 和權限待確認。 |
| GPT 論文資料包 | 初始化版，正式數據待驗收 |
| 乾淨 clone 與繳交 | 待發布與完整實驗 |

</details>


## 固定訓練條件

CARGO 使用完整官方 train，B256、4 instances/ID、200 steps/epoch、prompt 16。LAGPeR 使用完整官方 train，B128、8 instances/ID、318 steps/epoch、prompt 8。兩個步數均已核對並記入 [中央研究設定](registry/research_lock.json)。兩資料集均為 120 epochs、seed0、SGD LR 0.008、momentum 0.9、warmup 2000、cosine、weight decay 0.0001、Expert Top-2（僅 LAGPeR 的 M00 採官方 Top-3）、Graph Top-64、AMP、AC。新版 PersonViT run 的 pretrained encoder 和兩個 View Tokens 基準 LR 為 0.0016。Frozen encoder 排出 optimizer，View Tokens 仍以 0.0016 訓練。JX View Tokens 使用 0.008。CARGO M02 與 M06 的舊 E120 使用 0.008，已移入 [退役紀錄](docs/specs/CARGO_PV622_AND_CLAIMS.md)。M04 的原始 optimizer 紀錄為 0.0016。正式訓練每 2 epochs 儲存，僅保留最新 checkpoint，完訓保留 E120。LAGPeR 的 L-R0-OFFICIAL 沿用團隊協議，與 L-R0 只有 Expert Top-K 不同。模型開關及固定參數見 [實驗計畫](EXPERIMENT_PLAN.md)。新版 M05 的雙圖、快取與續訓方式見 [DMGF V2](docs/specs/DMGF_V2_FORMAL.md)。

## 重現 Quickstart

取得新工作區和合法資料，依 [環境](ENVIRONMENT.md) 配置 Python／PyTorch。權重公開後檢查 Model Zoo。

LAGPeR 由使用者從課程 Moodle 手動下載及解壓，工作區讀取設定的本機路徑。

```text
python scripts/download_weights.py --dataset CARGO --model M06
python scripts/workspace.py reproduce --id C-F-FULL --dataset-root <CARGO> --output <output>
```

重現輸出為 Plain、αQE、RR 每協議 Rank-1、mAP、樣本數與成本。Published 的口徑差異見 [來源](docs/SOURCES.md)。引用請使用 [文獻資料](report/references.bib)。

## 可直接複製的 Prompt

第一段適合貼給 ChatGPT。後兩段適合貼給已開啟本機專案的 Codex。模型 ID 可換成實驗表中的任一組。

### 讓 ChatGPT 解讀架構和數據

```text
請閱讀 https://github.com/david2003-bite-10-23/CV_FINAL 的 README、模型圖和 report/REPORT_DATA.md。
用繁體中文解釋 PersonViT、4 Experts、E6、E7 到 Retrieval 的資料流。
用表格整理 CARGO E20 Pilot 的 Plain Rank-1／mAP，另列正式 E120 可用結果。
與 ViSA 原論文對照時，請先核對資料集、協議與評估方法。每項分數附來源檔案，缺值標記待驗收。
```

### 檢查能否重現已有的模型結果

```text
我想重現 C-F-E6（CARGO M04 E6 SRCPS）的 E120 評估。
請先檢查 weights/manifest.json 是否有已驗證的權重與固定 revision，並確認本機資料和環境是否齊全。
給我可直接貼到 PowerShell 的下載和評估指令，以及預期輸出的協議和指標。
如果缺權重或資料，列出缺項。LAGPeR 由我從 Moodle 手動下載。
```

### 讓組員接手正式實驗

```text
請讀 AGENTS.md、EXPERIMENT_PROTOCOL.md 和 docs/OPERATIONS.md，再查遠端 registry-state。
我要接手 C-F-PV622。先列出目前持有人、訓練階段及可用的 checkpoint／E120 成果。
根據查到的狀態，給我一套適用於續訓、補驗證或正式認領的前景指令。
先做唯讀檢查，我會自己啟動。沿用鎖定的研究設定及資料切分。
```
