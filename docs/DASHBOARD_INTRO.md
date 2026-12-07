# ViSA 空地行人重辨識

研究以空拍與地面影像進行行人重辨識。目前 M05 採用 **P04 DMGF V2**，在 ViSA 的局部圖加入 Pilot 的 RGB 與深度雙圖增強。舊 MLP/Switch 屬 Full 歷史架構，Full 已暫停認領。正式比較涵蓋 CARGO 與 LAGPeR，主結果使用 E120 的 Plain Rank-1 和 mAP。

[正式訓練 Checklist](#正式訓練-checklist) · [共同效能 Checklist](#共同效能-checklist) · [模型架構](#模型架構) · [Pilot 驗證](#相關-pilot-驗證) · [正式結果](#正式結果) · [重現指令](#重現-quickstart) · [可直接複製的 Prompt](#可直接複製的-prompt) · [論文資料包](report/REPORT_DATA.md)

<!-- progress -->

<!-- training-checklist -->

<!-- shared-efficiency -->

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

<!-- pilot -->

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

<!-- dashboard -->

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
