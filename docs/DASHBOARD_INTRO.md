# ViSA 空地行人重辨識

研究以空拍與地面影像進行行人重辨識。主模型 **M06 Full** 使用 PersonViT E240，在 ViSA 上改進 **Expert 路由（E7）**與 **Patch 選取（E6）**。正式比較涵蓋 CARGO 與 LAGPeR，主結果使用 E120 的 Plain Rank-1 和 mAP。

[模型架構](#模型架構) · [Pilot 驗證](#相關-pilot-驗證) · [正式結果](#正式結果) · [重現指令](#重現-quickstart) · [論文資料包](report/REPORT_DATA.md)

<!-- progress -->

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

**4E 是每組 4 個 Experts**。Shared、Aerial、Ground 三組合計 12 個。每張圖的 INV 進 Shared，SPE 則依視角進 Aerial 或 Ground。兩條路各選 Top-2，各自依路由權重聚合為語意 tokens，接到總圖的共享 GCN。E7 將各組 Router 改成 MLP，訓練時加入 Switch 負載平衡。PV8 與 PV4 都採 Top-2，這組對照用來檢查 Expert 總數減少後，參數量和檢索表現如何變化。

### Retrieval 如何產生排名

![Query 和 Gallery 用相同模型抽取 1536 維特徵，再以 cosine 距離由近到遠排列候選影像。](report/figures/retrieval-flow.svg)

**Query** 是要搜尋的行人影像，**Gallery** 是候選影像集合。每張圖獨立產生 1536 維向量。Plain 以 cosine 距離由小到大排序，再由對應協議排除不計分的候選。**Rank-1** 看第一名是否為同一人，**mAP** 則衡量有效的正確候選在整份排名中的位置。αQE 和 Re-ranking 的結果另列於後處理附表。 [評估程式](visa_workspace/evaluation.py)

## 相關 Pilot 驗證

以下是 **CARGO E20 驗證集**的 Plain 結果，每格為 **Rank-1 / mAP（%）**。PV8 和 PV4 對應 Expert 數量比較。E6、E7 各自展示單一改動的早期結果。不同來源的步數與證據層級見歷史索引。M06 Full 的比較以正式 E120 結果為準。

<!-- pilot -->

[完整歷史索引](docs/HISTORICAL_EXPERIMENTS.md) · [全部 Pilot 指標 CSV](results/PILOT_MASTER_RESULTS.csv)

## 正式結果

表格中的「—」表示正式結果仍待驗收。論文參考數值與團隊 E120 分列。

<!-- dashboard -->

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
