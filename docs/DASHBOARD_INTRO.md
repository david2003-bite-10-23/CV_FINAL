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
