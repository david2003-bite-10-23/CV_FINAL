# Parts local 分支與視角對抗（矩陣外研究）

這份歸檔整理 PersonViT + 4 experts（PV4）之後的 CARGO 探索實驗。其中只有 CARGO 的 parts + vadv 0.1 E120 已於 2026-12-08 登記為正式模型 M13（`C-F-PARTS`，見 [規格](../../docs/specs/CARGO_PARTS_VADV.md)）；其餘實驗都在正式矩陣外。這裡的數字來自原倉庫的評估，不應與正式任務混用，M13 的正式結果以主表為準。程式碼在組員個人倉庫，這裡只放設定、結果與來源（見 [PROVENANCE.md](PROVENANCE.md)）。

所有設計選擇都在 CARGO train 切出的驗證集（`CARGO_VAL*`，250 個 held-out 訓練身分，seed 0）上決定。官方 test 只在最後的 E120 用過一次。

## 1. 動機：DLFM 幾乎被繞過

在 C-F-FULL 與官方 JX8（C-R0）E120 權重上做零訓練推論診斷（[data/test/](data/test/)）：

* expert 節點在正規化鄰接矩陣中的自身權重中位數約 0.99，給 patch 的 cosine 邊約 0.001；
* 把 GCN 輸出歸零、改用隨機 64 個 patch 或全部 patch，Plain ALL mAP 變化都 < 0.5；改成平均邊權則下降約 4。

原因是邊為固定、detach 的 cosine 相似度，裁切後加單位矩陣，且只輸出 node 0。

## 2. 新增選項（預設全部關閉）

| 選項 | 設定 | 作用 |
|---|---|---|
| Parts local 分支 | `MODEL.BACKBONE.LOCAL_BRANCH: parts` | 以 4 個可學 part query 對 patch token 做 cross-attention，取代 ETGM experts + DLFM；附 attention 重疊的多樣性損失 |
| 視角對抗（vadv） | `MODEL.LOSSES.VIEW_ADV.{ENABLED,WEIGHT,GRL_SCALE}` | 2 層 MLP 經梯度反轉層，從不變特徵（global − view）預測空拍／地面；只在訓練時使用 |
| 跨視角 sampler | `DATALOADER.SAMPLER_TRAIN: CrossViewIdentitySampler` | P×K batch，每個身分 K/2 空拍 + K/2 地面 |
| DLFM 可學邊 D1 | `MODEL.BACKBONE.GRAPH_EDGE: learned` | 保留 ETGM + DLFM，expert 節點的邊改為可訓練的 softmax attention |
| DLFM 可學邊 D1b | `GRAPH_EDGE: learned_cos`、`SOLVER.EDGE_LR_FACTOR: 10` | 邊 logit 改為可學縮放（初值 10）的 cosine，邊參數 10 倍學習率 |

## 3. 驗證集 pilot（E20，PV4 配方）

設定在 [configs/pilots/](configs/pilots/)。配對比較以身分為單位做 bootstrap（5,000 次），95% 信賴區間在 [data/val/bootstrap_pairs.json](data/val/bootstrap_pairs.json)。數字為 val mAP（括號 R1）。

| 實驗 | ALL | A→G | A↔A | G↔G |
|---|---:|---:|---:|---:|
| 對照 PV4（ETGM + DLFM） | 87.88 (94.0) | 86.00 (89.6) | 84.60 (91.16) | 92.98 (96.8) |
| + vadv 0.1 | 87.95 (93.0) | 86.38 (90.0) | 84.14 (89.56) | 92.92 (96.0) |
| D1 可學邊 | 87.98 (93.4) | 86.17 (89.6) | 84.88 (89.96) | 93.00 (96.8) |
| D1b 可學邊（縮放 cosine） | 87.99 (93.6) | 86.19 (89.2) | 84.71 (89.96) | 92.84 (96.4) |
| parts seed 0 | 87.98 (93.8) | 85.77 (89.6) | 84.48 (90.36) | 92.99 (96.0) |
| parts seed 1 | 87.85 (93.8) | 85.79 (88.8) | 84.60 (89.56) | 92.90 (96.0) |
| **parts + vadv 0.1 seed 0** | 88.03 (93.8) | 86.29 (90.4) | 84.49 (90.36) | 92.87 (96.4) |
| **parts + vadv 0.1 seed 1** | 88.05 (93.2) | 86.10 (89.6) | 84.33 (89.16) | 93.01 (96.0) |
| parts + vadv 0.3 | 87.98 (93.2) | 86.17 (90.8) | 84.27 (89.16) | 92.89 (96.4) |
| parts + 跨視角 sampler | 87.77 (94.0) | 86.03 (88.4) | 84.42 (89.56) | 92.39 (96.0) |

* PersonViT 初始化下換 seed 的波動很小（parts seed 1 − seed 0：A→G +0.02、ALL −0.13）；JX 初始化的 baseline 則有 ALL +1.00。
* vadv 在兩種 local 分支上都讓 A→G mAP 約 +0.4（四組 parts 對 parts + vadv 配對都為正，+0.31～+0.52），其他協定不變。權重 0.3 不比 0.1 好。E120 權重依 0.3 pilot 完成前固定的規則選出（[e120_weight_decision.txt](data/val/e120_weight_decision.txt)）。
* parts 與官方 local 分支準確度相同，pilot 訓練快約 30%（57.7 對 82.8 分鐘）。
* 跨視角 sampler 讓 G↔G 下降 0.60（CI [−1.04, −0.20]），不採用。
* D1 的邊幾乎沒有學動（自身權重中位數 0.022、正規化熵 0.99，接近平均分配）。D1b 的邊有學出偏好：前 8 個 patch 佔 28%／37% 權重（平均分配為 12%），熵 0.96／0.91（[edge_stats.json](data/val/edge_stats.json)）。但 D1b 與 PV4、D1、parts 的差距都在信賴區間內（D1b − PV4：ALL +0.11 [−0.17, 0.41]、A→G +0.20 [−0.44, 0.84]）。結論：在 PersonViT 初始化下，local 分支怎麼匯總 patch 不影響 val 準確度，因此保留最省時的 parts。

## 4. E120 測試結果

與 PV4 相同配方（PersonViT 初始化、預訓練 ViT 0.2 倍 BASE_LR、120 epochs、seed 0），加上 parts + vadv 0.1。設定在 [configs/e120/](configs/e120/)，結果在 [runs/final_parts_vadv01_120ep/](runs/final_parts_vadv01_120ep/)。CARGO 官方 test、Plain、epoch 120 由訓練流程評估一次：

| 模型 | ALL R1/mAP | A→G R1/mAP | A↔A R1/mAP | G↔G R1/mAP |
|---|---|---|---|---|
| 官方 JX8 | 68.91 / 64.59 | 69.15 / 68.16 | 77.50 / 66.99 | 85.71 / 82.02 |
| PV4 | 74.04 / 69.90 | 73.40 / 72.24 | 80.00 / 69.70 | 86.61 / 84.13 |
| **parts + vadv** | **78.85 / 72.35** | **77.66 / 73.62** | 75.00 / **74.19** | 86.61 / 83.91 |

## 5. 限制

* **parts 沒有學到不同部位。** 4 個 query 的 attention 重疊（多樣性損失除以權重 0.1）在 E120 與 6 組 parts pilot 中，從頭到尾都約為最大值 1，代表它們看的 patch 分布幾乎相同，多樣性損失沒有作用。分數是這個版本實際測得的，但不能解釋成「模型學會看不同身體部位」。E120 的紀錄見 [metrics.json](runs/final_parts_vadv01_120ep/metrics.json) 的 `loss_part_div`。
* 只有一個 seed；沒有 parts-only 或 vadv-only 的 test E120，增益如何分配只由 val 推論。
* A↔A test 只有 40 個 query，R1 一題約 2.5 分。
* 本頁數字沒有經過 E120 allowlist 與 finalize 檢查，也沒有 canonical efficiency 量測。M13 的正式評測結果見[首頁](../../README.md)主表。
* 權重已隨 M13（`C-F-PARTS`）公開，連結見[首頁](../../README.md)的權重表。
