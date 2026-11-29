# LAGPeR 官方 Top-3 設定復現

新增 `L-R0-OFFICIAL`（M00 Official JX8 Top-3），沿用團隊協議。GitHub 研究 PR 核准後，正式矩陣為 CARGO 8 組、LAGPeR 9 組。既有 `L-R0` 和其餘 15 組保留 Top-2、原身分與成果。新組採原版 ViSA、JX ViT-B/16、Shared／Aerial／Ground 各 8 experts，無 E6、E7 或 Frozen。Graph Top-64 固定。

## 官方來源與範圍

固定 upstream commit `22ff906c28c63144d382c160d097b0de6f4f0510`。官方 LAGPeR YAML 定義 Expert Top-3；CARGO YAML 採 Top-2。Router 使用指定 Top-K 取 logits 並做 softmax，dispatch 依 Top-K 數執行。LAGPeR 的 Top-3 復現只涵蓋這項官方設定，仍使用既有團隊的資料與訓練流程。 [LAGPeR 官方設定](https://github.com/Cat-Zero/ViSA/blob/22ff906c28c63144d382c160d097b0de6f4f0510/configs/LAGPeR/visa.yml) · [官方 Router](https://github.com/Cat-Zero/ViSA/blob/22ff906c28c63144d382c160d097b0de6f4f0510/fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py)

| 條件 | 官方 YAML | 團隊有效設定 |
| --- | --- | --- |
| 訓練資料載入 workers | 8 | 預設沿用 YAML 的 8，可由本機覆寫。既有 run 維持已鎖定的 worker 數。 |
| Checkpoint 間隔 | 5 epochs | 每 2 epochs 保存最新完整檔 |
| 評估 batch／workers | 384／4 | 128／0 |
| 訓練內 EvalHook | 評估週期 50，官方 hook 也可於最後執行 | 正式訓練停用，固定 E120 後才允許評估 |
| Activation Checkpointing | 原始配置無團隊 AC 開關 | 啟用 |
| 初始化與輸出位置 | 相對權重與 `logs/LAGPeR/ViSA` | 正式啟動時載入固定 JX，由原 Run ID 決定正式輸出路徑 |
| 初始化類型與 optimizer 分組 | 依官方預設 | 顯式關閉 PersonViT，沿用團隊 encoder 分組規則；JX factor 為 1 |

## 核對與交付

`L-R0` 和新組的 resolved config 差異只有 `MODEL.BACKBONE.TOP_K`。新組使用獨立任務、run 目錄、設定／資料指紋及 HF 路徑。沿用 B128、每 ID 8 張、318 steps／epoch、E120、seed 0、SGD LR 0.008、momentum 0.9、weight decay 0.0001、warmup 2000、cosine、AMP 和原有 loss。

AG、GA、GAG 各報 Rank-1／mAP。正式主表列 Plain；αQE 和 RR 列附表。以同一已公開且驗證的 E120 評分。Top-K 差值定義為 Top-2 − Top-3，同一硬體、同一視角才算效率差。Published 數據保留獨立來源，待測項目保留空白。

驗收入口為 `python -m unittest discover -s tests -v`。先比對原 16 組的 spec 與 resolved YAML SHA256，再用 CPU 合成混合視角 batch 檢查各組 Expert 實際 dispatch、正規化與輸出。Registry 測試使用隔離 bare repo，驗證新增、重跑及既有 Lease 保留。正式訓練、正式 test、HF 上傳與真實權重下載留待真實 E120 流程。
