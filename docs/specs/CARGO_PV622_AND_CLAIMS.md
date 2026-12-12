# CARGO 6/2/2 與認領調整

CARGO 新增 M10（`C-F-PV622`）。沿用正式 CARGO PV4 的 PersonViT E240、B256、200 steps、120 epochs、資料與評估協議。Shared／Aerial／Ground Expert 數量依 Pilot 設為 6／2／2，Top-2、Router、Aggregate 和原版 balance loss 保持。各組 Router 維度、Expert 遍歷和 balance loss 的 E 取該組容量。

| CARGO 模型 | Sky / Ground View Token 實際 LR | 處理 |
| --- | --- | --- |
| M02 PV8 | 0.008 / 0.008 | [舊 run](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/results/retired/C-F-PV8/bad79572a548401095817dfabb5c347d/optimizer_groups.json) 退役，重新開放認領 |
| M04 E6 SRCPS | 0.0016 / 0.0016 | [原 run](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/results/runs/C-F-E6/2fe616a54f354f3887fe6779fe800c1a/optimizer_groups.json) 保留 |
| M06 Full | 0.008 / 0.008 | [舊 run](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/results/retired/C-F-FULL/ed7015b6fb77429da5773b348e302271/optimizer_groups.json) 退役，暫停認領 |

PersonViT 新 run 的 View Tokens 使用 0.0016。退役紀錄保留 E120 身分、結果、最佳化器證據及原權重來源，從正式彙總和 Model Zoo 退出。兩資料集 Full／Frozen Full 均暫停新認領。既有未退役 run 的身分和證據保留。共同效能任務等待 14 組啟用模型的 E120，保留先前量測紀錄。

LAGPeR 全系列使用 [E20 選參版 Retrieval](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/docs/LAGPER_RETRIEVAL_E20.md) 重現補充表，包含 αQE（k=3、α=3）與 Re-ranking（k1=20、k2=6、λ=0.15）。
