# ViSA Final 1536D｜Full 發布範圍

依 12/11 最終更正，本版只有一種正式架構 Proposed 1536D Full，分別在 CARGO（C-F-1536-FULL）和 LAGPeR（L-F-1536-FULL）訓練。沒有新消融或 Frozen 組。既有模型、控制組、歷史結果及認領保留原身分。此範圍取代原附件的矩陣；附件其他適用的資料、完整方法、驗收、授權及發布條件沿用。

## 最終架構

PersonViT Teacher E240 初始化 ViT-B/16，採 v3 的共享 AFM ×12、H ReID、GRL、Intra、Cross Mapper、F ReID、Inter、V CE 及獨立冷啟動 Memory Banks。PV8 原生 ETGM／DLFM 接 H 取代原 invariant global guidance，其餘沿用各資料集原生 PV8 設定。Global F 和 Local L 各以自己的已訓練 BNNeck 輸出，串接後做 FP32 L2 正規化，固定 1536D，以官方 Plain cosine 評估。保留 v3 與原版 PV8 分支 loss。

| ID | Dataset | Physical batch | Instances/PID | Steps/epoch | Epochs |
| --- | --- | ---: | ---: | ---: | ---: |
| C-F-1536-FULL | CARGO | 256 | 4 | 200 | 120 |
| L-F-1536-FULL | LAGPeR | 128 | 8 | 318 | 120 |

兩個訓練均由官方 train 的各資料集原始 Teacher E240 與可重現的新模組 E0 開始。SGD／cosine、warmup 2,000、seed 0、AMP／AC 強制開啟、每兩個 epoch 保存最新完整 checkpoint。View Tokens 與 encoder LR 0.0016，其餘活躍新模組 LR 0.008。官方測試在 E120 封存後開放。

只有對應 physical batch、梯度、checkpoint／optimizer／scaler／sampler／Bank、AC／BN、固定 1536D 讀出驗收通過並經審核的 ID 才能開放認領。正式 E120 由組員認領後啟動。

[程式和指令](../FINAL_1536_OPERATIONS.md) · [驗收和限制](../FINAL_1536_ACCEPTANCE.md)

原附件 SHA256：f67836562b31bc71db313e3d41f4ed2023715a1db77eefe44137e0345a865370
