# 實作細節

CARGO B256、4 instances/ID、預期 200 steps/epoch、prompt 16×2。LAGPeR B128、8 instances/ID、步數由實際訓練清單與鎖定基線取得、prompt 8×2。兩資料集固定 E120、seed0、SGD momentum .9、base LR .008、warmup 2000、cosine、最低 LR 1.6e-6、weight decay .0001、AMP 與 AC。新版 PersonViT 的 encoder 和兩個 View Tokens 基準 LR 為 0.0016。Frozen encoder 排除於 optimizer，其 View Tokens 使用 0.0016。JX View Tokens 使用 0.008。既有 C-F-FULL 實際使用 0.008，由原 optimizer 紀錄追溯。測試 batch 128。LAGPeR M00 復現官方 Expert Top-3，沿用團隊訓練協議。原 L-R0 及其餘正式模型保留 Top-2。LAGPeR M11 以 JX8 為對照，固定 Shared／Aerial／Ground 為 7／4／7。LAGPeR M12 沿用 PV8 的 PersonViT E240 初始化，比較每組 8 個 Expert 與 7／4／7，固定 Top-2。
