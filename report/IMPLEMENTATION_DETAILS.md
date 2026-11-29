# 實作細節

CARGO B256、4 instances/ID、預期 200 steps/epoch、prompt 16×2。LAGPeR B128、8 instances/ID、步數由實際訓練清單與鎖定基線取得、prompt 8×2。兩資料集固定 E120、seed0、SGD momentum .9、base LR .008、warmup 2000、cosine、最低 LR 1.6e-6、weight decay .0001、AMP 與 AC。PV 預訓練 LR 為 0.2 倍，Frozen encoder 排除於 optimizer。測試 batch 128。LAGPeR M00 復現官方 Expert Top-3，沿用團隊訓練協議。原 L-R0 及其他 15 組保留 Top-2。
