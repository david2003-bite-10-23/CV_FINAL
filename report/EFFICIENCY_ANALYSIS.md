# 效率

共同硬體以 FP32、256×128、batch 1，先 warmup 50 次再記 200 個模型 CUDA event，兩次反序。Params 分總量、可訓練與推論，FLOP counter 附不支援的 ops。後處理與抽特徵獨立計時。

| 模型 | 共同硬體 | 視角 | Total | Trainable | GFLOPs | Latency (ms) | GPU |
|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — |

LAGPeR 共用硬體效率差值（Top-2 − Top-3）

| 視角 | 參數量差 | GFLOPs 差 | Latency 差 (ms) |
|---|---|---|---|
| Aerial | — | — | — |
| Ground | — | — | — |
