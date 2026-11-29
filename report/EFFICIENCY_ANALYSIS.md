# 效率

共同硬體以 FP32、256×128、batch 1，先 warmup 50 次再記 200 個模型 CUDA event，兩次反序。Params 分總量、可訓練與推論，FLOP counter 附不支援的 ops。後處理與抽特徵獨立計時。

| 模型 | 共同硬體 | 視角 | Total | Trainable | GFLOPs | Latency (ms) | GPU |
|---|---|---|---|---|---|---|---|
| C-R0 | False | Aerial | 275618328 | 275616024 | 42.060 | 16.996 | NVIDIA GeForce RTX 5070 Ti |
| C-R0 | False | Ground | 275618328 | 275616024 | 42.060 | 16.952 | NVIDIA GeForce RTX 5070 Ti |
| C-F-PV4 | False | Aerial | 190397964 | 190395660 | 42.060 | 18.347 | NVIDIA GeForce RTX 5070 Ti |
| C-F-PV4 | False | Ground | 190397964 | 190395660 | 42.060 | 19.107 | NVIDIA GeForce RTX 5070 Ti |

LAGPeR 共用硬體效率差值（Top-2 − Top-3）

| 視角 | 參數量差 | GFLOPs 差 | Latency 差 (ms) |
|---|---|---|---|
| Aerial | — | — | — |
| Ground | — | — | — |
