# ViSA 期末研究資料包

v1.5 SHA256 `d43cae0d1bbdcc587c1ad8e401fbdcca0231ab662844617c143e46ffd14c8885`

官方來源 `22ff906c28c63144d382c160d097b0de6f4f0510`。團隊來源 `768b863d0cbc96cc549d3a395083fea8bf78299e`。狀態快照 `e3b5788bd78b8bfa36f683f3c003ab379849cc01`。

完成 **0/22（0%）**。TODO 4 · RUNNING 18 · COMPLETED 0。

狀態來源 e3b5788bd78b8bfa36f683f3c003ab379849cc01，同步時間 2026-12-08T03:22:05+00:00。

## 共同效能 Checklist

| 任務 | 負責人 | 狀態 | 可用 E120 鎖 | 驗證量測 |
|---|---|---|---|---|
| PROJECT-EFFICIENCY | — | 未認領・待核對全部權重與共同硬體 | 18/18 | 0/18 |


# 研究動機

跨空地行人辨識同時受到視角、裁切、尺度、遮擋和光照影響。ViSA 以視角共通與特定的特徵支撐檢索。此研究檢驗 PersonViT 初始化、Expert 數量及兩項固定改進在 CARGO 與 LAGPeR 的效果。作者、學號與貢獻分工待組員填寫私有報告輸入。



# ViSA 原始架構

RGB 256×128 送入 ViT-B/16，寬度 768。CARGO 以 stride 12×12 形成 210 個 patch，LAGPeR 以 12×10 形成 252 個。VAB 有 CLS、view 與 patch tokens。ETGM 以 INV 路由 Shared，SPE 依視角路由 Aerial 或 Ground，使用三個 Expert bank，按設定選取 Expert 並對選中的 logits 做 softmax。正式矩陣中只有 LAGPeR M00 採官方 Top-3。原版 expert 以學習到的 prompt 查詢其輸入，分支輸出送入 DLFM 的 shared GCN。DLFM 以兩組 cosine 分數各選 64，gather 原始特徵，拼接語意 token 並建圖，接 attention、FFN 與融合。檢索用 1536 維全域與局部合併特徵。Loss 有全域／局部 identity CE 和 triplet，另有 view CE、正交與原 MoE 負載平衡。程式保留官方共享 GCN 與原梯度路徑，完整設定須核對各 run 的 resolved config。



# 改進架構

Full 使用 PersonViT Teacher E240、每組四個 experts、E6 和 E7。E6 保護原始 48，從 rank 49–96 greedy 補 16。R 是逐圖逐分支 min-max cosine。局部冗餘為 max(正 cosine × Gaussian grid proximity)，λ=.10、σ=1。SPE 再對已選 INV 的同一格扣 β=.03，重疊仍允許。E7 三組各用 768→64→4 MLP，中間 GELU。訓練負載平衡採 4 Σ stopgrad(fᵢ) pᵢ，fᵢ 由實際 Top-2 dispatch 計數，pᵢ 取完整 FP32 softmax 平均，保留 group reduction 與 0.0001 係數。E5、Depth、Mask 與 Parsing 屬歷史研究。



# 實作細節

CARGO B256、4 instances/ID、預期 200 steps/epoch、prompt 16×2。LAGPeR B128、8 instances/ID、步數由實際訓練清單與鎖定基線取得、prompt 8×2。兩資料集固定 E120、seed0、SGD momentum .9、base LR .008、warmup 2000、cosine、最低 LR 1.6e-6、weight decay .0001、AMP 與 AC。新版 PersonViT 的 encoder 和兩個 View Tokens 基準 LR 為 0.0016。Frozen encoder 排除於 optimizer，其 View Tokens 使用 0.0016。JX View Tokens 使用 0.008。既有 C-F-FULL 實際使用 0.008，由原 optimizer 紀錄追溯。測試 batch 128。LAGPeR M00 復現官方 Expert Top-3，沿用團隊訓練協議。原 L-R0 及其餘正式模型保留 Top-2。LAGPeR M11 以 JX8 為對照，固定 Shared／Aerial／Ground 為 7／4／7。LAGPeR M12 沿用 PV8 的 PersonViT E240 初始化，比較每組 8 個 Expert 與 7／4／7，固定 Top-2。



# 資料集

CARGO Pilot 固定 2250/250 identities，181 steps 為本機 E3–E7 完整批次數。正式 CARGO 使用完整官方 train，CARGO 測試為 ALL、AG、GG、AA。LAGPeR 保留 AG、GA、GAG。官方測試清單只在鎖定 E120 後載入，按官方 camera/view 排除規則。未取得本機 LAGPeR 完整資料的分割統計。



# 實驗設計

同一資料集各做 JX8、PV8、PV4、E6、E7、Full、Frozen PV8、Frozen Full。現行矩陣共 22 個 E120 任務，其中 18 組啟用。E6/E7 各自為一個不可拆的因子，固定因素交互作用為 Full−E6−E7+PV4。JX8 與 PV8 同時存在初始化及預訓練 LR 政策差異。



# 正式主結果

以下每格均為 Rank-1 / mAP。ViSA published 列為原論文的對照結果。空值代表正式結果待驗收。

## CARGO 正式 Plain 主表

| 模型 | ALL | AG | GG | AA |
|---|---|---|---|---|
| ViSA published（Table 1） | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 |
| M01 JX8 † | 68.91 / 64.59 | 69.15 / 68.16 | 85.71 / 82.02 | 77.50 / 66.99 |
| M02 PV8 | 74.36 / 69.31 | 76.60 / 72.38 | 88.39 / 84.95 | 85.00 / 71.22 |
| M03 PV4 † | 74.04 / 69.90 | 73.40 / 72.24 | 86.61 / 84.13 | 80.00 / 69.70 |
| M04 E6 SRCPS | 72.76 / 68.55 | 74.47 / 71.74 | 87.50 / 83.85 | 82.50 / 69.22 |
| M05 P04 DMGF V2 | 73.40 / 68.80 | 74.47 / 71.35 | 88.39 / 84.28 | 85.00 / 70.17 |
| M06 Full | — | — | — | — |
| M07 Frozen PV8 | — | — | — | — |
| M09 Frozen Full | — | — | — | — |
| M10 PV4 Asym 6/2/2 | 74.68 / 69.55 | 74.47 / 72.87 | 88.39 / 84.71 | 85.00 / 71.87 |
| M13 Parts + View-Adv † | 78.85 / 72.35 | 77.66 / 73.62 | 86.61 / 83.91 | 75.00 / 74.19 |

† 外部訓練：M01 來自 `wyw211/cv-final-project@22ff906`，與鎖定規格的差異見該 run 的 provenance.json；M03 來自 `wyw211/cv-final-project@a477b54`，與鎖定規格的差異見該 run 的 provenance.json；M13 來自 `wyw211/cv-final-project@768b863`，與鎖定規格的差異見該 run 的 provenance.json。

## LAGPeR 正式 Plain 主表

| 模型 | AG | GA | GAG |
|---|---|---|---|
| ViSA published（Table 4） | 41.37 / 30.42 | 35.06 / 33.59 | 25.61 / 20.31 |
| M01 JX8 | 39.63 / 29.05 | 34.01 / 32.42 | 22.72 / 18.30 |
| M02 PV8 | 68.78 / 54.13 | 57.09 / 55.99 | 47.21 / 40.04 |
| M03 PV4 | 69.30 / 54.10 | 57.94 / 56.40 | 47.01 / 40.06 |
| M04 E6 SRCPS | 69.73 / 54.10 | 57.94 / 56.38 | 47.05 / 40.00 |
| M05 P04 DMGF V2 | 69.24 / 54.14 | 57.75 / 56.36 | 46.65 / 39.98 |
| M06 Full | — | — | — |
| M07 Frozen PV8 | 19.70 / 12.93 | 15.79 / 14.98 | 5.38 / 4.53 |
| M09 Frozen Full | — | — | — |
| M00 Official JX8 Top-3 | 40.64 / 29.49 | 33.95 / 32.52 | 22.52 / 18.19 |
| M11 JX Asym 7/4/7 | 41.23 / 30.00 | 33.98 / 33.10 | 22.62 / 18.50 |
| M12 PersonViT Asym 7/4/7 | 69.47 / 54.08 | 57.91 / 56.33 | 47.05 / 39.99 |
| M13 Parts + View-Adv † | 69.73 / 55.15 | 58.80 / 56.88 | 48.88 / 41.77 |

† 外部訓練：M13 來自 `wyw211/cv-final-project@e50bb23`，與鎖定規格的差異見該 run 的 provenance.json。


# 消融

百分點由同資料集同協議的 Plain 成績計算。PV8 對 PV4 隔離 Expert 數量，PV4/E6/E7/Full 組成 2×2，Frozen 比較同初始化與同凍結範圍。

## CARGO 消融差值（R1 / mAP 百分點）

| 比較 | ALL | AG | GG | AA |
|---|---|---|---|---|
| 預訓練組合與 LR | +5.45 / +4.73 | +7.45 / +4.22 | +2.68 / +2.93 | +7.50 / +4.23 |
| 4 vs 8 Experts | -0.32 / +0.59 | -3.19 / -0.14 | -1.79 / -0.82 | -5.00 / -1.52 |
| E6−PV4 | -1.28 / -1.35 | +1.06 / -0.50 | +0.89 / -0.28 | +2.50 / -0.48 |
| E7−PV4 | -0.64 / -1.10 | +1.06 / -0.90 | +1.79 / +0.15 | +5.00 / +0.47 |
| Full−E7 | — / — | — / — | — / — | — / — |
| Full−E6 | — / — | — / — | — / — | — / — |
| 交互作用 | — / — | — / — | — / — | — / — |
| Frozen Full−Frozen PV8 | — / — | — / — | — / — | — / — |
| Frozen PV8−PV8 | — / — | — / — | — / — | — / — |
| Frozen Full−Full | — / — | — / — | — / — | — / — |

## LAGPeR 消融差值（R1 / mAP 百分點）

| 比較 | AG | GA | GAG |
|---|---|---|---|
| Top-2 − Top-3（L-R0 − L-R0-OFFICIAL） | -1.02 / -0.43 | +0.07 / -0.11 | +0.20 / +0.11 |
| 預訓練組合與 LR | +29.15 / +25.08 | +23.08 / +23.57 | +24.49 / +21.74 |
| 4 vs 8 Experts | +0.53 / -0.04 | +0.85 / +0.42 | -0.20 / +0.02 |
| E6−PV4 | +0.43 / +0.00 | +0.00 / -0.02 | +0.03 / -0.06 |
| E7−PV4 | -0.07 / +0.04 | -0.20 / -0.04 | -0.36 / -0.08 |
| Full−E7 | — / — | — / — | — / — |
| Full−E6 | — / — | — / — | — / — |
| 交互作用 | — / — | — / — | — / — |
| Frozen Full−Frozen PV8 | — / — | — / — | — / — |
| Frozen PV8−PV8 | -49.08 / -41.20 | -41.30 / -41.01 | -41.83 / -35.51 |
| Frozen Full−Full | — / — | — / — | — / — |


# Frozen

Freeze 包含 patch embedding、pos_embed、CLS、全 ViT blocks、base norm 與 b1。原 ViSA 新增 view/task tokens、Expert、共享 GCN 和 ReID heads 保持可訓練。檢查 encoder 初末 hash、參數梯度與 optimizer exclusion，並保持凍結 blocks 的 eval mode。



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

# 後處理

Plain 使用 cosine。αQE 固定 k=2、α=3，歸一化 gallery expansion 後再 query expansion。Re-ranking 固定 k1=20、k2=6、λ=.3，用 k-reciprocal Jaccard 與原 cosine 距離混合。兩種後處理各自執行，PID 只用於評分。

| 模型 | 方法 | 每協議 Rank-1 / mAP 與檢索時間 |
|---|---|---|
| C-R0 | plain | ALL 68.91 / 64.59 (Δ +0.00/+0.00 pp, 0.107s, Δ +0.000s) · AG 69.15 / 68.16 (Δ +0.00/+0.00 pp, 0.038s, Δ +0.000s) · GG 85.71 / 82.02 (Δ +0.00/+0.00 pp, 0.042s, Δ +0.000s) · AA 77.50 / 66.99 (Δ +0.00/+0.00 pp, 0.019s, Δ +0.000s) |
| C-R0 | alpha_qe | ALL 73.40 / 69.02 (Δ +4.49/+4.43 pp, 74.390s, Δ +74.283s) · AG 73.40 / 72.15 (Δ +4.26/+3.98 pp, 29.520s, Δ +29.483s) · GG 87.50 / 84.54 (Δ +1.79/+2.52 pp, 29.640s, Δ +29.599s) · AA 72.50 / 68.52 (Δ -5.00/+1.53 pp, 9.762s, Δ +9.742s) |
| C-R0 | reranking | ALL 70.83 / 66.81 (Δ +1.92/+2.22 pp, 104.897s, Δ +104.790s) · AG 72.34 / 73.71 (Δ +3.19/+5.55 pp, 38.820s, Δ +38.783s) · GG 85.71 / 82.81 (Δ +0.00/+0.79 pp, 38.973s, Δ +38.932s) · AA 60.00 / 57.02 (Δ -17.50/-9.97 pp, 18.649s, Δ +18.629s) |
| C-F-PV8 | plain | ALL 74.36 / 69.31 (Δ +0.00/+0.00 pp, 0.062s, Δ +0.000s) · AG 76.60 / 72.38 (Δ +0.00/+0.00 pp, 0.027s, Δ +0.000s) · GG 88.39 / 84.95 (Δ +0.00/+0.00 pp, 0.032s, Δ +0.000s) · AA 85.00 / 71.22 (Δ +0.00/+0.00 pp, 0.015s, Δ +0.000s) |
| C-F-PV8 | alpha_qe | ALL 77.56 / 73.87 (Δ +3.21/+4.56 pp, 72.745s, Δ +72.683s) · AG 77.66 / 77.65 (Δ +1.06/+5.27 pp, 27.823s, Δ +27.796s) · GG 89.29 / 89.58 (Δ +0.89/+4.63 pp, 27.687s, Δ +27.655s) · AA 80.00 / 71.72 (Δ -5.00/+0.49 pp, 9.435s, Δ +9.420s) |
| C-F-PV8 | reranking | ALL 75.96 / 72.91 (Δ +1.60/+3.60 pp, 83.931s, Δ +83.869s) · AG 74.47 / 73.51 (Δ -2.13/+1.13 pp, 31.170s, Δ +31.144s) · GG 90.18 / 87.20 (Δ +1.79/+2.25 pp, 31.374s, Δ +31.343s) · AA 77.50 / 69.29 (Δ -7.50/-1.93 pp, 13.943s, Δ +13.928s) |
| C-F-PV4 | plain | ALL 74.04 / 69.90 (Δ +0.00/+0.00 pp, 0.108s, Δ +0.000s) · AG 73.40 / 72.24 (Δ +0.00/+0.00 pp, 0.037s, Δ +0.000s) · GG 86.61 / 84.13 (Δ +0.00/+0.00 pp, 0.044s, Δ +0.000s) · AA 80.00 / 69.70 (Δ +0.00/+0.00 pp, 0.019s, Δ +0.000s) |
| C-F-PV4 | alpha_qe | ALL 77.88 / 73.38 (Δ +3.85/+3.48 pp, 92.183s, Δ +92.075s) · AG 74.47 / 75.79 (Δ +1.06/+3.55 pp, 36.380s, Δ +36.342s) · GG 91.07 / 89.03 (Δ +4.46/+4.90 pp, 35.619s, Δ +35.575s) · AA 80.00 / 73.12 (Δ +0.00/+3.42 pp, 11.925s, Δ +11.906s) |
| C-F-PV4 | reranking | ALL 79.81 / 74.32 (Δ +5.77/+4.42 pp, 139.797s, Δ +139.689s) · AG 73.40 / 73.72 (Δ +0.00/+1.48 pp, 37.893s, Δ +37.856s) · GG 92.86 / 87.19 (Δ +6.25/+3.06 pp, 39.211s, Δ +39.168s) · AA 72.50 / 66.60 (Δ -7.50/-3.10 pp, 22.650s, Δ +22.631s) |
| C-F-E6 | plain | ALL 72.76 / 68.55 (Δ +0.00/+0.00 pp, 0.066s, Δ +0.000s) · AG 74.47 / 71.74 (Δ +0.00/+0.00 pp, 0.040s, Δ +0.000s) · GG 87.50 / 83.85 (Δ +0.00/+0.00 pp, 0.040s, Δ +0.000s) · AA 82.50 / 69.22 (Δ +0.00/+0.00 pp, 0.018s, Δ +0.000s) |
| C-F-E6 | alpha_qe | ALL 76.92 / 72.66 (Δ +4.17/+4.11 pp, 73.583s, Δ +73.517s) · AG 75.53 / 75.70 (Δ +1.06/+3.96 pp, 27.059s, Δ +27.018s) · GG 90.18 / 88.74 (Δ +2.68/+4.89 pp, 27.138s, Δ +27.098s) · AA 82.50 / 71.34 (Δ +0.00/+2.13 pp, 9.116s, Δ +9.098s) |
| C-F-E6 | reranking | ALL 76.92 / 71.38 (Δ +4.17/+2.83 pp, 83.361s, Δ +83.295s) · AG 72.34 / 72.34 (Δ -2.13/+0.60 pp, 31.195s, Δ +31.155s) · GG 85.71 / 84.38 (Δ -1.79/+0.53 pp, 31.446s, Δ +31.407s) · AA 72.50 / 66.98 (Δ -10.00/-2.24 pp, 13.897s, Δ +13.878s) |
| C-F-E7 | plain | ALL 73.40 / 68.80 (Δ +0.00/+0.00 pp, 0.072s, Δ +0.000s) · AG 74.47 / 71.35 (Δ +0.00/+0.00 pp, 0.029s, Δ +0.000s) · GG 88.39 / 84.28 (Δ +0.00/+0.00 pp, 0.033s, Δ +0.000s) · AA 85.00 / 70.17 (Δ +0.00/+0.00 pp, 0.015s, Δ +0.000s) |
| C-F-E7 | alpha_qe | ALL 78.21 / 73.27 (Δ +4.81/+4.47 pp, 73.002s, Δ +72.929s) · AG 78.72 / 75.80 (Δ +4.26/+4.45 pp, 27.348s, Δ +27.319s) · GG 91.07 / 90.04 (Δ +2.68/+5.76 pp, 27.472s, Δ +27.439s) · AA 85.00 / 71.65 (Δ +0.00/+1.48 pp, 9.370s, Δ +9.355s) |
| C-F-E7 | reranking | ALL 77.56 / 71.76 (Δ +4.17/+2.96 pp, 84.561s, Δ +84.489s) · AG 75.53 / 73.52 (Δ +1.06/+2.18 pp, 30.859s, Δ +30.830s) · GG 87.50 / 85.23 (Δ -0.89/+0.95 pp, 31.000s, Δ +30.967s) · AA 77.50 / 70.08 (Δ -7.50/-0.08 pp, 13.809s, Δ +13.794s) |
| C-F-FULL | plain | ALL — · AG — · GG — · AA — |
| C-F-FULL | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-FULL | reranking | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | plain | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-Z-PV8 | reranking | ALL — · AG — · GG — · AA — |
| C-Z-FULL | plain | ALL — · AG — · GG — · AA — |
| C-Z-FULL | alpha_qe | ALL — · AG — · GG — · AA — |
| C-Z-FULL | reranking | ALL — · AG — · GG — · AA — |
| L-R0 | plain | AG 39.63 / 29.05 (Δ +0.00/+0.00 pp, 0.703s, Δ +0.000s) · GA 34.01 / 32.42 (Δ +0.00/+0.00 pp, 0.219s, Δ +0.000s) · GAG 22.72 / 18.30 (Δ +0.00/+0.00 pp, 0.516s, Δ +0.000s) |
| L-R0 | alpha_qe | AG 40.41 / 33.91 (Δ +0.79/+4.86 pp, 25.813s, Δ +25.110s) · GA 34.60 / 38.53 (Δ +0.59/+6.11 pp, 6.766s, Δ +6.547s) · GAG 23.83 / 21.87 (Δ +1.12/+3.57 pp, 42.000s, Δ +41.484s) |
| L-R0 | reranking | AG 37.59 / 31.89 (Δ -2.04/+2.83 pp, 31.188s, Δ +30.485s) · GA 31.88 / 35.23 (Δ -2.13/+2.82 pp, 17.172s, Δ +16.953s) · GAG 25.08 / 23.30 (Δ +2.36/+5.00 pp, 46.344s, Δ +45.828s) |
| L-F-PV8 | plain | AG 68.78 / 54.13 (Δ +0.00/+0.00 pp, 0.120s, Δ +0.000s) · GA 57.09 / 55.99 (Δ +0.00/+0.00 pp, 0.063s, Δ +0.000s) · GAG 47.21 / 40.04 (Δ +0.00/+0.00 pp, 0.183s, Δ +0.000s) |
| L-F-PV8 | alpha_qe | AG 68.12 / 59.77 (Δ -0.66/+5.64 pp, 7.218s, Δ +7.098s) · GA 58.37 / 61.83 (Δ +1.28/+5.84 pp, 1.898s, Δ +1.836s) · GAG 48.62 / 45.33 (Δ +1.41/+5.29 pp, 12.221s, Δ +12.038s) |
| L-F-PV8 | reranking | AG 64.58 / 57.69 (Δ -4.20/+3.55 pp, 13.517s, Δ +13.397s) · GA 55.09 / 58.48 (Δ -2.00/+2.49 pp, 6.543s, Δ +6.480s) · GAG 51.77 / 49.46 (Δ +4.56/+9.42 pp, 19.426s, Δ +19.243s) |
| L-F-PV4 | plain | AG 69.30 / 54.10 (Δ +0.00/+0.00 pp, 0.160s, Δ +0.000s) · GA 57.94 / 56.40 (Δ +0.00/+0.00 pp, 0.082s, Δ +0.000s) · GAG 47.01 / 40.06 (Δ +0.00/+0.00 pp, 0.241s, Δ +0.000s) |
| L-F-PV4 | alpha_qe | AG 68.48 / 60.02 (Δ -0.82/+5.92 pp, 9.744s, Δ +9.584s) · GA 58.44 / 62.26 (Δ +0.49/+5.86 pp, 2.924s, Δ +2.842s) · GAG 48.36 / 45.39 (Δ +1.35/+5.32 pp, 15.985s, Δ +15.744s) |
| L-F-PV4 | reranking | AG 64.25 / 57.57 (Δ -5.06/+3.48 pp, 14.164s, Δ +14.004s) · GA 55.09 / 58.90 (Δ -2.86/+2.50 pp, 6.732s, Δ +6.650s) · GAG 51.51 / 49.15 (Δ +4.50/+9.08 pp, 19.836s, Δ +19.595s) |
| L-F-E6 | plain | AG 69.73 / 54.10 (Δ +0.00/+0.00 pp, 0.119s, Δ +0.000s) · GA 57.94 / 56.38 (Δ +0.00/+0.00 pp, 0.064s, Δ +0.000s) · GAG 47.05 / 40.00 (Δ +0.00/+0.00 pp, 0.203s, Δ +0.000s) |
| L-F-E6 | alpha_qe | AG 68.48 / 59.91 (Δ -1.25/+5.81 pp, 7.189s, Δ +7.070s) · GA 58.50 / 62.07 (Δ +0.56/+5.68 pp, 1.903s, Δ +1.839s) · GAG 48.46 / 45.30 (Δ +1.41/+5.29 pp, 11.814s, Δ +11.611s) |
| L-F-E6 | reranking | AG 64.08 / 57.56 (Δ -5.65/+3.46 pp, 13.676s, Δ +13.557s) · GA 54.92 / 58.86 (Δ -3.02/+2.48 pp, 6.469s, Δ +6.405s) · GAG 51.48 / 49.27 (Δ +4.43/+9.27 pp, 19.376s, Δ +19.173s) |
| L-F-E7 | plain | AG 69.24 / 54.14 (Δ +0.00/+0.00 pp, 0.157s, Δ +0.000s) · GA 57.75 / 56.36 (Δ +0.00/+0.00 pp, 0.085s, Δ +0.000s) · GAG 46.65 / 39.98 (Δ +0.00/+0.00 pp, 0.222s, Δ +0.000s) |
| L-F-E7 | alpha_qe | AG 68.25 / 60.00 (Δ -0.98/+5.86 pp, 9.496s, Δ +9.339s) · GA 58.57 / 62.22 (Δ +0.82/+5.86 pp, 2.808s, Δ +2.724s) · GAG 48.69 / 45.30 (Δ +2.04/+5.32 pp, 14.818s, Δ +14.597s) |
| L-F-E7 | reranking | AG 64.64 / 57.62 (Δ -4.60/+3.48 pp, 14.117s, Δ +13.960s) · GA 54.96 / 58.80 (Δ -2.79/+2.44 pp, 6.883s, Δ +6.798s) · GAG 51.25 / 49.10 (Δ +4.60/+9.12 pp, 19.774s, Δ +19.552s) |
| L-F-FULL | plain | AG — · GA — · GAG — |
| L-F-FULL | alpha_qe | AG — · GA — · GAG — |
| L-F-FULL | reranking | AG — · GA — · GAG — |
| L-Z-PV8 | plain | AG 19.70 / 12.93 (Δ +0.00/+0.00 pp, 0.128s, Δ +0.000s) · GA 15.79 / 14.98 (Δ +0.00/+0.00 pp, 0.063s, Δ +0.000s) · GAG 5.38 / 4.53 (Δ +0.00/+0.00 pp, 0.182s, Δ +0.000s) |
| L-Z-PV8 | alpha_qe | AG 17.70 / 12.36 (Δ -2.00/-0.57 pp, 7.497s, Δ +7.369s) · GA 16.32 / 17.86 (Δ +0.53/+2.88 pp, 1.864s, Δ +1.801s) · GAG 5.84 / 5.20 (Δ +0.46/+0.67 pp, 12.185s, Δ +12.004s) |
| L-Z-PV8 | reranking | AG 13.23 / 10.96 (Δ -6.47/-1.97 pp, 13.777s, Δ +13.650s) · GA 10.64 / 12.95 (Δ -5.15/-2.03 pp, 6.561s, Δ +6.498s) · GAG 6.70 / 5.81 (Δ +1.31/+1.28 pp, 19.806s, Δ +19.624s) |
| L-Z-FULL | plain | AG — · GA — · GAG — |
| L-Z-FULL | alpha_qe | AG — · GA — · GAG — |
| L-Z-FULL | reranking | AG — · GA — · GAG — |
| L-R0-OFFICIAL | plain | AG 40.64 / 29.49 (Δ +0.00/+0.00 pp, 0.718s, Δ +0.000s) · GA 33.95 / 32.52 (Δ +0.00/+0.00 pp, 0.203s, Δ +0.000s) · GAG 22.52 / 18.19 (Δ +0.00/+0.00 pp, 0.469s, Δ +0.000s) |
| L-R0-OFFICIAL | alpha_qe | AG 40.54 / 34.08 (Δ -0.10/+4.59 pp, 22.266s, Δ +21.548s) · GA 34.50 / 38.34 (Δ +0.56/+5.82 pp, 6.141s, Δ +5.938s) · GAG 23.87 / 21.75 (Δ +1.35/+3.56 pp, 31.594s, Δ +31.125s) |
| L-R0-OFFICIAL | reranking | AG 37.79 / 32.11 (Δ -2.86/+2.63 pp, 20.844s, Δ +20.126s) · GA 31.06 / 34.98 (Δ -2.89/+2.46 pp, 10.688s, Δ +10.485s) · GAG 25.25 / 23.32 (Δ +2.72/+5.13 pp, 34.640s, Δ +34.171s) |
| C-F-PV622 | plain | ALL 74.68 / 69.55 (Δ +0.00/+0.00 pp, 0.063s, Δ +0.000s) · AG 74.47 / 72.87 (Δ +0.00/+0.00 pp, 0.037s, Δ +0.000s) · GG 88.39 / 84.71 (Δ +0.00/+0.00 pp, 0.031s, Δ +0.000s) · AA 85.00 / 71.87 (Δ +0.00/+0.00 pp, 0.015s, Δ +0.000s) |
| C-F-PV622 | alpha_qe | ALL 80.45 / 74.72 (Δ +5.77/+5.17 pp, 72.208s, Δ +72.146s) · AG 80.85 / 78.94 (Δ +6.38/+6.07 pp, 27.415s, Δ +27.378s) · GG 91.96 / 90.09 (Δ +3.57/+5.37 pp, 27.693s, Δ +27.662s) · AA 85.00 / 71.91 (Δ +0.00/+0.04 pp, 9.294s, Δ +9.279s) |
| C-F-PV622 | reranking | ALL 78.21 / 73.14 (Δ +3.53/+3.59 pp, 78.047s, Δ +77.985s) · AG 77.66 / 74.98 (Δ +3.19/+2.11 pp, 29.408s, Δ +29.371s) · GG 88.39 / 86.40 (Δ +0.00/+1.69 pp, 29.738s, Δ +29.707s) · AA 65.00 / 64.71 (Δ -20.00/-7.17 pp, 13.336s, Δ +13.320s) |
| L-F-JX747 | plain | AG 41.23 / 30.00 (Δ +0.00/+0.00 pp, 0.123s, Δ +0.000s) · GA 33.98 / 33.10 (Δ +0.00/+0.00 pp, 0.065s, Δ +0.000s) · GAG 22.62 / 18.50 (Δ +0.00/+0.00 pp, 0.174s, Δ +0.000s) |
| L-F-JX747 | alpha_qe | AG 41.27 / 34.65 (Δ +0.03/+4.65 pp, 7.271s, Δ +7.147s) · GA 35.03 / 39.06 (Δ +1.05/+5.96 pp, 2.147s, Δ +2.082s) · GAG 24.43 / 22.17 (Δ +1.81/+3.66 pp, 12.285s, Δ +12.111s) |
| L-F-JX747 | reranking | AG 38.31 / 32.64 (Δ -2.92/+2.64 pp, 14.136s, Δ +14.012s) · GA 32.21 / 35.89 (Δ -1.77/+2.80 pp, 6.679s, Δ +6.614s) · GAG 24.29 / 23.23 (Δ +1.67/+4.73 pp, 19.710s, Δ +19.536s) |
| L-F-PV747 | plain | AG 69.47 / 54.08 (Δ +0.00/+0.00 pp, 0.144s, Δ +0.000s) · GA 57.91 / 56.33 (Δ +0.00/+0.00 pp, 0.083s, Δ +0.000s) · GAG 47.05 / 39.99 (Δ +0.00/+0.00 pp, 0.229s, Δ +0.000s) |
| L-F-PV747 | alpha_qe | AG 68.61 / 60.10 (Δ -0.85/+6.01 pp, 9.436s, Δ +9.293s) · GA 58.50 / 62.23 (Δ +0.59/+5.90 pp, 2.686s, Δ +2.603s) · GAG 48.29 / 45.26 (Δ +1.25/+5.28 pp, 15.129s, Δ +14.900s) |
| L-F-PV747 | reranking | AG 64.77 / 57.53 (Δ -4.69/+3.45 pp, 14.615s, Δ +14.472s) · GA 54.99 / 58.82 (Δ -2.92/+2.48 pp, 6.994s, Δ +6.911s) · GAG 51.48 / 49.26 (Δ +4.43/+9.27 pp, 20.723s, Δ +20.495s) |
| C-F-PARTS | plain | ALL 78.85 / 72.35 (Δ +0.00/+0.00 pp, 0.099s, Δ +0.000s) · AG 77.66 / 73.62 (Δ +0.00/+0.00 pp, 0.037s, Δ +0.000s) · GG 86.61 / 83.91 (Δ +0.00/+0.00 pp, 0.041s, Δ +0.000s) · AA 75.00 / 74.19 (Δ +0.00/+0.00 pp, 0.019s, Δ +0.000s) |
| C-F-PARTS | alpha_qe | ALL 79.17 / 75.65 (Δ +0.32/+3.31 pp, 72.371s, Δ +72.272s) · AG 74.47 / 75.82 (Δ -3.19/+2.20 pp, 28.568s, Δ +28.531s) · GG 90.18 / 87.40 (Δ +3.57/+3.49 pp, 28.642s, Δ +28.602s) · AA 75.00 / 71.74 (Δ +0.00/-2.44 pp, 9.361s, Δ +9.341s) |
| C-F-PARTS | reranking | ALL 77.56 / 74.81 (Δ -1.28/+2.47 pp, 95.482s, Δ +95.383s) · AG 75.53 / 74.62 (Δ -2.13/+1.00 pp, 33.916s, Δ +33.879s) · GG 87.50 / 84.11 (Δ +0.89/+0.20 pp, 33.967s, Δ +33.926s) · AA 80.00 / 76.43 (Δ +5.00/+2.24 pp, 15.352s, Δ +15.332s) |
| L-F-PARTS | plain | AG 69.73 / 55.15 (Δ +0.00/+0.00 pp, 0.201s, Δ +0.000s) · GA 58.80 / 56.88 (Δ +0.00/+0.00 pp, 0.138s, Δ +0.000s) · GAG 48.88 / 41.77 (Δ +0.00/+0.00 pp, 0.352s, Δ +0.000s) |
| L-F-PARTS | alpha_qe | AG 70.09 / 61.65 (Δ +0.36/+6.50 pp, 9.084s, Δ +8.883s) · GA 59.32 / 63.19 (Δ +0.53/+6.31 pp, 2.640s, Δ +2.502s) · GAG 51.08 / 47.21 (Δ +2.20/+5.45 pp, 14.644s, Δ +14.292s) |
| L-F-PARTS | reranking | AG 66.71 / 59.57 (Δ -3.02/+4.43 pp, 16.989s, Δ +16.788s) · GA 56.37 / 59.90 (Δ -2.43/+3.02 pp, 8.315s, Δ +8.177s) · GAG 53.25 / 51.32 (Δ +4.37/+9.55 pp, 24.581s, Δ +24.230s) |

# 歷史研究

結果含上游研究與本機 E3–E7 的可追溯紀錄。低光、Depth、Mask、輕量 Expert 與探索型 Router 各自保留來源，歷史正負結果不代替正式 E120。

| 模型 | 來源 | 協議 | 方法 | R1 | mAP | 證據 |
|---|---|---|---|---|---|---|
| C-P-E3 | local | AA | aqe | 91.57 | 89.94 | IMPORTED |
| C-P-E3 | local | AA | plain | 89.96 | 84.64 | IMPORTED |
| C-P-E3 | local | AA | reranking | 90.36 | 88.13 | IMPORTED |
| C-P-E3 | local | AG | aqe | 88.80 | 89.65 | IMPORTED |
| C-P-E3 | local | AG | plain | 90.00 | 85.99 | IMPORTED |
| C-P-E3 | local | AG | reranking | 89.60 | 89.89 | IMPORTED |
| C-P-E3 | local | ALL | aqe | 93.60 | 92.15 | IMPORTED |
| C-P-E3 | local | ALL | plain | 93.40 | 87.77 | IMPORTED |
| C-P-E3 | local | ALL | reranking | 94.00 | 93.33 | IMPORTED |
| C-P-E3 | local | GG | aqe | 96.00 | 95.12 | IMPORTED |
| C-P-E3 | local | GG | plain | 96.80 | 92.85 | IMPORTED |
| C-P-E3 | local | GG | reranking | 96.80 | 95.50 | IMPORTED |
| C-P-E4 | local | AA | aqe | 91.97 | 90.03 | IMPORTED |
| C-P-E4 | local | AA | plain | 90.76 | 84.53 | IMPORTED |
| C-P-E4 | local | AA | reranking | 91.16 | 88.27 | IMPORTED |
| C-P-E4 | local | AG | aqe | 88.80 | 89.19 | IMPORTED |
| C-P-E4 | local | AG | plain | 90.40 | 85.74 | IMPORTED |
| C-P-E4 | local | AG | reranking | 90.80 | 90.40 | IMPORTED |
| C-P-E4 | local | ALL | aqe | 94.20 | 92.42 | IMPORTED |
| C-P-E4 | local | ALL | plain | 93.80 | 87.72 | IMPORTED |
| C-P-E4 | local | ALL | reranking | 94.00 | 93.24 | IMPORTED |
| C-P-E4 | local | GG | aqe | 95.60 | 95.21 | IMPORTED |
| C-P-E4 | local | GG | plain | 96.40 | 92.85 | IMPORTED |
| C-P-E4 | local | GG | reranking | 96.40 | 95.47 | IMPORTED |
| C-P-E5 | local | AA | plain | 89.96 | 84.15 | IMPORTED |
| C-P-E5 | local | AG | plain | 90.00 | 85.88 | IMPORTED |
| C-P-E5 | local | ALL | plain | 93.40 | 87.72 | IMPORTED |
| C-P-E5 | local | GG | plain | 96.40 | 92.81 | IMPORTED |
| C-P-E6 | local | AA | plain | 91.97 | 84.83 | IMPORTED |
| C-P-E6 | local | AG | plain | 91.20 | 86.33 | IMPORTED |
| C-P-E6 | local | ALL | plain | 94.20 | 87.91 | IMPORTED |
| C-P-E6 | local | GG | plain | 96.40 | 92.98 | IMPORTED |
| C-P-E7 | local | AA | plain | 90.76 | 84.55 | IMPORTED |
| C-P-E7 | local | AG | plain | 90.00 | 86.40 | IMPORTED |
| C-P-E7 | local | ALL | plain | 93.80 | 88.05 | IMPORTED |
| C-P-E7 | local | GG | plain | 96.00 | 93.03 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | base | 94.00 | 87.88 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | flip | 94.00 | 88.46 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.2 a=0.5 (agree 74%) | 93.80 | 87.89 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.2 a=1.0 (agree 74%) | 94.20 | 87.61 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.25 a=0.5 (agree 83%) | 94.00 | 87.90 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.25 a=1.0 (agree 83%) | 94.00 | 87.61 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.3 a=0.5 (agree 86%) | 94.00 | 87.91 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | illum-center t=0.3 a=1.0 (agree 86%) | 94.20 | 87.64 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | cam-center a=0.5 | 94.00 | 88.09 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | cam-center a=1.0 | 94.60 | 87.89 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=1 alpha=1.0 | 94.00 | 92.05 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=1 alpha=3.0 | 94.20 | 92.07 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=2 alpha=1.0 | 93.60 | 92.33 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=2 alpha=3.0 | 93.60 | 92.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=3 alpha=1.0 | 93.60 | 92.54 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k=3 alpha=3.0 | 93.80 | 92.67 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | base | 89.60 | 86.00 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | flip | 90.00 | 86.69 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.2 a=0.5 (agree 76%) | 91.20 | 86.13 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.2 a=1.0 (agree 76%) | 90.00 | 85.83 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.25 a=0.5 (agree 83%) | 90.80 | 86.09 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.25 a=1.0 (agree 83%) | 90.00 | 85.89 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.3 a=0.5 (agree 84%) | 90.80 | 86.17 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | illum-center t=0.3 a=1.0 (agree 84%) | 90.00 | 85.97 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | cam-center a=0.5 | 90.80 | 86.03 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | cam-center a=1.0 | 90.00 | 85.80 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=1 alpha=1.0 | 89.20 | 89.74 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=1 alpha=3.0 | 89.20 | 89.76 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=2 alpha=1.0 | 88.80 | 89.70 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=2 alpha=3.0 | 88.80 | 89.92 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=3 alpha=1.0 | 89.60 | 89.67 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k=3 alpha=3.0 | 89.60 | 89.65 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | base | 91.16 | 84.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | flip | 90.36 | 85.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.2 a=0.5 (agree 71%) | 90.76 | 84.42 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.2 a=1.0 (agree 71%) | 91.16 | 84.28 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.25 a=0.5 (agree 84%) | 91.16 | 84.54 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.25 a=1.0 (agree 84%) | 90.76 | 84.06 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.3 a=0.5 (agree 91%) | 90.76 | 84.52 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | illum-center t=0.3 a=1.0 (agree 91%) | 90.36 | 83.87 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | cam-center a=0.5 | 91.57 | 84.82 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | cam-center a=1.0 | 91.97 | 84.67 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=1 alpha=1.0 | 89.56 | 88.75 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=1 alpha=3.0 | 89.96 | 88.78 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=2 alpha=1.0 | 91.16 | 89.47 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=2 alpha=3.0 | 91.57 | 89.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=3 alpha=1.0 | 90.76 | 89.31 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k=3 alpha=3.0 | 91.16 | 89.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | base | 96.80 | 92.98 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | flip | 97.20 | 93.50 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.2 a=0.5 (agree 75%) | 96.40 | 92.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.2 a=1.0 (agree 75%) | 96.40 | 92.70 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.25 a=0.5 (agree 82%) | 96.40 | 92.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.25 a=1.0 (agree 82%) | 96.40 | 92.70 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.3 a=0.5 (agree 83%) | 96.40 | 92.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | illum-center t=0.3 a=1.0 (agree 83%) | 96.40 | 92.65 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | cam-center a=0.5 | 96.40 | 93.06 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | cam-center a=1.0 | 96.40 | 92.90 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=1 alpha=1.0 | 97.20 | 95.62 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=1 alpha=3.0 | 97.20 | 95.65 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=2 alpha=1.0 | 96.40 | 95.45 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=2 alpha=3.0 | 96.40 | 95.46 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=3 alpha=1.0 | 96.40 | 95.42 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k=3 alpha=3.0 | 96.40 | 95.43 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | base | 94.00 | 87.88 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe k2 a3 | 93.60 | 92.36 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | rerank k1=20 k2=6 l=0.3 | 94.60 | 93.76 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe -> rerank k1=20 k2=6 l=0.3 | 93.00 | 92.82 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL | aqe -> rerank k1=10 k2=6 l=0.3 | 92.60 | 91.69 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | base | 89.60 | 86.00 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe k2 a3 | 88.80 | 89.92 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | rerank k1=20 k2=6 l=0.3 | 90.40 | 90.03 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe -> rerank k1=20 k2=6 l=0.3 | 89.60 | 89.23 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AG | aqe -> rerank k1=10 k2=6 l=0.3 | 89.60 | 90.04 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | base | 91.16 | 84.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe k2 a3 | 91.57 | 89.60 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | rerank k1=20 k2=6 l=0.3 | 90.76 | 88.52 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe -> rerank k1=20 k2=6 l=0.3 | 91.16 | 88.43 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_AA | aqe -> rerank k1=10 k2=6 l=0.3 | 90.76 | 88.95 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | base | 96.80 | 92.98 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe k2 a3 | 96.40 | 95.46 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | rerank k1=20 k2=6 l=0.3 | 96.80 | 95.62 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe -> rerank k1=20 k2=6 l=0.3 | 96.80 | 94.62 | IMPORTED |
| C-P-PV4 | peer | CARGO_VAL_GG | aqe -> rerank k1=10 k2=6 l=0.3 | 96.80 | 95.44 | IMPORTED |
| C-P-JX8 | peer | ALL | plain | 90.80 | 80.55 | REPORTED_ONLY |
| C-P-JX8 | peer | AG | plain | 85.20 | 78.55 | REPORTED_ONLY |
| C-P-JX8 | peer | AA | plain | 81.53 | 74.78 | REPORTED_ONLY |
| C-P-JX8 | peer | GG | plain | 95.20 | 89.41 | REPORTED_ONLY |
| C-P-JX8 | peer | ALL | plain | 90.80 | 81.55 | REPORTED_ONLY |
| C-P-JX8 | peer | AG | plain | 86.40 | 79.91 | REPORTED_ONLY |
| C-P-JX8 | peer | AA | plain | 82.73 | 76.16 | REPORTED_ONLY |
| C-P-JX8 | peer | GG | plain | 95.60 | 89.84 | REPORTED_ONLY |
| expert_input_fix | peer | ALL | plain | 92.00 | 82.42 | REPORTED_ONLY |
| expert_input_fix | peer | AG | plain | 87.20 | 81.06 | REPORTED_ONLY |
| expert_input_fix | peer | AA | plain | 85.14 | 77.57 | REPORTED_ONLY |
| expert_input_fix | peer | GG | plain | 95.60 | 90.38 | REPORTED_ONLY |
| expert_attn_v2 | peer | ALL | plain | 89.60 | 79.33 | REPORTED_ONLY |
| expert_attn_v2 | peer | AG | plain | 84.40 | 77.56 | REPORTED_ONLY |
| expert_attn_v2 | peer | AA | plain | 80.32 | 73.60 | REPORTED_ONLY |
| expert_attn_v2 | peer | GG | plain | 94.80 | 88.83 | REPORTED_ONLY |
| router_v3 | peer | ALL | plain | 91.40 | 81.66 | REPORTED_ONLY |
| router_v3 | peer | AG | plain | 86.00 | 79.84 | REPORTED_ONLY |
| router_v3 | peer | AA | plain | 83.13 | 75.94 | REPORTED_ONLY |
| router_v3 | peer | GG | plain | 94.80 | 89.99 | REPORTED_ONLY |
| pcl_p1 | peer | ALL | plain | 92.60 | 83.93 | REPORTED_ONLY |
| pcl_p1 | peer | AG | plain | 87.60 | 82.77 | REPORTED_ONLY |
| pcl_p1 | peer | AA | plain | 84.74 | 78.17 | REPORTED_ONLY |
| pcl_p1 | peer | GG | plain | 95.60 | 91.05 | REPORTED_ONLY |
| experts4_p3 | peer | ALL | plain | 92.00 | 82.87 | REPORTED_ONLY |
| experts4_p3 | peer | AG | plain | 88.80 | 81.92 | REPORTED_ONLY |
| experts4_p3 | peer | AA | plain | 83.13 | 77.30 | REPORTED_ONLY |
| experts4_p3 | peer | GG | plain | 95.60 | 90.48 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | ALL | plain | 77.20 | 61.17 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | AG | plain | 69.20 | 57.93 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | AA | plain | 64.26 | 54.27 | REPORTED_ONLY |
| C-P-JX8-LR02 | peer | GG | plain | 86.40 | 77.21 | REPORTED_ONLY |
| C-P-PV8 | peer | ALL | plain | 94.40 | 87.91 | REPORTED_ONLY |
| C-P-PV8 | peer | AG | plain | 89.20 | 86.05 | REPORTED_ONLY |
| C-P-PV8 | peer | AA | plain | 90.36 | 84.47 | REPORTED_ONLY |
| C-P-PV8 | peer | GG | plain | 96.80 | 92.89 | REPORTED_ONLY |
| personvit_v1 | peer | ALL | plain | 94.20 | 88.02 | REPORTED_ONLY |
| personvit_v1 | peer | AG | plain | 89.20 | 86.00 | REPORTED_ONLY |
| personvit_v1 | peer | AA | plain | 89.96 | 84.46 | REPORTED_ONLY |
| personvit_v1 | peer | GG | plain | 96.80 | 93.09 | REPORTED_ONLY |
| personvit_pcl | peer | ALL | plain | 94.20 | 87.99 | REPORTED_ONLY |
| personvit_pcl | peer | AG | plain | 89.20 | 86.12 | REPORTED_ONLY |
| personvit_pcl | peer | AA | plain | 90.76 | 84.34 | REPORTED_ONLY |
| personvit_pcl | peer | GG | plain | 96.40 | 92.86 | REPORTED_ONLY |
| light_l1 | peer | ALL | plain | 92.00 | 85.27 | REPORTED_ONLY |
| light_l1 | peer | AG | plain | 91.60 | 83.92 | REPORTED_ONLY |
| light_l1 | peer | AA | plain | 86.75 | 81.90 | REPORTED_ONLY |
| light_l1 | peer | GG | plain | 95.60 | 91.27 | REPORTED_ONLY |
| light_l2 | peer | ALL | plain | 93.40 | 87.62 | REPORTED_ONLY |
| light_l2 | peer | AG | plain | 90.00 | 85.53 | REPORTED_ONLY |
| light_l2 | peer | AA | plain | 88.35 | 84.22 | REPORTED_ONLY |
| light_l2 | peer | GG | plain | 95.60 | 92.88 | REPORTED_ONLY |
| light_l3 | peer | ALL | plain | 93.80 | 87.52 | REPORTED_ONLY |
| light_l3 | peer | AG | plain | 89.20 | 85.67 | REPORTED_ONLY |
| light_l3 | peer | AA | plain | 90.76 | 84.50 | REPORTED_ONLY |
| light_l3 | peer | GG | plain | 96.40 | 92.72 | REPORTED_ONLY |

# 失敗案例

正式圖需在相同 query 比較 JX8、PV4、Full，沿七協議抽固定 seed0 的成功和失敗案例，每類最多缺額時如實記錄。報告先記錄案例、排名和樣本標示，對遮擋或光照的推測清楚註記。發布圖需資料授權。



# 限制

單 seed 不能估計跨種子不確定性。CARGO AA 有效 query 較少，Rank-1 離散。已開發方案與過往 test 使用必須追溯。現階段主要缺口包括正式權重與原始證據、LAGPeR 本機資料、共同 GPU 計時、目標 GitHub／HF 和散布權。



# 重現

依 README 安裝固定環境。具權限時，用公開 HF 固定 revision 匿名下載 E120，驗 SHA256、strict load 並以鎖定 parser/evaluator 重算。乾淨 clone 須重算兩資料集 JX8/PV4/Full 的完整協議。GPU smoke 與 E120 重算、重新訓練的證據分開記錄。



## 待補項目

| 項目 | 狀態 |
|---|---|
| 正式資料稽核 | CARGO 已核對官方 train 51,451 張／2,500 ID／200 步。完整測試稽核和 LAGPeR 資料待補。 |
| 四項跨模型診斷 | 待正式模型 |
| 七協議檢索圖 | 待正式模型及圖片散布許可 |
| 共同硬體 benchmark | 由獨立任務 PROJECT-EFFICIENCY 管理，等待全部正式 E120 及共同硬體。 |
| GitHub/HF 真實測試 | 本機 Git 雙客戶端和 HF 公開測試檔匿名驗證已通過。目標 repo 和權限待確認。 |
| GPT 論文資料包 | 初始化版，正式數據待驗收 |
| 乾淨 clone 與繳交 | 待發布與完整實驗 |
