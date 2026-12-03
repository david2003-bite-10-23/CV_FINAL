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
| C-F-E7 | plain | ALL — · AG — · GG — · AA — |
| C-F-E7 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-E7 | reranking | ALL — · AG — · GG — · AA — |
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
| L-F-PV8 | plain | AG — · GA — · GAG — |
| L-F-PV8 | alpha_qe | AG — · GA — · GAG — |
| L-F-PV8 | reranking | AG — · GA — · GAG — |
| L-F-PV4 | plain | AG — · GA — · GAG — |
| L-F-PV4 | alpha_qe | AG — · GA — · GAG — |
| L-F-PV4 | reranking | AG — · GA — · GAG — |
| L-F-E6 | plain | AG — · GA — · GAG — |
| L-F-E6 | alpha_qe | AG — · GA — · GAG — |
| L-F-E6 | reranking | AG — · GA — · GAG — |
| L-F-E7 | plain | AG — · GA — · GAG — |
| L-F-E7 | alpha_qe | AG — · GA — · GAG — |
| L-F-E7 | reranking | AG — · GA — · GAG — |
| L-F-FULL | plain | AG — · GA — · GAG — |
| L-F-FULL | alpha_qe | AG — · GA — · GAG — |
| L-F-FULL | reranking | AG — · GA — · GAG — |
| L-Z-PV8 | plain | AG — · GA — · GAG — |
| L-Z-PV8 | alpha_qe | AG — · GA — · GAG — |
| L-Z-PV8 | reranking | AG — · GA — · GAG — |
| L-Z-FULL | plain | AG — · GA — · GAG — |
| L-Z-FULL | alpha_qe | AG — · GA — · GAG — |
| L-Z-FULL | reranking | AG — · GA — · GAG — |
| L-R0-OFFICIAL | plain | AG — · GA — · GAG — |
| L-R0-OFFICIAL | alpha_qe | AG — · GA — · GAG — |
| L-R0-OFFICIAL | reranking | AG — · GA — · GAG — |
| C-F-PV622 | plain | ALL — · AG — · GG — · AA — |
| C-F-PV622 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-PV622 | reranking | ALL — · AG — · GG — · AA — |
