# 後處理

Plain 使用 cosine。αQE 固定 k=2、α=3，歸一化 gallery expansion 後再 query expansion。Re-ranking 固定 k1=20、k2=6、λ=.3，用 k-reciprocal Jaccard 與原 cosine 距離混合。兩種後處理各自執行，PID 只用於評分。

| 模型 | 方法 | 每協議 Rank-1 / mAP 與檢索時間 |
|---|---|---|
| C-R0 | plain | ALL — · AG — · GG — · AA — |
| C-R0 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-R0 | reranking | ALL — · AG — · GG — · AA — |
| C-F-PV8 | plain | ALL — · AG — · GG — · AA — |
| C-F-PV8 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-PV8 | reranking | ALL — · AG — · GG — · AA — |
| C-F-PV4 | plain | ALL — · AG — · GG — · AA — |
| C-F-PV4 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-PV4 | reranking | ALL — · AG — · GG — · AA — |
| C-F-E6 | plain | ALL — · AG — · GG — · AA — |
| C-F-E6 | alpha_qe | ALL — · AG — · GG — · AA — |
| C-F-E6 | reranking | ALL — · AG — · GG — · AA — |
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
| L-R0 | plain | AG — · GA — · GAG — |
| L-R0 | alpha_qe | AG — · GA — · GAG — |
| L-R0 | reranking | AG — · GA — · GAG — |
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
