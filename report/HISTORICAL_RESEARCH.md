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
