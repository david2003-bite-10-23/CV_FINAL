# 原圖索引

各原始報告以原 bytes 歸檔，其中 PNG 相對連結對應原 run 的本機產物。GitHub 版使用下列從本次 CSV 生成的向量圖。原 PNG 的檔名與 SHA256 列在 [來源索引](data/source_index.json) 的 `private_original_figures` 及 `private_v41_original_figures`。

| 原始報告中的圖 | GitHub 的對照圖 |
| --- | --- |
| C-R0／C02 各組權重與配對 | [權重分布](figures/rank_histograms.svg)、[配對矩陣](figures/pair_heatmaps.svg)、[派送率](figures/dispatch_by_expert.svg) |
| L-R0 三組群的覆蓋、派送和權重圖 | [覆蓋率](figures/coverage_by_group.svg)、[派送率](figures/dispatch_by_expert.svg)、[權重分布](figures/rank_histograms.svg) |
| L-R0 配置對照 | [Expert 容量預算](figures/capacity_reference.svg) |
| C02 歷史 v4.1 的群聚、容量、幾何和敏感度圖 | 原始統計 CSV (external historical asset)，原 PNG 由上述雜湊索引定位 |

從私有原 run 的 `figures/` 讀取原 PNG 即可重現原報告配圖連結。公開圖使用已校驗的原生 Router cache 數據，包含跨 checkpoint、fitting 固定排序及 held-out 驗證的同口徑比較。
