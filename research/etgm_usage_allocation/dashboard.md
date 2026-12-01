## ETGM Expert 使用率與容量決策

對 CARGO（51,451 張）與 LAGPeR（40,770 張）的官方 train 來源全量影像，統計三份原生 8/8/8、Top-2 E120 權重的真實選擇與混合係數。依 fitting 派送次數排序，於 held-out 計算保留派送占比（Slot）與兩個 Expert 均保留的影像比例（Pair）。

**R1** 要求 Slot ≥90%。**R2** 同時要求 Pair ≥85%。85% 是觀察 LAGPeR 後增加的探索門檻。下表使用固定 fitting 排序，列出 held-out 達標的最小 E（至少 2）。

| 權重 | R1 S/A/G | R2 S/A/G | R2 Slot（%） | R2 Pair（%） |
| --- | --- | --- | --- | --- |
| CARGO JX8 (C-R0) | 6/2/2 | **6/2/2** | 96.40 / 98.83 / 98.95 | 92.80 / 97.67 / 97.90 |
| CARGO PV8 (exploratory) (C02) | 6/2/2 | **6/2/2** | 92.55 / 99.73 / 97.60 | 85.09 / 99.46 / 95.20 |
| LAGPeR JX8 (L-R0) | 7/4/6 | **7/4/7** | 95.76 / 93.40 / 97.68 | 91.51 / 86.80 / 95.36 |

| 關鍵比較 | E | Slot（%） | Pair（%） | R2 |
| --- | --- | --- | --- | --- |
| C-R0 shared | 5 | 87.0378 | 74.0755 | 未達標 |
| C-R0 shared | 6 | 96.4005 | 92.8009 | 達標 |
| L-R0 ground | 6 | 92.0199 | 84.0398 | 未達標 |
| L-R0 ground | 7 | 97.6778 | 95.3557 | 達標 |

C-R0 Shared 的 5E 在歷史 held-out 自排序為 89.9685%，在 fitting 固定排序則為 87.0378%。兩種皆未達 90%。

![三組在 held-out 的累積派送覆蓋率](research/etgm_usage_allocation/figures/coverage_by_group.svg)

![關鍵容量的 Slot、Pair 與混合權重覆蓋](research/etgm_usage_allocation/figures/pair_weight_tradeoff.svg)

![Full 的逐影像 Top-1 與 Top-2 gate weight](research/etgm_usage_allocation/figures/rank_weight_comparison.svg)

**設計候選為 CARGO 6/2/2、LAGPeR 7/4/7。** LAGPeR Ground 在 6E 已達派送門檻，完整配對仍低於 85%。C02 的 View Token LR 不合規，且其 fitting Shared 的 R2 選到 **7E**，held-out 描述性最小值是 **6E**。L-R0 的警告來自 Shared 鄰接容量接近門檻。診斷使用 train 來源，正式 ReID 效能仍待獨立驗證。

[完整研究與圖表](research/etgm_usage_allocation/README.md) · [決策與敏感度](research/etgm_usage_allocation/DECISION.md) · [程式與重現](research/etgm_usage_allocation/reproduce.ps1) · [CSV 數據](research/etgm_usage_allocation/data/) · [原始報告與警告](research/etgm_usage_allocation/PROVENANCE.md)
