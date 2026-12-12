# ETGM Expert 使用率引導的非對稱配置

這份研究歸檔用現有 JX8 C-R0、探索性 PV8 C02 及 JX8 L-R0 的真實 Router forward 驗證容量。共同工作假設是依訓練來源的實際派送，衡量較少 Experts 能保留多少原決策。三份都是 native Top-2、每組 8E；CARGO 與 LAGPeR 分別使用完整官方 train 來源。切分由 PID 隔離，模型可能在 E120 看過 held-out 身分，因此這是描述性容量診斷。

## 統計及決策

每個有效影像有兩個不同 Expert ID。對 Expert i，Hit rate 是選中影像數除以 N，合計 200%。Slot share 以 2N 為分母，合計 100%。Weight share 加總該 Expert 的實際混合係數再除以 N。排序使用 fitting 的精確 slot 計數，同分按 Expert ID 升序。每個 prefix 的 Pair coverage 計算兩個原始選中 Experts 都保留的影像比例，Weight coverage 只加總保留係數。三個指標共用同一 prefix。

R1 要求 Slot ≥90%，R2 額外要求 Pair ≥85%。85% 是看過 LAGPeR 後採用的探索門檻。先在 fitting 選 m，再以 held-out 查核同一集合。完整的固定集合、held-out 描述最小值、full 及其他門檻放在 [決策與敏感度](DECISION.md)。CARGO JX 固定 R2 6/2/2，LAGPeR JX 為 7/4/7；LAGPeR 的原 R1 7/4/6 保留。C02 Shared 的 fitting R2 為 7E，held-out 最小為 6E。

Effective Slot E 是 slot 分布的 exp(entropy)，Effective Weight E 對全域權重分布使用相同公式。逐圖有效混合另以兩個真實 gate coefficients 計算後再取平均。近似平等使用最大份額 <0.60。原報告的 PID-block bootstrap 95% 區間以固定模型、seed 42、1000 次重抽為條件。原始有序和無序 Pair、區間權重、兩順位平均及分位數均可在 [CSV](data/) 找到。

## 圖表

![Held-out slot coverage](figures/coverage_by_group.svg)
![Slot, complete-pair and weight coverage](figures/pair_weight_tradeoff.svg)
![Full rank-wise gate weight](figures/rank_weight_comparison.svg)
![Held-out slot share by expert](figures/dispatch_by_expert.svg)
![Expert budget](figures/capacity_reference.svg)

補充圖包括 [門檻敏感度](figures/decision_thresholds.svg)、[權重分布](figures/rank_histograms.svg)、[有序配對](figures/pair_heatmaps.svg)及[有效 Expert](figures/effective_experts.svg)。圖表的 Rank-1 表示 gate 順位，ReID 準確率另行評估。

## 重現

`reproduce.ps1` 預設只用已公開 CSV，在 CPU 生成圖表和文件。Python 使用 NumPy、Matplotlib，已使用 Python 3.12.16、NumPy 1.26.4、Matplotlib 3.11.2 驗證。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\research\etgm_usage_allocation\reproduce.ps1
```

有原本的私有快取時可加 `-Workspace <原工作區>`，CPU 會檢查訓練權重及快取雜湊、資料對齊、真實 Top-2 配對與 selected-softmax，再重建統計。公開歸檔的實際擷取與診斷入口在 [CARGO Top-2](../../diagnostics/cargo_clustering/top2_weights)、CARGO v4.1 (external historical asset) 和 [LAGPeR](../../diagnostics/lagper_usage)。個別方法見 [重現與來源](PROVENANCE.md)。

設計候選維持原 Linear Router、Top-2、Softmax Weighted Aggregate 及 Balance Loss。LAGPeR 7/4/7 使用 18E，相較 24E 降低 25%，相較 PV4 12E 則增加 50%。候選未加入正式任務表。High-dimensional 群聚與重建留在 [歷史 v4.1 報告](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/research/etgm_usage_allocation/reports/C02-v4.1/report.md)，該證據不足以支持 A/G 在 2E 幾何飽和。正式 ReID、FLOPs 與延遲需用合規對照另做實驗。
