# 研究動機與佐證

[證據索引與 SHA256](evidence/manifest.json) · [精選數值與來源欄位](evidence/summary.csv) · [重現指令](evidence/REPRODUCE.md) · [驗收與缺口](evidence/QA.md)

## A. PersonViT 與 Expert 數量

比較 CARGO M01/M02/M03，以及 LAGPeR 同為 Top-2 的 M01/M02/M03。LAGPeR M00 Top-3 保留官方復現。比對初始化、LR、讀出與訓練設定；總參數下降不代表同幅度的 GFLOPs 或延遲改善。[正式 run](../registry/paper_experiments.json) · [效率原始資料](../results/efficiency_v3.json)

## B. ETGM 使用率與容量

CARGO 6/2/2 是以 fitting 排序、在 held 衡量 slot coverage 的容量候選，和正式 PV4 4/4/4 是不同設定。LAGPeR R1 的 7/4/6 與 R2 的 7/4/7 來自不同門檻。切分來自 official train，使用率不能證明剪枝最佳或未見身份的效能。C02 View Token LR 為 0.008，屬 NONCOMPLIANT_EXPLORATORY。[原始使用率、權重、配對及 bootstrap 彙總](../research/etgm_usage_allocation/README.md)

## C. DLFM 探索

[E6 SRCPS](../research/srcps/README.md)、[E6 E20 Plain](../history/local/C-P-E6/metrics/E020_plain_by_protocol.csv)、[E7 E20 Plain](../history/local/C-P-E7/metrics/E020_plain_by_protocol.csv)及[原生 PV4 E20](../history/peer/results/val/posthoc_variants_personvit_experts4.json)保留 train-derived validation 結果。部分結果有小幅收益，歷史初始化、切分及讀出限制不支持嚴格對照。E7 的原始 manifest 識別為 MLP/Switch，現有檔案不足以驗證 [DMGF V2](../docs/specs/DMGF_V2_FORMAL.md) 的 E20 分數。SRCPS 原報告內另有固定後的 M04 E120 official-test 紀錄，排除於選模佐證。

## D. SGPS Patch 與全域／局部診斷

PV4 E120 已見過這 5,084 張、250 個 official-train PID。TRAIN_SEEN_IN_SAMPLE 的指標接近飽和，隨機和低排名 Patch 的變化很小。INV/SPE overlap 描述 Patch 選取重疊，無法代替 embedding 相似度。研究問題是局部是否提供足以抵銷成本的互補資訊，診斷適用範圍限於已見樣本。[Patch 報告](../research/sgps_offline/results/REPORT.md) · [讀出消融](../research/sgps_offline/results/patch-and-token-ablation/REPORT.md) · [Global token 2×2](../research/sgps_offline/results/global-token-2x2/REPORT.md)

## E. VAB Only 與逐層診斷

CANDIDATE_SPLIT_COMPARISON 共用候選評估清單，PV4 原訓練切分尚未核實。VAB Only 從 E0 獨立訓練，PV4 E20 只作比較推論。Simple patch pooling 與完整 ETGM/DLFM 有別。逐層 G−V 結果來自固定權重讀出，無法單獨證明 AFM、GRL 或 Alignment 的效果。[E20 對照](../research/vab_only_pilot/results/vab20-vs-pv4/REPORT.md) · [ABCD 原報告](../research/vab_only_pilot/results/abcd-e020/REPORT.md)

## F. 正式 M14 的設計取捨

M14 768D 採 H 域內對齊與跨域 mapper／F 對齊。效果比較使用 [M14–M17 正式消融](tables/FINAL_PLAIN_RESULTS.csv)。歷史 S14/B2/B4/B5 的數據若缺原始身份、初始化或讀出證據，維持 REPORTED_ONLY。[選模來源與時間線限制](../docs/VALIDATION_PROVENANCE.md) · [SeCap 與 LAGPeR 來源](../docs/SOURCES.md)
