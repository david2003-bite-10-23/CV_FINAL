# 1536D 正式架構驗收

本紀錄與[機器可讀證據](../registry/concat1536/release_evidence.json)對應。完整 E120、官方測試、效率量測和分數須由組員按權限執行。

## 程式與訓練證據

- Full 前端沿用 v3 Proposed 的共享 AFM、H/F 監督、GRL、Mapper 及兩個冷啟動 Bank。AFM 使用 v3 已定案初始化。
- 同資料集原始 PV8 建立 Local 模組與 E0。推論與訓練共用原 Native PV8 ETGM/DLFM 實作，唯一替換為 H 進 invariant router 和 patch 選取。V 進對應 view router，patch 使用 b1 前原生序列；圖節點及鄰接保留原版 no-grad 與 residual 路徑。未使用的 image positional buffer 參數和獨立 view GCN 沿用初始化參數但排除於新 optimizer。
- Loss 包含 H ID／Triplet 及 F ID／Triplet，各 1；H Intra／F Inter、V CE、H adversarial CE 各 0.1；Local ID／Triplet 各 1，native Router balance 0.0001。Local head 使用原 native pre-BN Triplet 和 classifier CE，Triplet 繼承 soft margin、hard mining，Router balance 繼承 Shared 和依視角樣本比例加權的 view terms。
- Eval 僅取各自已訓練的 Global／Local BNNeck，串接後 FP32 L2 正規化（eps 1e-12），既有 cosine evaluator 以 1−cosine 排名。沒有參與訓練的融合 head、pair loss 或 gate。舊 PV8、v3 與 D2 仍依原實驗的 identity 和 checkout 重現。
- 原始與 converted E240 均由中央來源鎖及 tensor SHA 查核。來源、授權描述與轉換條件見[來源紀錄](SOURCES.md)、[研究鎖](../registry/research_lock.json)及[前版來源稽核](FINAL_V3_SOURCE_AUDIT.md)。本次無新增預訓練來源，Teacher 上游資料的個別影像重疊仍無完整證據可獨立核對。

## 狀態及證據範圍

兩個 Full 訓練 ID 的 CPU E0／optimizer／原 Native Local 路徑／post-BN concat 檢查請見逐組 JSON。完整物理 B256／B128、AMP/AC 續訓及 Bank 更新證據必須另外取得。原始稽核輸出位於 release worktree 的 `.local/concat1536-audit/<ID>/<attempt>/`。

本機 GPU 仍由既有 LAGPeR M18 使用。兩個 Full 訓練 ID 取得精確 source/config 綁定的實體煙霧測試收據前維持 BLOCKED。

既有任務與 owner 全數依原狀態保留，VAB Only 數據呈現在歷史表。工作站之間不共享可變 Bank、optimizer 或 GPU cache。
