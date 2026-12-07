# CARGO M13：Parts + View-Adv

M13（`C-F-PARTS`）以 M03 PV4（`C-F-PV4`）為對照。初始化、資料、B256、200 steps、120 epochs、seed 0、LR 政策與評估協議都相同，只有兩項差異：

| 項目 | 設定 | 作用 |
| --- | --- | --- |
| Parts local 分支 | 4 個 part query，多樣性損失權重 0.1 | 以 cross-attention 匯總 b1 patch tokens，取代 ETGM Experts 與 DLFM |
| 視角對抗損失 | 權重 0.1，梯度反轉倍率 1.0 | 讓不變特徵（global − view）較難分辨空拍或地面；只在訓練時使用 |

選項只在 M13 的 resolved config 出現。其他模型的 spec 與 resolved config 雜湊不變。

## 來源

沿用 `wyw211/cv-final-project` 的既有 E120，以 `verified_external` 登記，不重練。程式為 commit `768b863` 加該 run 的 `source_changes.patch`。checkpoint SHA256 與備註記錄於 [inventory](../../registry/inventory.json)。分支與損失權重在 CARGO train 切出的 250 個身分上選定，官方 test 只在 E120 評估一次。

## 限制

* 兩項差異同時改變，且只有一個 seed。M13 減 M03 不能分辨增益來自 parts 還是視角對抗。
* 多樣性損失在 120 個 epoch 都停在最大值，四個 query 看的 patch 幾乎相同。不可解釋為模型學會不同身體部位。
* ETGM Experts 與 DLFM 的參數仍保留在 checkpoint，但前向不使用。共同效能的參數量會計入這些未使用的參數，FLOPs 與延遲不會。

## 相容性

backbone 與 meta-architecture 檔案有新增，因此 `evaluator_sha` 改變。既有 run 保留原本的評估鎖，收尾與共同效能沿用不比對 evaluator 的既有路徑。要用 `reproduce` 重現舊 run，須切回該 run 的 evaluator 版本，與先前 evaluator 變更時相同。

共同效能須等待 17 組啟用模型，因此要在 `PROJECT-EFFICIENCY` 認領前決定是否合併。
