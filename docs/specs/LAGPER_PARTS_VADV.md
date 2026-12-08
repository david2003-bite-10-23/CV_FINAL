# LAGPeR M13：Parts + View-Adv

M13（`L-F-PARTS`）以 M03 PV4（`L-F-PV4`）為對照。兩項差異與 [CARGO M13](CARGO_PARTS_VADV.md) 相同：parts local 分支（4 個 query、多樣性損失權重 0.1）取代 ETGM Experts 與 DLFM，另加權重 0.1 的視角對抗損失。初始化、資料、B128、318 steps、120 epochs、seed 0、LR 政策與評估協議都和 PV4 相同。

## 來源

沿用 `wyw211/cv-final-project` 的既有 E120，以 `verified_external` 登記，不重練。程式為 commit `e50bb23`，該 run 沒有修改已追蹤的檔案。checkpoint SHA256 與備註記錄於 [inventory](../../registry/inventory.json)。

分支與權重沿用 CARGO 的選擇，沒有在 LAGPeR 上調整。官方 test 由訓練流程在 E120 評估一次。登記的決定是在看到這次 Plain 分數之後做的。

訓練以 `FASTREID_DATASETS` 指定資料夾，所以匯入前要在 `local.yaml` 的 `reuse_runs.L-F-PARTS` 加上 `dataset_root`。匯入程式會核對它與訓練 log 印出的路徑相同，且指向通過資料鎖的資料夾。

## 限制

* 兩項差異同時改變，且只有一個 seed。M13 減 M03 不能分辨增益來自 parts 還是視角對抗。
* 多樣性損失到訓練結束仍停在最大值，四個 query 看的 patch 幾乎相同。不可解釋為模型學會不同身體部位。
* ETGM Experts 與 DLFM 的參數仍保留在 checkpoint，但前向不使用。共同效能的參數量會計入這些未使用的參數，FLOPs 與延遲不會。

共同效能須等待 18 組啟用模型，因此要在 `PROJECT-EFFICIENCY` 認領前決定是否合併。模型與評估程式沒有修改，`evaluator_sha` 不變。
