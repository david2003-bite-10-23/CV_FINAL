# 初始化稽核

## 現有成果

- 官方 ViSA 鎖 `22ff906c28c63144d382c160d097b0de6f4f0510`。團隊 HEAD 為 `768b863d0cbc96cc549d3a395083fea8bf78299e`。新核心從指定 Git 物件匯出，未使用舊 checkout 的未提交版本冒充團隊來源。
- 本機 E3–E7 原 checkpoint 保留。各有 E020 與四項 Plain 結果。另索引舊 E6/E7 的歷史版本。可追溯的檔案與 checksum 見 [本機歷史索引](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/history/local/index.json) 和 [同學歷史索引](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/history/peer/index.json)。
- C-R0 既有 run manifest 記 120 epochs、24,000 steps、測試評估 epoch 120。C-F-PV4 有設定與原始 metrics。舊 CARGO 設定均列 official test，EVAL_PERIOD 120。需原 checkpoint、對應 runner 及事件日志確認舊結果是否通過 v1.5 的訓練後獨立評估條件。現列待查，保留既有分數與舊權重。
- 16 個正式模型的逐項缺口見 [正式 inventory](../registry/inventory.json)。現階段正式模型沒有登記為完成。

## 目前阻礙

| 項目 | 狀態 |
|---|---|
| GitHub | 目標為 `david2003-bite-10-23/CV_FINAL`。main 寫入演練已通過，使用者已確認完整工作區的公開推送授權。本機 CAS 測試使用臨時 bare repo。 |
| HF | 公開 namespace、最小寫權、可散布授權和正式 E120 待確認。 |
| 原碼授權 | 官方與同學 repo 的 license API 均回傳 404。使用者已確認取得兩份原碼的公開散布權，保留 NOTICE 與來源。 |
| LAGPeR | 官方 B128／8 已查，資料檔及實際 loader 步數未取得。本機沒有 LAGPeR GPU 短測證據。 |
| Formal E120 | 遠端任務認領未啟用，現有兩組候選由組員核對後決定修補或是否需要訓練。 |
| 統一效率、圖與最終報告 | 需要相同硬體、正式 E120 和合法圖像權限。現有資料包是初始化版。 |

資料與程式測試證據見 [初始驗收](ACCEPTANCE.md)。
