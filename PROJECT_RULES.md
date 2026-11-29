# 研究與工程規則

[規格原文](docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md) 與 [LAGPeR Top-3 修訂](docs/specs/LAGPeR_OFFICIAL_TOP3.md) 鎖定資料、模型、超參數、評估與成果驗收。科學變更需要組員核准、決策紀錄、規格版本與 run 相容性評估。工程問題以最小等價修改、測試和 commit 證據處理。

## GitHub 決策權

有倉庫寫入權限的組員保有最終決策權。只要 GitHub 的實際設定允許，組員可以自行推送 `main`、合併 PR 或選擇是否徵詢其他組員。本專案的 GitHub 審核流程約束 Agent 操作。

Agent 提交 `main` 的修改須先用獨立分支開 PR，執行適用的驗收並回報。合併須有具權限組員的單次或明確常設授權。Agent 不可自行核准或直接推送 `main`。

倉庫負責人已常設授權 Agent 代為合併本倉庫內、屬於已授權工作範圍的 PR。每次仍先核對目標分支、PR 內容與最新版本，確認 GitHub 要求已滿足、必要驗收通過，且沒有未解決衝突或變更要求。超出原工作範圍的變更另行確認。

保護原始成果，避免重複訓練。每台設備一次單 GPU 訓練。Registry-state 只接受非強制更新。原始資料、特徵、個資、續訓權重與憑證放在私有本機位置。可公開的權重以授權、固定 HF revision 和實際匿名驗證為前提。課程規則與測試隔離見 [COURSE_QA](docs/COURSE_QA.md)。
