# 研究與工程規則

[規格原文](docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md) 與 [LAGPeR Top-3 修訂](docs/specs/LAGPeR_OFFICIAL_TOP3.md) 鎖定資料、模型、超參數、評估與成果驗收。科學變更需要組員核准、決策紀錄、規格版本與 run 相容性評估。工程問題以最小等價修改、測試和 commit 證據處理。

保護原始成果，避免重複訓練。每台設備一次單 GPU 訓練。主分支走保護規則及 PR，registry-state 只接受非強制更新。原始資料、特徵、個資、續訓權重與憑證放在私有本機位置。可公開的權重以授權、固定 HF revision 和實際匿名驗證為前提。課程規則與測試隔離見 [COURSE_QA](docs/COURSE_QA.md)。
