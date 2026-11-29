# ViSA 研究執行契約

先讀 [PROJECT_RULES.md](PROJECT_RULES.md)、[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)、[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) 和 [v1.5 原文](docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md)。依 v1.5、已核准的決策紀錄、鎖定配置、本機設定和遠端 registry 工作。先盤點現有成果，新任務取得 CAS lease 後才開始正式訓練。在已授權啟動的工作時段可依 P0/P1 接續，缺項 repair，保護舊 checkpoint。每 2 epochs 儲存最新 checkpoint 並回報 heartbeat，長階段約每 15 分鐘回報。逾時標記 stale，不搶占。續訓驗證模型、optimizer、scheduler、scaler、RNG、sampler、epoch 及 fingerprint。

模型任務只有 16 組 E120。正式訓練隔離 test。訓練退出後提交 E120 allowlist，依序完成全部必要檢查後才 finalize。未確認的實驗或資產記 blocker。可自主修純工程問題，有科學語義差異時記錄並交研究者確認。公開前核對權限及散布條款。
啟動前驗收與現行操作見 [PRE_LAUNCH_AUDIT.md](docs/PRE_LAUNCH_AUDIT.md) 及 [OPERATIONS.md](docs/OPERATIONS.md)。共用 GPU 的效能測量獨立於模型 Lease；每個模型仍須驗收 canonical efficiency。釋放 blocked 或 paused 保留原 Run ID，須明確 retry 或由接手者接受交接。README 由中央資料生成，研究規格以 v1.5 與已批准決策為準。

Agent 開工前先核對 [GitHub 決策權](PROJECT_RULES.md#github-決策權) 與遠端分支規則。Agent 以分支和 PR 提交，只有具寫入權限的組員明確核准該 PR 後，才能依指示合併。組員本人可在 GitHub 權限允許的範圍內，直接決定是否提交或合併。
