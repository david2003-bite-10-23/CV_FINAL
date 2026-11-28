# ViSA 研究執行契約

先讀 [PROJECT_RULES.md](PROJECT_RULES.md)、[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)、[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) 和 [v1.5 原文](docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md)。以唯一生效的 v1.5、鎖定配置、本機設定和遠端 registry 工作。先盤點現有成果，新任務取得 CAS lease 後才開始正式訓練。在已授權啟動的工作時段可依 P0/P1 接續，缺項 repair，保護舊 checkpoint。每 5 epochs 或約 15 分鐘 heartbeat。逾時標記 stale，不搶占。續訓驗證模型、optimizer、scheduler、scaler、RNG、sampler、epoch 及 fingerprint。

模型任務只有 16 組 E120。正式訓練隔離 test。訓練退出後提交 E120 allowlist，依序完成全部必要檢查後才 finalize。未確認的實驗或資產記 blocker。可自主修純工程問題，有科學語義差異時記錄並交研究者確認。公開前核對權限及散布條款。
