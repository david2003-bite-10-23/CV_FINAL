# ViSA 研究執行契約

新版 1536D 依 [12/11 定案規格](docs/specs/ViSA_Final_1536D_GitHub_Release_Codex.md) 與[驗收紀錄](docs/FINAL_1536_ACCEPTANCE.md)。M20 是唯一新增架構，CARGO 與 LAGPeR 各一個 Full ID；只有實體 GPU 證據經審核且原子認領成功後才能正式訓練。原有 M14–M19 的 owner、run、checkpoint 與歷史結果依原 identity 保留。認領和驗收使用 [新的正式入口](docs/FINAL_1536_OPERATIONS.md)。

新正式任務依 [v3 定案規格](docs/specs/ViSA_Final_Locked_Implementation_Spec_v3.md) 與 [v1.6 遷移紀錄](docs/FINAL_V3_MIGRATION.md)。M14–M19 每資料集各六組，AC／AMP 強制開啟，固定 E120 Plain。兩資料集的 M14–M19 已開放，開訓仍需鎖定 code/config、CAS lease 與本機 preflight。M18–M19 採用 [Frozen 正規化 Triplet 修訂](docs/specs/FROZEN_NORMALIZED_TRIPLET.md)。舊 v1.5 下已發布的 run 與歷史重現仍使用原身份。

第一道檢查是 [PROJECT_RULES.md](PROJECT_RULES.md) 與 GitHub 目標分支的規則。修改 `main` 走分支和 PR，依 GitHub 規則及已記錄授權，在必要 CI 通過後合併。已登記且可分派的未認領任務可直接指定 ID 認領。開訓前由執行者核對既有 E120、資料、初始化權重和 CUDA。歷史流程與修訂見 [流程檢討](docs/WORKSPACE_GUARDRAIL_REVIEW.md)。

先讀 [PROJECT_RULES.md](PROJECT_RULES.md)、[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)、[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) 和 [v1.5 原文](docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md)。依 v1.5、已核准的決策紀錄、鎖定配置、本機設定和遠端 registry 工作。先盤點現有成果，新任務取得 CAS lease 後才開始正式訓練。在已授權啟動的工作時段可依 P0/P1 接續，缺項 repair，保護舊 checkpoint。每 2 epochs 儲存最新 checkpoint 並回報 heartbeat，長階段約每 15 分鐘回報。逾時標記 stale，不搶占。續訓驗證模型、optimizer、scheduler、scaler、RNG、sampler、epoch 及 fingerprint。

正式矩陣為 22 組 E120，含 4 組暫停認領的 Full。只有 `L-R0-OFFICIAL` 可用 Top-3。正式訓練隔離 test。訓練退出後提交 E120 allowlist，依序完成全部必要檢查後才 finalize。未確認的實驗或資產記 blocker。可自主修純工程問題，有科學語義差異時記錄並交研究者確認。公開前核對權限及散布條款。見 [LAGPeR Top-3 修訂](docs/specs/LAGPeR_OFFICIAL_TOP3.md)。
啟動前驗收與現行操作見 [PRE_LAUNCH_AUDIT.md](docs/PRE_LAUNCH_AUDIT.md) 及 [OPERATIONS.md](docs/OPERATIONS.md)。共用 GPU 的效能測量獨立於模型 Lease；每個模型仍須驗收 canonical efficiency。釋放 blocked 或 paused 保留原 Run ID，須明確 retry 或由接手者接受交接。README 由中央資料生成，研究規格以 v1.5 與已批准決策為準。

Agent 依 [GitHub 決策權](PROJECT_RULES.md#github-決策權) 執行單次或常設合併授權。倉庫負責人的常設授權涵蓋已授權工作範圍內的 PR。組員本人可在 GitHub 權限允許的範圍內，直接決定是否提交或合併。
獨立專案任務 `PROJECT-EFFICIENCY` 採獨立 Lease。等全部啟用的 18 組 E120 固定且核准電腦可取得全部權重才可認領。模型流程不得啟動新的個別量測；保留既有證據及正在進行的工作。

## README 認領面板

README 頂部的「正式訓練 Checklist」和「共同效能 Checklist」是固定交付。Agent 不得刪除、折疊、移至附錄或改名，也不得移除頁首連結、CARGO／LAGPeR 分組、認領、負責人、狀態、Epoch、完訓、驗收欄位或獨立共同效能列。更新狀態時從遠端 registry 快照重新生成。保留 `docs/DASHBOARD_INTRO.md` 的面板標記，禁止用舊版 README 覆蓋或手填狀態。維護方式見 [PROJECT_RULES.md](PROJECT_RULES.md#readme-認領面板)。
