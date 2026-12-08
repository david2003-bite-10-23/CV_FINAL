# 決策紀錄

- 2026-11-30 倉庫負責人核准新版 PersonViT（E240）run 的兩個 View Tokens 採 0.0016（base LR 0.008 × 0.2），適用 CARGO、LAGPeR 的全部 PersonViT 組，含 Frozen。JX View Tokens 使用 0.008。既有 run 的實際配置與程式版本按原始證據追溯。已完訓的 C-F-FULL（`ed7015b6fb77429da5773b348e302271`）兩個 View Tokens 均為 0.008，C-F-PV4 已匯入 run 的兩個 View Tokens 為 0.0016。比較兩組時須記錄此差異。

- 2026-11-30 倉庫負責人取消模型任務認領的雙人盤點簽核。已登記、可分派且無持有者的任務可直接指定 ID 認領。開訓前仍盤點並優先復用既有 E120。LAGPeR `L-R0-OFFICIAL` 經本機與遠端盤點，目前無可復用 Top-3 E120，登記為 `approved_new`。
- 2026-11-28 採 v1.5 為唯一施工規格。正式訓練固定兩資料集各八組。歷史 CARGO Pilot 181 steps 保留於歷史。
- 先施工於獨立本機工作區。新公開 GitHub 專案的目標與帳號待核實。HF namespace 可由組員後續核准切換。
- 本機同步讀取用於可重現 resume。新程式的資料與權重指紋由實際檔案生成。
- 依使用者最新指示，正式模型每 2 epochs 保存 checkpoint，成功提交後只留最新，完訓時只留 E120。此決策更新 v1.5 的 checkpoint 頻率與保留規則。歷史實驗檔案原地保留。
- LAGPeR 由使用者從課程 Moodle 手動下載及解壓。工作區只讀取設定的本機資料夾。
- 2026-11-29 提交 LAGPeR Top-3 修訂供 PR 審核。新增 `L-R0-OFFICIAL`（M00），既有 16 組 Top-2 不重編、不重算。原 v1.5 原文保留。 [修訂規格](specs/LAGPeR_OFFICIAL_TOP3.md)

- 2026-11-29 CARGO 正式 E120 經組員分派由 wyw211 負責。wyw211 確認 C-F-PV8、C-F-E6、C-F-E7、C-F-FULL、C-Z-PV8、C-Z-FULL 無既有 E120，登記為 approved_new，直接提交至 main，請組員確認；如有異議可回退此提交並 release 認領。C-R0、C-F-PV4 已有 wyw211 的 E120（checkpoint SHA256 分別為 95aae55b…b3b5f8、5dcc4f36…801418），verified_reuse 待另行登記。
- 2026-11-29 倉庫負責人明確區分權限。具寫入權限的組員可按 GitHub 設定自行提交或合併，專案的 PR 與核准流程約束 Agent。 [GitHub 決策權](../PROJECT_RULES.md#github-決策權)
- 2026-11-29 倉庫負責人常設授權 Agent 合併本倉庫已授權工作範圍內的 PR。每次仍核對 GitHub 要求、最新提交與必要驗收。 [GitHub 決策權](../PROJECT_RULES.md#github-決策權)
- 2026-11-29 新增 inventory disposition `verified_external`，用於工作區外訓練、但要列為正式結果的 E120。匯入時保留原始 config、log、checkpoint SHA256 與外部 repository@commit，provenance.json 列出與鎖定規格的全部差異，README 主表以 † 標示。C-R0 與 C-F-PV4 以此登記，來源為 wyw211/cv-final-project（C-R0：官方 22ff906 加 run patch；C-F-PV4：a477b54 加 run patch）。兩者皆以 8 個 DataLoader worker、每 5 epochs 存檔訓練，第 120 epoch 由 FastReID EvalHook 評過一次官方 test，未用於選模。C-F-PV4 的 view tokens 以 0.2 倍 LR（0.0016）訓練，與規格 0.008 不同，涉及 M03 的消融比較包含此差異。
- 2026-11-29 組員同意 CARGO 正式訓練使用 8 個 DataLoader worker（`local.yaml` 的 `workers: 8`），以縮短每個 E120 的時間。worker 數寫入 resolved config 與 provenance，同一個 run 不能換 worker 數續訓。sampler 的索引序列仍可精確重播，但續訓後各 worker 的資料增強亂數會從固定 generator 重新開始，因此中斷續訓不再逐位元一致。worker 數為 0 時維持原本的精確續訓。
- 2026-11-29 倉庫負責人核准把效能移出模型流程。第 18 個任務 `PROJECT-EFFICIENCY` 等 17 份 E120 可驗證、可取得後，由同一台核准電腦集中測量。已完成或已開始的個別量測保留，尚未開始的個別量測取消。
- 2026-11-29 訓練 DataLoader worker 數可依本機設定為任意非負整數。留空沿用資料集 YAML。正式共用效能一律 `NUM_WORKERS=0`，原始紀錄須包含該欄位。保留既有 run 的 worker 數及成果。

- 2026-12-04 倉庫負責人指定 LAGPeR 新增 M11（L-F-JX747），比較 JX8 Top-2 與 Shared／Aerial／Ground 7／4／7。沿用 L-R0 的初始化與其餘設定，保留不同 run 身分。共同效能等待 15 組啟用模型。
- 2026-12-06 倉庫負責人指定 LAGPeR 新增 M12（L-F-PV747）。以 L-F-PV8 為對照，使用同一 PersonViT E240 初始化與訓練政策，將 Shared／Aerial／Ground 從 8／8／8 改為 7／4／7，路由保留 Top-2。M11 的 JX run 保留原始身分與成果。共同效能等待 16 組啟用模型。
- 2026-12-08 wyw211 提議 CARGO 新增 M13（C-F-PARTS，Parts + View-Adv），以 C-F-PV4 為對照，沿用 wyw211 既有的外部 E120，不重練。規格與限制見 [CARGO_PARTS_VADV](specs/CARGO_PARTS_VADV.md)。共同效能改為等待 17 組啟用模型。本條以倉庫負責人同意並合併為準。
- 2026-12-08 wyw211 提議 LAGPeR 也新增 M13（L-F-PARTS，Parts + View-Adv），以 L-F-PV4 為對照，沿用 wyw211 既有的外部 E120，不重練。外部 run 若以 `FASTREID_DATASETS` 指定資料夾，匯入時須在 `reuse_runs.<id>.dataset_root` 寫明，並與原始訓練 log 印出的路徑相符。規格與限制見 [LAGPER_PARTS_VADV](specs/LAGPER_PARTS_VADV.md)。共同效能改為等待 18 組啟用模型。本條以倉庫負責人同意並合併為準。
- 2026-12-04 倉庫負責人指定 CARGO M09（C-Z-FULL）舊 E120 退役。清空正式面板的 run、負責人、Epoch 和結果，維持停止認領。原始 E120 的鎖與結果分支保留於退役紀錄，LAGPeR M09 沿用原狀態。
- 2026-12-04 倉庫負責人指定優先執行 LAGPeR M07（L-Z-PV8）。盤點未找到合規的既有 LAGPeR M07 E120，核准新 run。沿用 LAGPeR 正式資料鎖、PersonViT E240 與 Frozen encoder 範圍；兩個可訓練 View Tokens 的 optimizer 基準 LR 固定 0.0016。此核准只開啟執行資格。
- 2026-12-05 wyw211 與倉庫負責人口頭確認：LAGPeR M02 PV8、M03 PV4、M04 E6、M05 E7（L-F-PV8、L-F-PV4、L-F-E6、L-F-E7）比照 CARGO 的同名模型，核准新 run，由 wyw211 訓練。沿用 LAGPeR 正式資料鎖與 PersonViT E240（stride 12×10 轉換，tensor hash 與中央鎖相符）；View Token 的 optimizer 基準 LR 固定 0.0016。本條以倉庫負責人合併為準，只開啟執行資格。
