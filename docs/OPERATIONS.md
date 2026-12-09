# Agent 操作

```text
python scripts/workspace.py list
python scripts/workspace.py list --ready
python scripts/workspace.py run --id C-F-FULL --dry-run
python scripts/workspace.py preflight --local --id C-F-FULL
python scripts/workspace.py claim --id C-F-FULL
python scripts/workspace.py claim --auto
python scripts/workspace.py run-next
python scripts/workspace.py resume --id C-F-FULL
python scripts/workspace.py repair --id C-F-FULL
python scripts/workspace.py verify --id C-F-FULL
python scripts/workspace.py snapshot
python scripts/workspace.py collect
python scripts/verify_registry_remote.py
```

正式命令需已確認的新 GitHub remote、受控 registry-state 和本機 YAML。Init-registry 一次建立 canonical state。已登記且可分派的未認領任務可用 `claim --id ID` 取得 Lease。盤點待完成時先保留 Lease，之後依證據綁定 Run ID。`list --ready`、`claim --auto` 和 `run-next` 用於已具備執行條件的工作。設定 inventory disposition 時記錄可取得的原始證據與盤點結論。補結果提交 results 分支，合併 PR 後重新驗收。發布前核對散布權，執行內容掃描。HF token 由個人登入工具保管。更多 CLI 用各子命令 --help。

## 暫停、阻礙與接手

| 情境 | 操作 |
| --- | --- |
| 訓練中止 | 等現行程序退出。可恢復位置以最後成功提交的偶數 epoch 為準。 |
| 原持有者暫停 | 執行 `pause --id ID`。可保留 Lease，或以 `release --id ID` 釋放。 |
| 原持有者記錄阻礙 | 執行 `block --id ID --reason "原因"`。可再釋放。 |
| 阻礙排除 | 原持有者執行 `retry --id ID`。已釋放時接著 `claim --id ID`，再執行 `resume` 或 `repair`。 |
| 已鎖定 E120 的交接 | 原組員先提交並合併原始證據，完成公開 HF 固定 revision 驗證，再執行 `handoff-offer --id ID --to LOGIN`。 |
| 接受交接 | 新組員執行 `handoff-accept --id ID`，校驗公開權重、原始紀錄與本地資料清單。接手後以 `repair --id ID` 補缺項。 |

以上子命令使用 `python scripts/workspace.py`。Stale 供狀態顯示。未完訓的 run 在原機、原始程式快照續訓。Dashboard、結果表及文件更新可共用同一訓練快照，程式變更時回到原始 Git revision。正式 checkpoint 每兩個 epoch 保留最新完整檔，完訓保留 E120。舊實驗仍留在原處。

確認可重用模型後，在 `registry/inventory.json` 登記 `verified_reuse`、原始 `run_id`、`checkpoint_sha`，並在本機 `local.yaml` 的 `reuse_runs` 設定原始目錄。匯入須提供原始 E120、身份、訓練清單、resolved config、provenance 與 SHA256 manifest。已發布的正式 run 可以公開 HF 固定 revision 與已合併證據接續。找不到已批准的權重或證據會保留 blocker。

舊檔名可在 `reuse_runs` 以 `{path: "...", checkpoint: "model_final.pth", manifest: "original.manifest.json"}` 指定。已核對的 bytes 會複製到原 Run ID 的新目錄，舊檔保留。

## 共用效能與 GitHub 成果

新訓練的 `local.yaml` 可用 `workers: null` 沿用資料集 YAML（目前 CARGO 與 LAGPeR 均為 8），或設定所需的非負整數。訓練設定與來源紀錄會保存實際 worker 數，同一 run 續訓時須維持該值。使用多 worker 時，續訓可重播 sampler 的樣本順序，worker 的資料增強亂數會重新初始化。

效能由獨立專案任務 `PROJECT-EFFICIENCY` 負責。逐模型流程停止發動新的效能測量。舊版已開始的測量可完成，既有檔案與結果保留。模型可以先做正式評估、發布 E120 權重及同步，finalize 等共用效能證據。

1. 組員先用指定共同 GPU 執行 `python scripts/benchmark.py --hardware-profile`，核准後把 profile 設在 `registry/benchmark_hardware.json`。
2. 執行 `python scripts/benchmark.py --status` 看 E120 條件和已量測數。18 組啟用的模型都有原始 E120 lock，且該電腦能核對全部權重後，從指定電腦執行 `python scripts/benchmark.py --claim`。
3. 同一電腦執行 `python scripts/benchmark.py --run`。會沿用同機且證據完整的共用量測，其他項目按正向與反向各跑一趟。中斷後重跑 `--run`。確認工作停止後可用 `--release` 釋放任務，保留 GPU 身分、E120 證據及已完成量測。
   共用量測固定 `NUM_WORKERS=0`，在主程序建立合成輸入，量測證據保存 `num_workers: 0`。
4. 各 run 的 `sync`／`verify` 自動匯入共用證據，完成後沿用原驗收。既有獨立效能紀錄可查閱；只有符合核准共用硬體的量測能用於跨模型正式比較。

`python scripts/benchmark.py --register` 只在首次部署時使用，合併後由授權操作者執行一次。

原 run 的評分與重現仍使用原 evaluator。匯入或驗收共用效能可以讀取原有的 E120 lock；集中量測只跑合成推論，無需讀取 official test。

`sync` 保留原始檔與衝突，從獨立 worktree 提交 result branch 和 PR，並重新產生 README、中央 CSV 與報告資料包。具寫入權限的組員自行決定何時合併。Agent 按已記錄的單次或常設授權及驗收條件代為合併。合併後運行 `verify`、`finalize`。Finalize 另提出 registry snapshot PR，可用 `snapshot-publish` 重試。 [GitHub 決策權](../PROJECT_RULES.md#github-決策權)

正式訓練每兩個 epoch 儲存一次，只保留最新一份。完訓時保留 E120。斷線、crash 或關機後保留日誌及 local GPU lock 的 owner 資訊。先確認原程序和遠端 lease，再操作復原。
v3 任務完成 Plain 後，持有 Lease 的人依序執行 `python -m visa_workspace.final_v3.publish upload --id ID --settings local.yaml` 與 `... publish sync --id ID --settings local.yaml`。`upload` 沿用舊流程，把 E120 匯出成 safetensors 上傳 HF，並驗證匿名下載後的輸出逐位元相同；`sync` 沿用舊流程開 results PR。發布程式放在 `publish.py`，因為 `operator.py` 的內容屬於 v3 評估身分。

## 終端訓練輸出

用 PowerShell 在前景執行 `python -X utf8 -u scripts/workspace.py train --id ID`。終端顯示啟動、檢查、epoch、batch 進度、即時 loss、ETA 與 checkpoint 事件。使用 Conda 時加上 `run --no-capture-output`，讓 PowerShell 即時更新。完整輸出、警告及錯誤保存在該 run 的 `train.log`，每輪數據留在 `train.jsonl`。

既有 run 保留原始 revision 與訓練指紋。只有 `registry/training_console_compat.json` 中經核對的終端相容版本能沿用原身分，其餘程式變更須回到原始 revision。啟動過且仍未完成第一個 checkpoint 的 run 使用 `train` 從第 1 輪重跑。已有 checkpoint 時使用 `resume`。

前景執行 `train` 時會先核對本機訓練資料路徑、官方訓練清單與步數，以及初始化權重及 CUDA。自動排程會先檢查本機是否具備執行條件。
## LAGPeR 官方 Top-3

合併研究 PR 後，使用 `python scripts/workspace.py register-official-top3` 將新列加到既有 registry。命令只增加 `L-R0-OFFICIAL` 的未認領狀態，重跑會保留該列及既有狀態。已登記的未認領 Top-3 可用 `claim --id L-R0-OFFICIAL` 取得 Lease。具備執行條件後沿用 `train` 和 `resume`。Top-3 完訓後以 `upload --id L-R0-OFFICIAL` 固定 E120 allowlist 並發布權重，匿名驗證之後才執行 `final-eval`，後續同既有驗收流程。

如已用舊 revision 開始 Top-2 run，續訓及處理既有 evaluator lock 時回到該 run 的原始相容版。對在 `808aaec` 建立、且已使用新版終端的 `L-R0`，相容版為 `eb96f98`。

## 正式評估終端與中斷復原

確認訓練退出且 E120 已提交後，在前景執行 `python -X utf8 -u scripts/workspace.py final-eval --id ID`。終端先顯示 E120 和切分檢查，再顯示影像特徵擷取的張數與 ETA，以及各協議 Plain、αQE、Re-ranking 距離計算的三次重複進度。後處理第一次進度更新以第一次距離計算完成為準。以 Conda 執行時使用 `run --no-capture-output`，或直接呼叫已配置環境的 `python.exe`。

若指令尾端出現 `[D`，按 `Ctrl+C` 清掉目前的命令列後再貼上完整指令。`KeyboardInterrupt` 代表評估被中斷，若堆疊停在開圖或資料載入，不能單憑堆疊判定影像檔損壞。Cython rank 提示代表 Python 後端可用，`TypedStorage` 是 PyTorch 棄用提示。前景入口會隱藏這兩條已知提示，其他錯誤仍會顯示。

用原本的 E120 和評估鎖重跑。完整且驗證通過的特徵快取、評分和成本紀錄會沿用。特徵快取若尚未寫完，該次擷取從第一張開始。進度顯示接在原 evaluator 外層，既有評估鎖與結果仍以原 evaluator 指紋驗證。
