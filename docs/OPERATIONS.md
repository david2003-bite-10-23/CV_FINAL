# Agent 操作

```text
python scripts/workspace.py list
python scripts/workspace.py list --ready
python scripts/workspace.py run --id C-F-FULL --dry-run
python scripts/workspace.py preflight --local --id C-F-FULL
python scripts/workspace.py claim --auto
python scripts/workspace.py run-next
python scripts/workspace.py resume --id C-F-FULL
python scripts/workspace.py repair --id C-F-FULL
python scripts/workspace.py verify --id C-F-FULL
python scripts/workspace.py snapshot
python scripts/workspace.py collect
python scripts/verify_registry_remote.py
```

正式命令需已確認的新 GitHub remote、受控 registry-state 和本機 YAML。Init-registry 一次建立 canonical state。先核對兩組員證據再設定 inventory disposition。編輯須留下 provenance 與兩組員核對結果。補結果提交 results 分支，合併 PR 後重新驗收。發布前核對散布權，執行內容掃描。HF token 由個人登入工具保管。更多 CLI 用各子命令 --help。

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

兩位組員批准可重用模型後，在 `registry/inventory.json` 登記 `verified_reuse`、原始 `run_id`、`checkpoint_sha`，並在本機 `local.yaml` 的 `reuse_runs` 設定原始目錄。匯入須提供原始 E120、身份、訓練清單、resolved config、provenance 與 SHA256 manifest。已發布的正式 run 可以公開 HF 固定 revision 與已合併證據接續。找不到已批准的權重或證據會保留 blocker。

舊檔名可在 `reuse_runs` 以 `{path: "...", checkpoint: "model_final.pth", manifest: "original.manifest.json"}` 指定。已核對的 bytes 會複製到原 Run ID 的新目錄，舊檔保留。

## 共用效能與 GitHub 成果

以 v1.5 優先指定的 RTX 5070 Ti 產生 `python scripts/benchmark.py --hardware-profile`。組員確認後將該設定放入 `registry/benchmark_hardware.json`。指定 GPU 的操作者執行 `python scripts/benchmark.py --run --id C-F-FULL --id L-F-FULL` 可測已鎖定的子集。相同硬體與固定工作條件下，每批正向及反向各一趟。測量證據由專用分支傳遞，各 run 的 `efficiency` 或 `sync` 匯入。

`sync` 保留原始檔與衝突，從獨立 worktree 提交 result branch 和 PR，並重新產生 README、中央 CSV 與報告資料包。具寫入權限的組員自行決定何時合併。由 Agent 代為合併時，該 PR 須先得到具權限組員的明確核准。合併後運行 `verify`、`finalize`。Finalize 另提出 registry snapshot PR，可用 `snapshot-publish` 重試。 [GitHub 決策權](../PROJECT_RULES.md#github-決策權)

正式訓練每兩個 epoch 儲存一次，只保留最新一份。完訓時保留 E120。斷線、crash 或關機後保留日誌及 local GPU lock 的 owner 資訊。先確認原程序和遠端 lease，再操作復原。
## 終端訓練輸出

用 PowerShell 在前景執行 `python -X utf8 -u scripts/workspace.py train --id ID`。終端顯示啟動、檢查、epoch、batch 進度、即時 loss、ETA 與 checkpoint 事件。使用 Conda 時加上 `run --no-capture-output`，讓 PowerShell 即時更新。完整輸出、警告及錯誤保存在該 run 的 `train.log`，每輪數據留在 `train.jsonl`。

既有 run 保留原始 revision 與訓練指紋。只有 `registry/training_console_compat.json` 中經核對的終端相容版本能沿用原身分，其餘程式變更須回到原始 revision。啟動過且仍未完成第一個 checkpoint 的 run 使用 `train` 從第 1 輪重跑。已有 checkpoint 時使用 `resume`。

認領前會核對本機訓練資料路徑、官方訓練清單與步數。新訓練還會核對初始化權重及 CUDA。本機訓練前檢查在前景執行 `train` 時進行。
## LAGPeR 官方 Top-3

合併研究 PR 後，使用 `python scripts/workspace.py register-official-top3` 將新列加到既有 registry。命令只增加 `L-R0-OFFICIAL` 的未認領狀態，重跑會保留該列及既有狀態。兩位組員確認盤點後，沿用 `claim --id L-R0-OFFICIAL`、`train` 和 `resume`。Top-3 完訓後以 `upload --id L-R0-OFFICIAL` 固定 E120 allowlist 並發布權重，匿名驗證之後才執行 `final-eval`，後續同既有驗收流程。

如已用舊 revision 開始 Top-2 run，續訓及處理既有 evaluator lock 時回到該 run 的原始相容版。對在 `808aaec` 建立、且已使用新版終端的 `L-R0`，相容版為 `eb96f98`。
