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

正式訓練每兩個 epoch 儲存一次，只保留最新一份。完訓時保留 E120。斷線、crash 或關機後保留日誌及 local GPU lock 的 owner 資訊。先確認原程序和遠端 lease，再操作復原。
