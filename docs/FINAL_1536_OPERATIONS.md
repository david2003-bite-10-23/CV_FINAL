# 正式 1536D 組員操作

先讀[定案規格](specs/ViSA_Final_1536D_GitHub_Release_Codex.md)、[驗收紀錄](FINAL_1536_ACCEPTANCE.md)及[團隊協作規則](../PROJECT_RULES.md)。新模型由官方完整 train 自 E0 起跑。CARGO 使用 B256／4 instances／200 steps，LAGPeR 用 B128／8 instances／318 steps。兩者均為 E120、SGD＋cosine、warmup 2,000、seed 0、AMP／AC、每兩輪保留最新完整 checkpoint。

## 安裝與本機資料

Windows PowerShell：

```powershell
git clone https://github.com/david2003-bite-10-23/CV_FINAL.git
Set-Location CV_FINAL
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements-windows.txt -r requirements-workspace.txt
Copy-Item local.example.yaml local.yaml
```

Linux Bash／Colab 終端（使用與 CUDA 驅動相容的 PyTorch，Colab 可沿用其 CUDA 版）：

```bash
git clone https://github.com/david2003-bite-10-23/CV_FINAL.git
cd CV_FINAL
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-windows.txt -r requirements-workspace.txt
cp local.example.yaml local.yaml
```

依[環境文件](../ENVIRONMENT.md)及[資料與 Teacher 來源](SOURCES.md)填寫忽略追蹤的 `local.yaml`。設定 GitHub 帳號、團隊 remote、已取得的資料集根目錄、原始／各資料集 converted Teacher E240 路徑。LAGPeR 資料從課程 Moodle 取得。請使用中央 [research_lock.json](../registry/research_lock.json) 的 SHA256 和 tensor mapping。以下 `audit` 會驗證位元雜湊、converted tensors 與官方 train manifest，且可在 CPU 執行。

## 任務與訓練入口

把下面的 `C-F-1536-FULL` 換成首頁中自己的模型 ID。Windows 執行時可以直接把 `python` 換成 `& $py`。同一 checkout 使用一套 `local.yaml`；請保留第一次 train 記錄的 commit 和同一 run ID，以便續訓。

```text
python -m visa_workspace.final_1536.operator list --settings local.yaml
python -m visa_workspace.final_1536.operator audit --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator smoke --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator claim --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator train --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator resume --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator plain --id C-F-1536-FULL --settings local.yaml
```

`smoke` 只讀 train，使用隔離資料夾及暫時 checkpoint，沒有 lease、上傳或 E120 全量訓練。物理 batch、更新、梯度、無額外 BN／Bank／路由重算、續訓都通過後，需用 PR 提交小型證據到 `registry/concat1536/receipts/<ID>.json`，並在同 PR 綁定 `receipt_sha256`、`spec_sha`、`can_claim=true` 及 `READY_FOR_USER_RUN`。未驗收組別維持 `BLOCKED`。認領會用原 CAS 機制檢查正式分支、核准證據及 owner。GPU 記憶體不足時記錄受阻。

正式 `train` 執行該電腦的實體 preflight 後從 E0 起跑。中斷且已有完整 checkpoint 時選 `resume`。E120 封存後才可執行 `plain`，原封存 checkpoint 不會被重寫。

## E120 證據提交

確認 Hugging Face 散布權限後填妥 `local.yaml` 的發布設定，使用自己的 GitHub／HF 認證。範例：

```text
python -m visa_workspace.final_1536.operator upload --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator sync --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator reproduce --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator sync --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator verify --id C-F-1536-FULL --settings local.yaml
python -m visa_workspace.final_1536.operator finalize --id C-F-1536-FULL --settings local.yaml
python scripts/workspace.py snapshot-publish --settings local.yaml
```

合併結果 PR 後再執行 `verify`。共用效能由既有 `EFFICIENCY-CANONICAL` 負責人依核准硬體執行 `python -m visa_workspace.final_v3.efficiency measure --id C-F-1536-FULL --settings local.yaml`。成功與失敗的檢索示例留在本機，公開證據只發布數量和雜湊。未齊備真實權重、官方結果、共用硬體與重現證據前，`finalize` 會保留任務為待驗收。
