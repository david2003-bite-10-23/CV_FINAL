# LAGPeR E20 選參版 Retrieval

本版共用設定為 protocols/lagper-retrieval-e20-v1.json，適用於正式矩陣內所有 LAGPeR 模型，包括各 Top-2 模型及 L-R0-OFFICIAL Top-3。Expert Top-K 由原 E120 run 決定。αQE 的 k 是近鄰數。

| 方法 | 固定參數 | Pilot 驗證 macro R1／mAP |
|---|---|---:|
| αQE | k=3，alpha=3 | 96.31／96.14 |
| Re-ranking | k1=20，k2=6，lambda=0.15 | 96.31／96.30 |

LAGPeR 官方 train 依 PID 用 seed 0 切為 2,437 個訓練和 271 個驗證身分。固定 E20 後，從 6 組 αQE 和 18 組 RR，按 AG、GA、GAG 等權平均 mAP、Rank-1、原預設和字典序依序決定。選參沒有使用官方 test。驗證集數字只用於解釋參數來源。

## 執行

先按原正式流程完成 E120 評估，保留本機 run 目錄的 E120 權重、manifest、原評估結果、features.npz 和 local.yaml 指向的官方資料。此版本沿用該快取。AG／GA／GAG 各跑兩種獨立後處理，按原官方協定計算 Rank-1、mAP。RR 的 lambda 是原 cosine 距離權重。用 --preflight 可先核對證據而不計分。

在有這份程式的 checkout，以 PowerShell 前景執行。若資料與 run 存在另一個工作區，加 --workspace 指向該工作區。以 --id 指定其他 LAGPeR 模型，有多個可用 run 時以 --run-id 指定。

    & "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe" -X utf8 -u -m visa_workspace.lagper_retrieval --id L-R0

結果存至 .local/retrieval/lagper-retrieval-e20-v1/<experiment_id>/<run_id>/results.json。每個方法及協議完成即保存，重跑會沿用同一鎖定的已完成列。eval_lock.json 綁定原 E120、test split、特徵雜湊、評估程式與新參數。前景顯示時間戳、方法進度及耗時。

本版屬新增的驗證選參附表。原 Plain 主表、原版後處理結果、訓練設定和原 E120 評估鎖均保留。計時記錄是單次後處理耗時，共用效能任務依其自身規則執行。發布時只納入彙總結果、程式、設定及證據雜湊。

## LAGPeR M00 Top-3 E120 重現

M00 的正式任務為 `L-R0-OFFICIAL`，訓練程式固定於 [原訓練 commit](https://github.com/david2003-bite-10-23/CV_FINAL/tree/db5fc98aa5f0514ae038a6ee53f0d80a2c76b50d)。[原始正式評估](../results/runs/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b) 與 [新版 Retrieval 附表證據](../results/retrieval/lagper-retrieval-e20-v1/L-R0-OFFICIAL/0a3872dd32a54ac78743f45b9bed361b) 對應同一 run、E120 權重和官方 AG／GA／GAG 分割。

在主工作區執行以下 PowerShell 指令。原 Top-3 訓練工作區須保有該 run 的正式評估證據及本機特徵快取。

```powershell
$top3 = Join-Path (Split-Path -Parent (Get-Location).Path) 'visa-team-workspace-top3'
& "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe" -X utf8 -u .\scripts\lagper_top3_retrieval.py --workspace $top3
```

加 `--preflight` 可只核對資料與特徵快取。主表保留正式 Plain 和原協議結果，E20 選參的 αQE 與 Re-ranking 另列於附表。
