# 重現

## v3 正式模型（M14–M19）：從公開權重重測 Plain

依 README 與 [ENVIRONMENT.md](../ENVIRONMENT.md) 安裝固定環境，在 `local.yaml` 設定資料集路徑（`datasets.<名稱>.root`）與初始化權重（`initialization`）。之後不需要任何帳號或 token：

```bash
python -m visa_workspace.final_v3.reproduce --id C-F-AFM-GRL-ALIGN L-F-AFM-GRL-ALIGN --settings local.yaml
```

`--id` 可放一個或多個 v3 實驗 ID（例如 `C-F-NOAFM`、`L-Z-VISA-E240`）。每個 ID 會依序：

1. 從 `weights/manifest.json` 記錄的固定 HF revision 匿名下載 E120 權重，核對大小與 SHA256。
2. 核對本機資料集產生的訓練集與官方測試集分法，與訓練時記錄的指紋相同。
3. 用和正式 Plain 評估相同的 v3 runtime 建模、strict 載入權重、抽取測試特徵並計算每個協議的 Rank-1 / mAP。
4. 與 `results/runs/<ID>/<run_id>/plain.json` 比對，每格差距小於 0.01 個百分點才算 `MATCH`。

全部 `MATCH` 時結束碼為 0，任何不一致為 1，前置檢查失敗為 2。報告與特徵快取寫到 `.local/reproduce/`（`--output` 可改）。

已驗證（2026-12-12，main `11bfa08` 加上本指令，RTX 5070 Ti）：CARGO M14、M15 與 LAGPeR M14、M18 由公開權重重測，所有協議與正式結果一致（最大差距 0.0002 個百分點）。LAGPeR M14 是在另一台機器訓練與評估的。

## 舊版模型

舊版 v1.5 模型用 `scripts/workspace.py` 的重現流程：用公開 HF 固定 revision 匿名下載 E120，驗 SHA256、strict load 並以鎖定 parser/evaluator 重算。GPU smoke 與 E120 重算、重新訓練的證據分開記錄。
