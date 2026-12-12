# 原始報告與來源

| Run | 原始報告 | 實際訓練 checkpoint SHA256 | 警告 |
| --- | --- | --- | --- |
| CARGO C-R0 | [Top-2](reports/C-R0/report.md) | `79ed8d316757aa1e1cca3f21cd7b920d0001ffb6e11b18d685bc9a1176af39d0` | JX View Token LR 0.008 |
| CARGO C02 | [Top-2](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/research/etgm_usage_allocation/reports/C02/report.md) · [v4.1](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/research/etgm_usage_allocation/reports/C02-v4.1/report.md) | `33826c685321391d6c8b998d25c986d2d8c45f169fb11f9cea3536972ac275ce` | NONCOMPLIANT / EXPLORATORY_ONLY。PersonViT View Token LR 實際 0.008，規格 0.0016 |
| LAGPeR L-R0 | [使用率與容量](reports/L-R0/report.md) | `afac6727b8162cb24641d5507dfc4a99e91b1d74ef82b55d6247e304740b79ce` | CONFIG_CHECKED，JX View Token LR 0.008。DONE_WITH_WARNINGS 由 Shared 鄰接容量接近 90% 門檻觸發，三組 CAPACITY_SENSITIVE 均為 false |

三份 checkpoint 的實際檔案及逐組快取均重新核對 SHA256。C-R0、C02 檔為 safetensors，L-R0 為原本本機訓練 checkpoint。HF 的 L-R0 推論版以獨立檔案雜湊列在原 audit。公式用原生已選兩個 Expert 的 weights，與實際 logits 重算 selected softmax 核對。完整誤差、近 tie 數、快取雜湊、train/split manifest、原捕捉程式指紋及狀態均見 [source_index.json](data/source_index.json)。舊 run 日誌有本機路徑時遮蔽使用者根目錄。[三份配置](configs/) 保存 resolved config、optimizer groups、診斷設定及公開權重的固定 revision。

CARGO 使用 46,367 fitting 影像與 5,084 held-out 影像。LAGPeR 使用原 E20 seed 0 切分，36,693 fitting 影像與 4,077 held-out 影像。其實際 Shared/Aerial/Ground 筆數及 PID 數由逐筆快取的 row index 核對，完整表見 [manifest_summary.csv](data/manifest_summary.csv)。Full 為同一 train 來源的兩部分聯集。官方 test 未參與排序或容量決策。

Router 先以 Linear 計分，Top-2 記錄原 forward 的順位，再用 selected softmax。Aggregate 對兩份係數以 [N, 1, 1] 廣播。全 E softmax 屬 Balance 路徑。實際來源為 [CARGO 擷取底座 Router](https://github.com/david2003-bite-10-23/CV_FINAL/blob/ad95c3a3a0c48b4c1ba720dd8f6e9a91206fc2ac/fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py#L235) 和 [LAGPeR 原 run Router](https://github.com/david2003-bite-10-23/CV_FINAL/blob/808aaec0f1cd69780b3ec1dd8409ef034eaa7d76/fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py#L235)，兩處 Aggregate 見同文件 `_compute_expert_output`。重新後處理只驗證既有 logits 和係數，沒有執行新的 Linear forward。

## 原有擷取與統計入口

以下保留實際對應的歷史指令。這些入口需要有權限的本機資料和相應固定權重。大檔只由使用者依專案流程另行取得。

```powershell
# CARGO JX8 C-R0，擷取缺少的原生 Router 資料
python -X utf8 -u .\diagnostics\cargo_clustering\top2_weights\run_weights.py --config .\diagnostics\cargo_clustering\top2_weights\c-r0.yaml --allow-extract --resume
# CARGO C02，使用既有全量 Router 快取
python -X utf8 -u .\diagnostics\cargo_clustering\top2_weights\run_weights.py --cache-only --resume
# LAGPeR L-R0，沿用原本 L-R0 E120 Top-2/資料切分
python -X utf8 -u .\diagnostics\lagper_usage\run_usage.py --device cuda --resume
```

C02 歷史入口有與原 manifest 完全相同的 [位元級封存](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/research/etgm_usage_allocation/versions/C02/run_weights.py)，重現時可放回隔離工作樹的原模組目錄。現行 CARGO 入口同時支援 C-R0。L-R0 入口需要原 L-R0 訓練 worktree `808aaec` 與本機原始 E120。v4.1 源碼在 capacity_v41 (external historical asset)，本歸檔預設只再生 Router 使用率和容量輸出。

三份真實 run 的本機逐圖紀錄、原圖、PID 分割清單、特徵快取和權重遵循專案私有資料規則。公開資料以 aggregate CSV/JSON、原報告、原始程式、設定、雜湊和重建指令交付。原日誌不另外存在的 run 以原 manifest 與報告為證據。

原報告原樣保存，內含原本的本機 PNG 相對連結。專案的 publication audit 禁止提交 PNG；[原圖索引](FIGURES.md) 提供原圖雜湊位置及公開 SVG 對照。公開圖以重新核對的彙整數據生成。
