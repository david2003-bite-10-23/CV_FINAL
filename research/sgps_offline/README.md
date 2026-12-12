# SGPS 離線調查

使用既有 CARGO M03 PV4 E120 和歷史 90/10 Pilot 清單，固定分析 5,084 張／250 PID。程式核對正式訓練清單雜湊與重疊範圍，報告以 train-seen／in-sample 解讀。整個流程只讀 CARGO 官方 train 之下的影像。

在 visa-team-workspace 根目錄，PowerShell 前景執行：

    & "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe" -X utf8 -u .\research\sgps_offline\analyze_sgps_e120.py --install-deps --resume

- 預設 CUDA、batch 8，PV4 完成後釋放再載入外部模型。獨立依賴安裝到 .local/sgps-e120/deps。
- 預設沿用 .local/cargo-clustering/weights/C04 中的 PV4 E120 safetensors、原解析設定和 provenance。預設輸出 .local/sgps-e120/analysis。
- 可用 --dataset-root、--checkpoint、--config、--split-manifest、--clip-weight、--device、--batch-size、--output 指定路徑或資源。續跑需沿用相同指紋。
- --smoke-test 固定使用兩張影像（各一視角）；預設輸出到 .local/sgps-e120/smoke。--summarize-only 核對既有 raw SHA，再於 CPU 重產報告。
- CLIP-DINOiser 固定官方 commit a954aae6fb61f5ff18834e50a0c78a2258cd9afb。官方 checkpoint 和對應 ViT-B-16 laion2b_s34b_b88k 均核對 SHA256，若缺檔會從已鎖定 URL 下載。模型繼續使用官方自訂文字 demo 的 no-background 路徑，擷取 learned pooling 後的 logits，保存正／負概念、尺寸及權重來源。
- 原生、融合各自輸出 INV／SPE Top-64 交集、交集除以 64、Jaccard、影像分布、不同 K 曲線，以及 patch 座標的選取／共選次數。跨分支共選只作統計。圖表由 raw_scores.npz 自動產生。
- raw score 陣列的分支順序為 INV、SPE，patch index 從 0 開始、按列展平。影像鍵與 PID 屬本機分析資料。交給 ChatGPT 時先提供 REPORT.md、summary.json 與五張圖。


## 公開成果

[完整分析報告](results/REPORT.md) · [彙總數據](results/summary.json) · [來源及 SHA256](results/provenance.json) · [各 patch 位置共選統計](results/patch_overlap_by_position.csv)

公開版本包含彙總數據與五張 SVG。替換分數圖採分箱計數，以便公開群體分布。逐圖資料及模型資產存於本機。

## 新工作區準備

將 CARGO 資料根目錄填入本機 local.yaml 的 datasets.CARGO.root。從既有訓練工作區可直接復用本機 C04 目錄。新工作區可從已驗收的 M03 run 複製權重來源與配置，啟動時程式會核對 SHA256 並在缺少時下載鎖定的公開權重。

    $source = ".\results\runs\C-F-PV4\af3e142ecd1341419f38f4af3498354f"
    $cache = ".\.local\cargo-clustering\weights\C04"
    New-Item -ItemType Directory -Force -Path $cache | Out-Null
    Copy-Item -LiteralPath "$source\hf.json","$source\provenance.json","$source\resolved.yaml" -Destination $cache

## Patch 與 Token 消融

| 實驗 | 執行程式 | 歸檔 |
|---|---|---|
| SGPS α=0.0–0.5 | [evaluate_sgps_training_free.py](evaluate_sgps_training_free.py) | [報告](results/patch-alpha-sweep/REPORT.md) · [CSV](results/patch-alpha-sweep/metrics.csv) |
| 原生、隨機、最低分 Patch 與 Global／Local | [sgps_selection_ablation.py](sgps_selection_ablation.py) | [報告](results/patch-and-token-ablation/REPORT.md) · [CSV](results/patch-and-token-ablation/metrics.csv) |
| g、g−v 與 frozen BNNeck 的 2×2 | [sgps_global_token_ablation.py](sgps_global_token_ablation.py) | [報告](results/global-token-2x2/REPORT.md) · [CSV](results/global-token-2x2/metrics.csv) |
| G02／G04 官方測試 | [Archive only – official-test utility](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/research/sgps_offline/sgps_global_token_official_test.py) | 待取得完整分數 |

上面前三組使用 PV4 E120 在 CARGO 官方 train 已看過的 Pilot 影像，包含 5,084 張、250 PID。報告目錄中的 provenance.json 保存資料切分、原執行指紋、來源程式同一性與公開檔案 SHA256。公開檔案使用彙總指標。這三組分數用於解析模型在已見資料上的行為。

先按上文準備權重、資料根目錄及語意快取，再從工作區根目錄依序執行。重現時若本機既有執行的程式或 evaluator 指紋與目前 checkout 不同，使用新的輸出位置或原始 checkout。官方測試須顯式指定 split。

    $py = "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe"
    & $py -X utf8 -u .\research\sgps_offline\evaluate_sgps_training_free.py --model-tag E120 --resume
    & $py -X utf8 -u .\research\sgps_offline\sgps_selection_ablation.py --epoch 120 --resume
    & $py -X utf8 -u .\research\sgps_offline\sgps_global_token_ablation.py --epoch 120 --resume
    & $py -X utf8 -u .\research\sgps_offline\sgps_global_token_official_test.py --epoch 120 --split official-test --modes G02 G04 --resume

前三組的原始工作區程式版本以 provenance 為準。固定基礎來源是 **ad95c3a3a0c48b4c1ba720dd8f6e9a91206fc2ac**；本目錄提供當次使用的消融程式。既有 SGPS 圖表的原版報表程式仍在 PR #25 的 commit 9980840。SRCPS 是另一組 selector 改動，見 [SRCPS 成果](../srcps/README.md)。
