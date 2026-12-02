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
