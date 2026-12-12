# VAB Only E20 輕量 A/B/C/D 調查

使用已完成 CARGO VAB Only E20、候選驗證集以及原始 Plain cosine evaluator。逐層讀出均在 BN 前。前 11 層使用 Block 原生輸出，第 12 層使用 b1 的原生 LayerNorm。兩行 post-softmax attention 從原版 attention 直接讀取。模型、權重、正式實驗和資料切分維持原狀。

從工作區根目錄執行。

    $py = "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe"
    & $py -X utf8 -u .\research\vab_only_pilot\abcd.py --smoke
    & $py -X utf8 -u .\research\vab_only_pilot\abcd.py --resume
    & $py -X utf8 -u .\research\vab_only_pilot\abcd.py --status

預設 CUDA FP32、推論 batch 128，OOM 時逐次折半。續跑沿用通過 checksum 的 shard 和評分。擷取、排序與 A/B/C/D 完成數量會顯示進度條。可按 Ctrl+C 中斷，再用同一指令接續。G12 必須通過四協議的 0.02 pp 門檻。GPU 與原分數有差異時會用歷史 CPU 距離路徑複驗。

可加 --skip-c2 省略額外 forward。可用 --skip-attention 省略注意力統計和 attention pooling，這會變更快取規格，請用新的 --run-id。所有輸出預設在 .local/vab-only-pilot/abcd-investigation/e020。REPORT.md 直接包含完整 A/B/C/D 數據、耗時和未完成項目，明細按表格摺疊。執行只讀 CARGO 訓練樹中的原候選驗證影像。

## 已上傳的實驗

[完整報表](results/abcd-e020/REPORT.md) · [公開來源與 SHA256](results/abcd-e020/provenance.json) · [前一組 VAB Only 與 PV4 E20 的 G02 比較](results/vab20-vs-pv4/REPORT.md)

公開成果含 B 的 48 組固定 20% 融合、A 的 72 種讀出、C1／C2 及 D 統計。實驗於候選驗證集執行。期末正式模型與官方測試成績維持獨立。公開檔案為彙總數據和程式，原始圖片、逐圖 attention 快取及 checkpoint 放在本機。

異機重現需準備既有 VAB20 E020 權重、原 run_lock.json、權重 receipt、G02 baseline 摘要、CARGO 影像與 local.yaml。摘要與權重 receipt 已提供在 results/vab20-vs-pv4；模型 SHA256 見 provenance。原始訓練 worktree 的 Git commit、dirty patch SHA256、候選 parser commit 以及相關檔案雜湊均記於 provenance。可從歷史來源 [cv-final-project](https://github.com/wyw211/cv-final-project) 建立 .local/vab-only-pilot-source，在指定基礎 commit 套用 [封存 patch](https://huggingface.co/WYW211/visa-agreid/resolve/056b23e9591158dbe3b7d727130b43efe5c36916/pilot/personvit_experts4/evidence/source_changes.patch)，然後從候選 parser commit 取 cargo_val.py。原 resolved config 取自同一固定 [封存 revision](https://huggingface.co/WYW211/visa-agreid/tree/056b23e9591158dbe3b7d727130b43efe5c36916/pilot/personvit_experts4)。程式啟動時會逐項核對。
