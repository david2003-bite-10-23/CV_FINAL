# ViSA 正式實驗啟動前工程驗收

下方為原始稽核紀錄。2026-11-30 的 View Token LR 修訂見 [決策紀錄](DECISIONS.md)。

基準為 [v1.5](specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md)、[已批准決策](DECISIONS.md) 與本次驗收要求。正式矩陣仍是 CARGO、LAGPeR 各八組，沿用官方底座與已定案的超參數。本次沒有正式 E120、Pilot、測試集評分或正式效率結果。

| 項目 | 原始問題與位置 | 修正及已核對內容 | 仍需取得的真實證據 |
| --- | --- | --- | --- |
| 1. Frozen optimizer | `model.py` 中的 `backbone.base.` prefix 把新增 View Tokens 也乘上 Frozen 的 0 factor，其餘 PersonViT 組則誤套 .2 factor | 以實際載入的 encoder 範圍分類。所有 16 組的新增 token 採 v1.5 的新參數規則，初始 LR 0.008，未凍結 PersonViT encoder 維持 0.0016。實際檢查 optimizer groups 並輸出 `optimizer_groups.json`。四組 Frozen encoder 未進入 optimizer。 | 每組正式 run 再各自保存實際分組。 |
| 2. 共同效能 | `scripts/benchmark.py` 同時要求 16 個 Lease | 用中央硬體設定，依已鎖定的模型子集測量。保留兩趟原始計時及順序，獨立發布供各持有者匯入。Finalize 強制核對 canonical 結果。 | v1.5 優先 RTX 5070 Ti，仍待在兩組員選定的 GPU 鎖定 profile。E120 出現後實際測量。 |
| 3. 任務狀態 | `registry.py`、`workspace.py` 釋放直接重排，缺少可核對的重啟入口 | 狀態仍為 TODO／RUNNING／COMPLETED。blocked、paused、retry_pending 是 phase。只有原持有者能明確 retry，保留 run、證據與檢查。隔離 Git CAS 已測競爭、暫停、釋放與交接。 | 正式 registry 仍待組員開始操作。 |
| 4. 復用 | `workspace.py` 以新目錄是否有 E120 判斷 | `verified_reuse` 以獲准的原 Run ID、E120 hash 與來源證據匯入，檔案衝突會停下。補項路徑不啟動訓練。隔離測試涵蓋成功匯入和衝突。 | `C-R0`、`C-F-PV4` 歷史候選待原組員提供或查驗 E120 及完整 provenance。只有數字或舊評估紀錄的成果仍屬歷史。 |
| 5. 跨機交接 | 原 Lease 綁現有操作者，缺交接握手 | Offer／accept 透過 CAS 保留 run、E120 allowlist、checks。接手下載匿名定版 HF，以本機資料核對清單並 strict load，同步已合併的證據。 | 兩台真實組員電腦和公開 E120 的完整來回尚待驗收。 |
| 6. Checkpoint | `train.py` 直接用目前 HEAD 比對，文件更新會阻斷 Resume | 保存原始 code SHA，另驗證 Git runtime tree。README 更新可恢復，runtime 修改需回到原 revision。每 2 epoch 原子提交完整 checkpoint，成功後移除上一份，E120 最終保留。中斷後比對 optimizer、scheduler、scaler、RNG 和 sampler，保留重播區間的舊 log。 | 正式長訓練中的真實斷電或程序被強制終止仍待環境驗證。 |
| 7. 研究鎖 | `settings.py` 依操作者自填的 baseline 和檔案 hash | `registry/research_lock.json` 記錄兩套 official train rows、步數及原始權重／轉換 tensor hash。16 組實際建出模型、optimizer、scheduler，檢查 loss 名稱、sampler、LR、batch、Top-K、AMP 和 AC。 | 第二組員電腦須通過相同資料列與初始化張量指紋。 |
| 8. E6／E7 | 缺真正 forward/backward 整合與官方等價性證據 | CPU 實際執行 E6、E7、Full、Frozen 的 forward/backward，檢查 selected indices、Router gradients、Frozen 和 View Tokens。以同權重及同輸入比較兩資料集的原版 JX8 backbone，五個輸出皆逐位相同。 | 見下方 E6 規格文字差異。正式研究公式沿用當前實作。 |
| 9. Test Firewall | FastReID 的 EvalHook 最後一次迭代亦會執行 | 正式 worker 限制只讀官方 train parser，禁止 combine-all，從 hook 清單移除 EvalHook。Eval、Verify 以固定 E120 與事先鎖定的方法為入口，跨平台重現也驗相同 lock。測試覆蓋錯誤路徑和最終 EvalHook。 | 正式 E120 後才驗證實際 official test；目前沒有打開 official test 做評分。 |
| 10. 完成驗收 | `results.py` 曾允許摘要與布林通過 | 重新核對 E120 payload、原始 code/config/train split、原始 epoch log、optimizer groups、測試清單與計數、正式指標與計時樣本、效能、診斷、匿名公開 HF bytes、重現結果及已合併遠端 raw blob 的 SHA256。 | 完整真實驗收待正式 E120、已核准 HF 與 canonical 效率。 |
| 11. GitHub 同步 | `sync_run` 在工作目錄直接寫入、commit，缺已發布證據的衝突處理 | 隔離 worktree、非強制 push，阻擋原始成果衝突。透過 PR 合併，並由中央原始資料再生 README、CSV、報告與 registry snapshot。 | 真實 results PR／第二組員審核、合併、快照 PR 和 HF 路徑待第一個合法 E120；驗收未寫入正式 registry。 |
| 12. Agent 文件 | 早期 checkpoint 與認領說明未涵蓋後續決策 | 保留原規格文件，`AGENTS.md`、`OPERATIONS.md` 指向已批准新決策和同一套流程。README 繼續由中央來源生成。 | 附錄 A.6 的梯度驗收文字由組員確認，其餘未發現需改科學規則的指令矛盾。 |

## 資料與來源核對

| 資料集 | 官方訓練圖數 | PID | Batch／instances | Steps／epoch |
| --- | ---: | ---: | ---: | ---: |
| CARGO | 51,451 | 2,500 | 256／4 | 200 |
| LAGPeR | 40,770 | 2,708 | 128／8 | 318 |

資料列雜湊涵蓋相對路徑、PID、camera 與 view，兩份官方 baseline YAML 與 pin 住的官方提交逐行相同。LAGPeR 沿用本地 Moodle 解壓資料。PersonViT 原檔 SHA256 與固定 revision 的公開 LFS metadata 一致。各 stride 的轉換 tensor hash 單獨鎖定，避免把封裝器差異當作參數內容差異。 [中央鎖](../registry/research_lock.json) · [JX release](https://github.com/huggingface/pytorch-image-models/releases/tag/v0.1-vitjx) · [PersonViT fixed revision](https://huggingface.co/lakeAGI/PersonViT/tree/db5f050e08e827aac0227394a317b6bd7175a471)

上游 CARGO YAML 本身列 B128。上表 B256 來自 v1.5 已批准的本專案 CARGO 正式設定。LAGPeR B128 依上游 YAML。訓練清單按相對檔路徑作固定排序，讓兩台電腦使用同一個 sampler 輸入順序。

## E6 梯度差異

官方 ViSA 的 `gather` 位於 `no_grad` 外，因此單獨測試 `gather` 可回傳到選中的 patch。官方實際 Graph 路徑在 `torch.no_grad()` 內拼接 `feat_sp/feat_vp` 並建立 edge，Graph 的直接輸入對 patch 斷梯度。保留該行為及外側 residual。若附錄 A.6 的驗收文字指的是「Graph 直接把梯度送回 patch」，請組員確認將驗收文字修訂為官方行為，或另行批准科學定義變更。此工程 PR 保留官方當前行為。 [v1.5 附錄 A.6](specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md#a6-參考演算法與工程實作)

## 重跑本機驗收

| RTX 3080 Ti train-only smoke | 執行步數 | 通過 AMP finite 檢查的更新 | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: |
| CARGO Frozen Full B256 | 7 | 5 | 9.34 GiB | 10.09 GiB |
| LAGPeR Frozen Full B128 | 8 | 5 | 4.41 GiB | 5.49 GiB |

兩次 smoke 的凍結參數 hash 與梯度檢查通過。16 組 optimizer groups 的本機原始輸出位於 `.local/pre-launch-audit/optimizer-verified/`。Frozen 正式 run 另保存 `frozen_parameters.json`，供 E120、跨機接手及 finalize 核對。隔離 Git 遠端另測結果分支建立、合併、重新讀回 raw SHA256 與重複同步。

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe"
& $py -X utf8 -m unittest discover -s tests -v
& $py -X utf8 scripts/workspace.py preflight --local --id L-Z-FULL
```

`preflight --local` 只跑固定 physical batch 的 train-only smoke，結果寫到忽略的 `.local/preflight`。不取得正式 Lease、不建立正式 checkpoint。操作手冊在 [OPERATIONS.md](OPERATIONS.md)。
