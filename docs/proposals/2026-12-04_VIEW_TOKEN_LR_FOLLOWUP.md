# View Token LR 修正後續：Full 重新開放、C-Z-FULL 退役、Frozen 特徵坍縮、blocked_reason 路徑外洩

提出人：wyw211（由 Agent 整理）。本文件只提議，不改 registry、規格或程式；四項都需倉庫負責人決定。

## 1. 提議重新開放 CARGO Full（M06，`C-F-FULL`）認領

[CARGO 6/2/2 與認領調整](../specs/CARGO_PV622_AND_CLAIMS.md) 因舊 run 的 View Token LR 為 0.008 將 M06 Full 退役，並寫明「兩資料集 Full／Frozen Full 均暫停新認領」。

該規格之後，新 PersonViT run 的 View Token 已由程式固定為 `BASE_LR × VIEW_TOKEN_LR_FACTOR = 0.008 × 0.2 = 0.0016`（`visa_workspace/model.py` 設定 factor，並在訓練前核對 `backbone.base.view_token_sky/ground` 的實際 LR）。三個新 run 的 `optimizer_groups.json` 都已確認：

| Run | View Token 實際 LR | 證據 |
| --- | --- | --- |
| C-F-PV8 `759a84b7…` | 0.0016 / 0.0016 | [optimizer_groups.json](../../results/runs/C-F-PV8/759a84b70f844310a6ca03af6dc79f74/optimizer_groups.json) |
| C-F-PV622 `4fbbf54f…` | 0.0016 / 0.0016 | [optimizer_groups.json](../../results/runs/C-F-PV622/4fbbf54f5966441b825c1bef4291ae23/optimizer_groups.json) |
| C-Z-PV8 `867ff53a…`（Frozen） | 0.0016 / 0.0016 | 結果 PR [#33](https://github.com/david2003-bite-10-23/CV_FINAL/pull/33)（見第 3 項，暫不合併） |
| C-F-E7 `8638d914…`（訓練中） | 0.0016 / 0.0016 | 完成後隨結果 PR 提交 |

暫停的原因已經消除，因此提議：

* 把 `C-F-FULL` 的 registry phase 由 `paused` 改回可認領，用現行程式重新訓練 E120（View Token 0.0016）。
* 由於 `UNCLAIMABLE` 目前包含所有 `*-FULL` 任務，需由倉庫負責人決定是放寬此限制，或由負責人指定認領人。
* LAGPeR 的 Full／Frozen Full 另依 LAGPeR 進度決定，本提議不涉及。

## 2. C-Z-FULL（M09 Frozen Full）也使用 0.008，建議同樣退役

退役表只列出 M02 PV8、M04 E6、M06 Full，未列出 M09。但 `C-Z-FULL` 現有 run `7b5829fa…` 的 `optimizer_groups.json` 中，View Token 位於 LR 0.008 的群組（兩個群組皆為 0.008；Frozen 設定下 ViT backbone 不在任何群組）：

| Run | View Token 實際 LR | 與現行規則 |
| --- | --- | --- |
| C-Z-FULL `7b5829fa…` | 0.008 / 0.008 | 不符（應為 0.0016） |
| C-Z-PV8 `867ff53a…`（同為 Frozen） | 0.0016 / 0.0016 | 相符 |

同一組 Frozen 實驗中，PV8 用 0.0016、Full 用 0.008，兩者無法直接比較。建議：

* 依 M06 的處理方式，將 `C-Z-FULL` run `7b5829fa…` 退役，保留 E120 身分、結果、最佳化器證據及權重來源；
* 結果 PR [#19](https://github.com/david2003-bite-10-23/CV_FINAL/pull/19)「Record C-Z-FULL verified evidence」不合併，改為退役紀錄；
* 與第 1 項一併決定 `C-Z-FULL` 是否以 0.0016 重新開放。但重新訓練前須先處理第 3 項。

## 3. Frozen 系列（M07、M09）E120 特徵坍縮，正式結果接近 0

兩個 Frozen run 的 E120 正式測試（Plain，R1 / mAP）：

| Run | ALL | AG | GG | AA | 最後一個 epoch 平均 loss |
| --- | --- | --- | --- | --- | --- |
| C-Z-PV8 `867ff53a…`（View Token 0.0016） | 0.00 / 0.10 | 0.00 / 0.04 | 0.00 / 0.20 | 0.00 / 0.15 | 16.77 |
| C-Z-FULL `7b5829fa…`（View Token 0.008） | 0.00 / 0.26 | 0.00 / 0.10 | 0.00 / 0.46 | 0.00 / 0.59 | — |
| 對照：C-F-PV8 `759a84b7…`（非 Frozen） | 74.36 / 69.31 | 76.60 / 72.38 | 88.39 / 84.95 | 85.00 / 71.22 | 0.55 |

C-Z-PV8 的 αQE、Re-ranking 也都是 R1 0.00。兩個 run 的 View Token LR 不同，結果都是 0，問題與 LR 無關。已排除與仍待查的部分：

* **權重正確**：E120 checkpoint 中凍結的 ViT（例如 `backbone.base.blocks.0.attn.qkv.weight`）與 PersonViT E240 預訓練權重逐位相同；`optimizer_groups.json` 中沒有 ViT block 參數。
* **評估流程本身沒有問題**：以快取的 `features.npz` 獨立重算（cosine，排除同 ID 同相機），ALL R1 同樣是 0.00；INV 半段與 local 半段分開算也都是 0.00。特徵沒有 NaN。
* **特徵坍縮**：隨機 2,000 張影像兩兩 cosine 平均 0.948；平均向量的範數是單張範數的 0.97，幾乎所有影像輸出同一方向。
* **訓練沒有學到身分**：loss 由 52.5 降到約 16.8 就停住（非 Frozen 的 PV8 是 0.55），數值接近 ID 分類仍在亂猜的水準。凍結的 PersonViT 即使完全不訓練也應遠高於 0，因此問題應在 Frozen 模式下可訓練部分（prompt、experts、DLFM、head）的前向或梯度路徑，例如 `visa_workspace/model.py` 的 `train_frozen()` 把 `patch_embed`、`blocks`、`norm`、`b1` 設為 eval 後，prompt 與 view token 經過這些模組的路徑是否仍正常。此部分需熟悉 workspace 模型程式的組員確認。

建議：

* C-Z-PV8 結果 PR [#33](https://github.com/david2003-bite-10-23/CV_FINAL/pull/33) 與 C-Z-FULL 結果 PR [#19](https://github.com/david2003-bite-10-23/CV_FINAL/pull/19) 都暫不合併；
* 兩個 Frozen 任務在修正前暫停，修正後先用短 Pilot 確認 R1 明顯大於 0，再重訓 E120；
* LAGPeR 的 Frozen 任務（L-Z-PV8、L-Z-FULL）使用同一份程式，開始前也需先確認。

## 4. 錯誤訊息把本機路徑寫進共用 registry，導致所有人 sync 被擋

`visa_workspace/workspace.py` 訓練失敗時：

```python
raise Blocked(f"{reason}。詳見 {log_path}")
```

`log_path` 是絕對路徑（含使用者的磁碟與資料夾名稱）。這段文字成為 `blocked_reason` 寫入 `registry-state`，`render.py` 再把它寫進 README.md 與 `registry/snapshot.json`。`publication.audit_staged()` 會拒絕本機路徑，因此**任何人**之後做 sync 都會被擋下，直到該任務被 `retry` 清掉 `blocked_reason`。已實際發生四次：

* 2026-12-03 C-F-PV622 第一次啟動時因 GPU 鎖被佔用而 blocked；
* 2026-12-03 C-F-PV8 收尾時的錯誤訊息也含直譯器路徑；
* 2026-12-04 C-F-E7 兩次啟動失敗（未設定 `dmgf.teacher_snapshot`；環境缺 `transformers==4.49.0`），兩次的 `blocked_reason` 都含 train.log 絕對路徑。

當時以 `retry` 清除後恢復。建議修正方式（擇一）：

* 寫入 `blocked_reason` 前，把路徑轉為相對於倉庫根目錄（`log_path.relative_to(ROOT)`），或只寫 run id；
* 或在 `registry` 寫入 `blocked_reason` 時，套用與 `publication` 相同的私人路徑規則做遮蔽。

程式修正會改變 `code_sha`，因此由倉庫負責人決定時機，本 PR 不改程式。
