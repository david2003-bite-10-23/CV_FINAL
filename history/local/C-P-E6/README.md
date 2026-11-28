# E6 SRCPS

本版以 PersonViT E240 + 4 Experts Pilot 為底座，修改 DLFM 的兩組 Cosine Top-64 索引。INV 和 SPE 都保留各自原始前 48 名，再從原始第 49–96 名依序補滿 16 個。INV 使用局部冗餘懲罰 λ=0.10、σ=1 grid unit。SPE 另對 INV 已選中的同一格扣 β=0.03。局部核是正 cosine 乘上高斯距離核。兩分支可以選中同一格。

## 執行

在 PowerShell 開啟共用前景佇列。此參數表示確認沿用固定底座每個 epoch 的 181 步。規格表寫 200 步，而現有 loader 使用 `46367 // 256 = 181`，因此 E6 20 epochs 共 3,620 步。

```powershell
Set-Location -LiteralPath '<private-path>'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\shared_e6_srcps\run_e5_e6_e7.ps1 -Accept181Steps
```

單獨執行短測時，使用相同命令並以 `-PreflightE6` 取代 `-Accept181Steps`。單純檢查 CPU 或重建抽樣診斷時，進入 `shared_e6_srcps\source`，用 `visa-v75-local` 的 Python 分別執行 `pilot_srcps_checks.py` 或 `pilot_srcps_diagnostics.py`。

佇列依序跑 E5 → E6 → E7。各自有獨立目錄和 20 epochs，重跑佇列會跳過完成的實驗，並從同版最新的里程碑續訓。GPU writer lock 由既有機制管理。

## 底座與設定

- 共用 repo commit `70425b607d759197c8f8f115c16f00a2e7a5337b`。
- 共用 PersonViT E240 初始化 SHA256 `4f562d20a555d61e4677d940b8b49785c952226646a1a25d72595b4ddcd87a12`。
- 固定切分 SHA256 `7a23f70a7c00ad0c405fe31749fb258153ed6ffbbc3193f645a302689ce67822`。CARGO 訓練 46,367 張和 2,250 IDs，train-derived validation 5,084 張和 250 IDs。
- B256、seed 0、每個 identity 4 張、NaiveIdentitySampler、SGD momentum 0.9、weight decay 0.0001、base LR 0.008、預訓練 LR 倍率 0.2、warmup 300 iterations、CosineAnnealingLR 最低 LR 0.0000016。Resize 256×128、patch 16×16、stride 12。AMP、Activation Checkpointing。完整設定在 `config/resolved.yaml`。
- E005、E010、E015、E020 皆保存模型、optimizer、scheduler、AMP scaler、epoch、RNG 和 sampler。E20 驗證輸出 ALL、AG、AA、GG 的 Rank-1、mAP 和 embeddings。使用固定 train-derived validation、原本的 Plain 評分。

## 實作與檢查

在 `shared_e6_srcps/source/fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py` 的 `Vision_Transformer_ViSA.forward`，`local_features[:, 2:]` 去除兩個前綴 token。Patch embedding 的卷積輸出依 row-major flatten。INV 和 SPE 使用同一份 `local_feat`，與各自單一全域特徵向量算 cosine，得到兩份 `[B,N]` 分數。原始 Top-64 依分數降序，SRCPS 輸出也依原始分數降序。

`pilot_srcps.py` 只回傳無梯度的索引和 fallback 代碼。GCN 收到既有 gather、複製和拼接的特徵。原底座在 `torch.no_grad()` 裡拼接 GCN 的 token 和 patch 輸入，這個原有梯度路徑予以保留。CPU 支援用特徵所在裝置建立 GCN identity matrix，與同批 E5/E7 的相容性修正一致。SRCPS 新增 0 個可訓練參數。

近常數分數、無效候選特徵或不合法的改進選取會按影像、分支退回原始 Top-64。原始 cosine 出現非有限數值或實際 Patch 數小於 64 時會停止。零懲罰直接使用原始 Top-64。正式路徑以 RGB 為輸入。

CPU 回歸、GPU 短測、固定訓練樣本統計和選取疊圖放在 `preflight`。E20 結果在 `metrics/E020_plain.md`，跨實驗結果在 `report.md`。`baseline_comparison.md` 列出對方 repo 的原始 E20 Plain 數值與核對範圍。完成佇列後會補上 E6 與這組參考數據的差值。
