# ViSA v3 正式架構與輕量驗收

## 已鎖定

- M14、M15、M16、M17、M19 共用 B2/S19A 的 H Head E0 初始化，seed 1741。同一資料集內五組的 H Head 完整 state hash 相同。
- Alignment 變體保留 F Head，使用 B2 的 seed 1742。H 和 F 各自保留 CE 1.0、Triplet 1.0，重複的 G Head 與 G Loss 已移除。M17 只保留 H ReID Head，並維持既定的 View CE 與 GRL。M18 完整沿用原版 ViSA。
- 正式模型只用鎖定的 PersonViT Teacher E240 初始化 encoder。ReID Head 從 E0 建立。歷史 ReID E120 權重在唯讀鑑識入口使用。
- AFM 沿用 S14 的參數共享、初始化、G/V 聯合 RMS、0.2 mask 係數及 G 的 norm 還原。四個 AFM E0 tensor 與實際 Pilot 的 SHA256 一致。同一參數組執行 12 次，前 11 次將 G 寫回下個 block，最後一次位於 b1 的 LayerNorm 後，V 和 patch token 保持原路徑。

## 實測

| 驗收 | 結果 |
| --- | --- |
| v3 專項 CPU 回歸 | 7／7 通過，含錯誤 LR、Frozen tensor 被修改及 Frozen storage 混入 optimizer 的負向檢查。 |
| 真實 batch 煙霧測試 | 12／12 通過。CARGO B256，LAGPeR B128。各組至少 5 次實際 optimizer 更新。兩資料集 GPU 峰值配置量分別為 10.53 GiB、5.94 GiB。 |
| Frozen 與 F16 | 正式探測 AMP、AC 開啟。小批獨立 AC on/off 分別以 FP32 和 AMP 檢查特徵、Loss、梯度、參數 delta、BN buffers、Bank 與 Frozen hash。AFM 組另驗證 12 次共享與 ReID 梯度可到達最早 AFM 和兩個 View Token。 |
| 續訓 | 12 組走正式 Trainer restore 路徑，保存並還原 optimizer、scheduler、scaler、RNG、適用的 Bank 與 sampler。workers=0 的續訓下一個 batch 路徑與影像增強相同。AC 設定不同的 identity 會被拒絕。使用縮短 epoch 的隔離 checkpoint。 |
| 原始成果 | 與釘選 Git 基準比較，歷史結果、權重指標、舊規格、FastReID 和原評估器檔案無差異。 |

逐組原始證據位於工作樹的 `.local/v3-audit/smoke_report.md`。

## 舊 CARGO Frozen PV8

舊 E120 公開匯出共 1,102,575,528 bytes，完整 SHA256 與歷史憑證吻合。164 個 Frozen tensor 與鎖定的 PersonViT 初始化相同，三個 BNNeck 的 running variance 皆有限且為正。固定舊 evaluator 的手算測例通過。

用同一 evaluator 版本、同一批 32 張 train-derived 影像，對比舊 Frozen PV8 及已核對權重的正常 PV8。

| 模型 | Native concat 同 PID / 異 PID 跨視角 cosine | INV pre-BN 同 PID / 異 PID |
| --- | ---: | ---: |
| 舊 Frozen PV8 | 0.9504 / 0.9440 | 0.9967 / 0.9967 |
| 正常 PV8 | 0.8217 / 0.2167 | 0.9319 / 0.6614 |

舊 Frozen 的 INV 幾乎分不開這批樣本中的身分，local post-BN 仍有部分區分力。完整官方 Plain 重跑依輕量驗收範圍停止，舊 E0 更新對照仍未執行。當時 F15 保持 `BLOCKED_AUDIT`，後續結論見 [Frozen 異常調查](FROZEN_PV8_ANOMALY_AUDIT.md)。原始診斷位於 `.local/v3-audit/frozen-history/`。

## PowerShell 正式入口

十二組都已開放。正式入口仍核對 GitHub main 規格、CAS lease，並執行本機 preflight。

```powershell
Set-Location -LiteralPath "$env:USERPROFILE\Desktop\新增資料夾\visa-team-workspace\.local\final-locked-v3"
$py = "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe"
$settings = (Resolve-Path -LiteralPath '..\..\local.yaml').Path

& $py -B -X utf8 -u -m visa_workspace.final_v3.operator queue --dataset CARGO --settings $settings
& $py -B -X utf8 -u -m visa_workspace.final_v3.operator queue --dataset LAGPeR --settings $settings
```

同一 run 的續訓使用 `operator resume --id <實驗 ID> --settings $settings`。
