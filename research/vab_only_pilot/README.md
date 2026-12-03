# CARGO VAB Only E20

## 目前狀態

架構、來源驗證和四張訓練影像的煙霧測試入口已建立。使用者已批准以候選切分執行，入口要求明確帶上 --accept-candidate-split。歷史 PV4 E20 的公開封存有模型、設定、訓練日誌和 dirty source patch。該 patch 加入 cargo_val.py 的 import，卻未收錄當次使用的檔案。原 repository 的 datasets/ ignore 規則同時忽略了這個同名子目錄。後續 70425b6 提交了候選 parser。

本機候選 manifest 與後續 parser 的 train、query、gallery 順序一致，2,250 train PID 和 250 validation PID 互斥。AA 的 249 個有效 query 及順序也與歷史 PV4 報表一致。若要證明原始 PV4 E20 的完整切分，仍須當時的 manifest 或 parser 版本證據。這次採 CANDIDATE_SPLIT_COMPARISON 標籤，使用同一候選切分評估兩組。

## 模型與來源

| 資產 | SHA256 或 Git commit |
|---|---|
| PV4 E020 model.safetensors | 1a658afe7cb2f7aae676b9d84a15c960e57b5ef9459e4ea677b38ae7e6708a35 |
| E020 原始 model_final.pth，封存紀錄 | 94b6c5a3547abd626b8055de05ff3953ed150e2100f1059b9f8515ccbd2bf0f8 |
| PersonViT 原始 checkpoint0240.pth | 162c5a4da79fa1db85302be4049a4a172d7ec8d0f49209f3d3bbc150b0a547c7 |
| 同系列轉換後 teacher_e240_s12.pth | 4f562d20a555d61e4677d940b8b49785c952226646a1a25d72595b4ddcd87a12 |
| 本機候選 split 內容 | 7a23f70a7c00ad0c405fe31749fb258153ed6ffbbc3193f645a302689ce67822 |
| 原始 resolved config.yaml | 20c75ac7729b6e50753b3b89f0b76659c4326aa266cdf220339e0dac705c436c |
| 歷史原始碼 | a477b54efb50a80d7a6927398c506cda7c8da2a9 |
| 歷史 dirty source patch | 53d1e3c001c3ad648f32b450582e66307c51d9734ba671d40f7e6d06f147afab |

原生 backbone 在 b1 和 LayerNorm 後取得同一次 forward 的 g、v。VAB Only 保留完整的 PersonViT patch token 和 view token 計算。模型物件只建立 base、b1 及訓練時的 Global／View Heads。原始順序的共用初始 tensor 取自一次全新初始化的獨立 PV4。E20 checkpoint 只用於舊模型推論測試。共用初始化等價以本機重建的 PV4 為對照，歷史 run 開始前的 tensor 快照未封存。

### 原始 Loss 路徑

| 保留項目 | 原生計算 |
|---|---|
| Global identity CE | Global BN 後 classifier logits 的原生 CE，ε=0、weight 1。原 loss 對非零值計數做 reduction。 |
| Global triplet | Global BN 前 g−v，hard mining、未正規化的 Euclidean 距離、margin 0 soft-margin、weight 1。 |
| View CE | View Head 的 BN 後 logits，Aerial=1、Ground=0，ε=0、weight 1。 |
| View orthogonality | Global BN 前 g−v 和 View Head BN 前 v 的逐筆 cosine 絕對值均值，weight 1。共同梯度保留。 |

歷史模型會依序呼叫同一 Global Head 處理 g−v 和 g。只使用 g−v 那次的輸出計算 Global losses，兩次呼叫均更新同一 BN 的 running stats。VAB Only 保留這個順序。檢索直接抽取 g−v 的 768D 向量，不通過訓練 head。Local identity CE、Local triplet 和 0.0001 權重的 MoE balance loss 移除。

Loss 來源位於隔離歷史樹的 fastreid/modeling/meta_arch/baseline_multi_view_ViSA.py，CE 與 Triplet 函式位於 fastreid/modeling/losses/。Patch 與 expert 模組仍可在完整 PV4 的來源查看。原 LR policy 是 SGD base 0.008、backbone.base. 與 backbone.b1. ×0.2。兩個 View Token 的 base LR 都是 0.0016。原訓練設定為 B256、8 workers、4 張/ID、181 steps/epoch、20 epochs、300-step warmup、AMP、AC。

## 本機操作

    Set-Location -LiteralPath "$env:USERPROFILE\Desktop\新增資料夾\visa-team-workspace"
    $py = "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe"
    & $py -X utf8 -u .\research\vab_only_pilot\run.py --preflight --accept-candidate-split
    & $py -X utf8 -u .\research\vab_only_pilot\run.py --accept-candidate-split --resume
    & $py -X utf8 -u .\research\vab_only_pilot\run.py --status

完整指令先用舊權重擷取 PV4 G02，接著只訓練新 VAB20，最後兩組都以原生 Plain cosine 評分。可加 --phase baseline、--phase train 或 --phase evaluate 單獨執行。報表會列 ALL／AG／GG／AA 的 R1 與 mAP 差值和有效 query 數，每個方法的原始分數與雜湊存到 metrics 子目錄。

正式輸出位於 .local/vab-only-pilot/pv4-vab20。原始 B256、8 workers、181 steps、AMP、AC、scheduler、SGD 與固定 E20 保留。訓練 E005／010／015／020 保存完整 checkpoint，另保留最近兩份 rolling。續跑從已提交的 epoch 邊界恢復，重建 worker 串流並核對已完成的路徑順序和最後邊界的增強影像；重建期間沒有參數更新。同一指令可在中斷後重跑，評估會核對並復用已完成的 shards。因歷史 loader 使用 8 個 workers，未啟用每 50 步的 mid-epoch checkpoint。每 5 epoch 原本評估 iterator 的 CPU RNG seed draws 予以保留，完整評估延到 E20。

CPU 煙霧測試輸出在 .local/vab-only-pilot/pv4-vab20-smoke。用 --smoke 觸發。它只在記憶體調整歷史 GraphConvolution 內固定 CUDA 建立單位矩陣的設備參數。正式程式來源維持原樣。

## 本機驗證

四張訓練影像的 CPU 煙霧測試通過。VAB Only 訓練模型有 94,633,728 個參數，僅 VAB 推論有 92,901,120 個參數。共同 Loss 和 optimizer 參數組相符，Global BN 更新兩次，舊 PV4 G02 與原版 BN 前輸入的最大絕對誤差為 0。Local loss 與 MoE balance 都對抽查的 VAB 參數產生有限梯度。原生 Plain evaluator 也通過同 PID／同相機排除和無有效配對 query 的回歸測試。
