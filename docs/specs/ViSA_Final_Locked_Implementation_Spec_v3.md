# ViSA 期末專案：正式架構定案、實驗矩陣遷移及 Frozen 嚴格驗收規格

**執行對象：Codex / 專案 Agent**  
**規格狀態：使用者已定案（2026-12-08，最終 v3：正式矩陣、README 與 Frozen 異常調查、AC 強制開啟）；未核實的本機實作細節必須先驗收，不得自行補設計。**  
**目標 repository：`david2003-bite-10-23/CV_FINAL`，本機 `visa-team-workspace`。**  
**硬性要求：全部 12 組新正式任務（含 Frozen）、正式 batch smoke 及同 run resume 一律開啟 Activation Checkpointing（AC）與 AMP；不得因 Frozen encoder 處於 eval mode、顯存不足或實作方便而關閉 AC。AC-off 僅限隔離的正確性對照測試，不得用於正式訓練。**

**本次任務：更新程式、任務矩陣、README、測試及報告入口；執行安全的前置檢查與煙霧測試；交付使用者自行執行的正式訓練指令。不得自行啟動完整 E120 隊列、推送、覆寫歷史或刪除權重。**

---

## 0. 優先級與不可更改政策

1. 本文件覆蓋舊 v1.5 中與本次決議明確衝突的「新增正式方法、Frozen、LR、後處理、效能任務」條款；其他原規格、官方 protocol、資料防護、來源/權重 hash、可重現性、協作鎖與完成成果維持。保留 v1.5 原檔及其 SHA；建立新版本（例如 v1.6）及 migration 記錄，不能改寫舊規格並冒稱同一版本。
2. 先讀取本機現況、`git status`、HEAD、remote、registry、所有 run manifest、實際 B2/S19A 與 B4/B5/S14 程式及 E20 optimizer records。遠端參考版本 `8ab20edc539e8995f47949dbe46be1fe790a143c`，本機曾報 `ad95c3a3`；不可直接 reset/checkout 覆蓋未提交工作。所有修改以安全分支及可審查 diff 進行；本文件不是授權推送到遠端。
3. **本次只改使用者指定的範圍。** 未被指定移除的已完成實驗、README 的原始非指定資料（允許依報告脈絡重新排列）、config、歷史報告、原始 log、metrics、checkpoint、Hugging Face 來源、run ID、hash、舊 evaluator、registry 歷史一律保留原樣；不覆寫、不改標籤、不竄改數據、不默認重跑。不對未指定的其他實驗擅自刪除、改狀態、合併或取消任務。
4. 退出新正式方法：SSM、ETGM/DLFM、Parts、GR 分群、其他非本次指定新增模組。這不等同刪除原 ViSA baseline 或任何已完成歷史實驗。原 ViSA baseline 必須保留原 ETGM/DLFM 等官方組件。舊的 E6/E7/DMGF、M13、PV4、PV622、PV747 等已完成資料維持；若舊 Full/Frozen Full 仍是未執行的待辦且被本次 Proposed 明確取代，只從本次新方法待辦/主表退出，保留其原 ID、spec、歷史及可重現入口，列出 superseded 對照，不將其結果移植到新方法。其他待辦不自行取消。
   **本次新增明確排除：M06、M07、M09（CARGO/LAGPeR 兩者）退出現行 README 所有區段、認領入口及舊 active 任務展示；保留程式、原 spec、run、權重、歷史紀錄及重現入口。不得刪除資料或改寫舊 ID。M07 的歷史結果只供內部 Frozen audit；新正式 Frozen ViSA 控制組仍是必做，用新實驗 ID/新顯示名稱建立，不再顯示 M07，也不把未驗收 M07 指標搬入新表。**
5. `retrieval` 的移除範圍：專案額外 retrieval/postprocessing 任務（含 αQE、re-ranking、LAGPeR 額外 retrieval 工作流/表）停止新增，移除現行 README 的入口、主結果與 mandatory checks、排程/console 選項及正式報告引用；已做資料原封不動保留，舊重現路徑可保留為 archive，不刪檔。**不移除 ReID 原生 Plain cosine 評估、官方 query/gallery protocol，及老師規定的成功/失敗 retrieval visualization。** 若額外 retrieval 工作流與必做 evaluator 共用底層，僅停用前者的入口，不刪共用程式。不得將 matched gallery 診斷取代官方 test。
6. 所有新訓練 E0 從相同原始 PersonViT Teacher E240 初始化（非隨機 Backbone、非 E20/E120 ReID checkpoint）；所有新增模組、head、optimizer、scheduler、scaler、memory bank 全新。相同資料集、相同 seed 和共通參數初始化需 hash 對照；不得因新增模組改變共同參數 RNG。只允許同一 run、同身份及合法 checkpoint 續訓，不能跨變體 warm start。
7. 未能找到本機 B2/S19A 等必要實作證據時，以 `BLOCKED` 停止相應任務，列出缺失；不得捏造係數、Mapper、memory bank、AFM 公式。先完成不受阻的其他工作，將可確定部分寫入規格及驗收。所有真實測試結果附 log，未跑不得寫 PASS。

## 1. 已定案的正式 Proposed（不是 B5 直接 E120）

基礎：PersonViT ViT-B/16 + VAB，保留 768 維 G 與兩個 view token（Aerial/Sky、Ground）；採 S14/B4/B5 使用的逐層 V-only AFM；保留 B2/S19A 的「直接域內 Loss → 跨域單一 Mapper + 跨域 Loss」語意，去除 VD-SSM；增加 M13 風格 GRL，但監督位置改成 AFM 完成後的原生 pre-BN G′。不可稱 B5 原封不動延伸。不得新增 Part Queries、Local Head、ETGM、DLFM、SSM 或其他額外分支到 Proposed；訓練/推論不建立死模組；若基礎 factory 不得不建立，需明確移除無用參數及 optimizer entry，並證明新 forward 不執行。

### 1.1 Forward（Full）

```text
Image -> Patch Embed + pretrained CLS + new Sky/Ground View Token + PosEmbed
  -> Transformer block 1 -> AFM1(G1,V1) 更新 G，寫回 tokens
  -> ...
  -> Transformer block 11 -> AFM11 更新 G，寫回 tokens
  -> 第 12 層（b1 等價路徑） -> AFM12 -> 依原 S14 實作保留 norm 位置
  -> H = 最終 AFM 後的 G′（pre-BN, 768d；不再 G−V）
       |-- Intra-domain Loss(H), 0.1，訓練限定
       |-- GRL(H, λ=1) -> Linear(768,256) -> ReLU -> Linear(256,2)
       |                    -> CE(view label), 0.1，訓練限定
       '-- Cross-domain Mapper(H) -> F (768d, pre-BN)
                     |-- Inter-domain GCPA Loss(F), 0.1，訓練限定
                     '-- ReID 監督及 F 的 Plain cosine 檢索
  最終 V -> 原本 View CE ×0.1
```

- AFM 一共 12 次，與本機 S14/B4/B5 精確一致（包括每層 mask、乘減/殘差公式、是否共用參數、norm/寫回順序）。禁止把「12 層」變成只有前 11 層或僅末層 AFM；不可把 AFM 之外的原 ViSA 固定減法悄悄保留。對實際 forward hook/assert 記錄每層 G/V/Patch shape、AFM 次數、G 寫回、末層輸出來源。保留 V 的原更新與監督，不額外修改 V 的 AFM 行為。
- 第一階段只有 Intra Loss，**沒有 Intra Mapper、沒有 Z 空間、沒有獨立的第一段 forward**。域內 Loss 直接作用於 H。第二階段是一個原有 cross mapper，產生 F，對 F 施加跨域 GCPA。兩階段是特徵空間的監督位置，並非先訓練若干 epoch 再開第二階段；E0 起正常聯合訓練。
- Cross Mapper 必須擷取本機 B2/S19A（Loss→MLP）實際 mapper 類別、隱層/維度/activation、residual、正規化、初始化、bias、forward；與 B5 的 Cross Mapper 比對，差異明列。若 B2/S19A 身分不同，依實際 forward 而非名稱確認。不能臨時從 B5 的雙 Mapper 改成另一個未測架構。移除 SSM 後 H 直接來自 AFM，其他對齊實作不改。
- 兩個彼此獨立、從空開始的 Memory Bank：域內對 H、跨域對 F。沿用本機 B2/S19A 原公式、prototype/EMA、momentum、有效 PID/view 條件、update/read 順序、normalize、detach、reduction 及缺失正樣本行為；將所有數值及程式行號寫入 `resolved_method.json`。不得使用 E20 先提取全訓練集或 test 特徵預填，不跨實驗共享、不擅自每 epoch 清空；同 run resume 正確保存/恢復 bank 及 valid mask、計數。未 ready 時 loss 的零值需有統計與可解釋原因。
- ID CE、Triplet、BNNeck、正交或其它原有 loss 是否啟用、G/H/F 監督位置、權重、margin、reduction、scheduler 等需從本機 B2/S19A、S14 的真實 config 和 code 核實。以原對齊實作保留共通 H 的 ReID 監督（若存在）與 F 的監督（若存在），不新增隱性 G−V/Orthogonal loss，不將 M13 的 V CE=1.0 覆蓋 Pilot 的 0.1。若局部參考衝突，列出差異及 BLOCKED，而非自行決定。所有消融保留共通 ReID 訓練配方；若移除 F 時其必要 ReID head 改接 H，應明確記錄及避免重複監督同一特徵。
- GRL 的 forward 是 identity；backward 為 `-1.0 * grad`，分類器梯度方向正常；View-Adv CE 外部乘 0.1。不 detach H/V、不添加第二個 GRL、不採雙重反轉、不額外 warm-up/anneal GRL scale、不放大 classifier。輸入 H 不經 BN，GRL 不能接 V、F 或 Patch；View CE 0.1 保留、獨立於 adversarial CE。GRL 可能經共享 Backbone/AFM 影響 V，不能宣稱完全無梯度衝突。推論不執行 GRL、分類器、loss 或 bank。
- 最終正式 Proposed 特徵：pre-BN F 768 維；無 alignment 時 H 768 維。FP32 特徵 + L2 normalize + 官方 Plain cosine，禁止 concat/αQE/RR。統一評估 code/precision/protocol。原 baseline 的 native ViSA（post-BN G−V+Local 等實際 code 的原生特徵）維持其已完成的官方結果，不把它的 native 表默默改為 pre-BN。報告揭露特徵 tap 與維度差異；同新方法四組保持一致 pre-BN；若需要共同 tap 診斷，可對既有權重另存 pre/post-BN 對照，不覆寫原數據、不用 test 結果選 tap。

### 1.2 w/o AFM：使用者明確選擇恢復原始 ViSA 減法

不是 Identity G。完全關閉 AFM，在原 ViSA `local_feat=True` VAB 路徑中恢復前 11 個 block 內 `G <- G - V`；最後 `b1`（最後 Transformer + LN）保持原本 forward，**取最終 `G−V` 作 H**；不再額外於 b1 內插入一次 subtraction，避免重複減法。以實際原版 ViSA 的 source 和 hook 比對（如本機原版有不同路徑，必須明列並匹配官方 pinned code）。GRL、Intra Loss、Cross Mapper、Inter Loss 均仍接 H/F；其餘不變。正式名稱 `w/o AFM (fixed subtraction)`，屬替換式消融，不能聲稱證明 AFM 相對 Identity 的純貢獻。

### 1.3 Loss 路徑及模組狀態強制表

| 變體 | H | Intra Loss | Cross Mapper | Inter Loss | GRL | View CE | 檢索 |
|---|---|---|---|---|---|---|---|
| Full | AFM G′ | 0.1 on H | H→F | 0.1 on F | 0.1 on H | 0.1 on V | F |
| w/o AFM | 原 ViSA G−V | 0.1 on H | H→F | 0.1 on F | 0.1 on H | 0.1 on V | F |
| w/o GRL | AFM G′ | 0.1 on H | H→F | 0.1 on F | 無 | 0.1 on V | F |
| w/o Alignment | AFM G′ | 無 | 無 | 無 | 0.1 on H | 0.1 on V | H |
| Frozen Proposed | AFM G′ | 0.1 on H | H→F | 0.1 on F | 0.1 on H | 0.1 on V | F |
| Frozen ViSA PV8 | 原 ViSA | 原始 ViSA loss | 原版 | 原版 | 無 | 原版設定 | 原版 native |

所有對齊、GRL、AFM 的開關必須實際改變 forward/loss/optimizer，不允許只在 README 打勾、保留無作用 trainable module 或同時改其他變因。關閉 alignment 時兩個 bank、兩個 alignment loss、cross mapper 均不存在/不執行。

## 2. 正式矩陣：12 個邏輯任務、兩資料集各六組

模型編號依最後確認的規劃採 M14～M19（先確認未占用；若衝突則 BLOCKED 並列出衝突，不可悄悄覆寫）。實驗 ID 如下；先檢查 collision，使用新 ID，絕不重用原 `M06/M07/M09/M13` 的既有 run 或將舊結果寫進新 ID。Frozen ViSA 採新 ID（例如 `C-Z-VISA-E240` / `L-Z-VISA-E240`），沿用原 PV8 baseline 架構與已鎖定 Frozen 政策；舊 `C-Z-PV8` / `L-Z-PV8`（M07）不再是現行 README 的任務。僅在獨立 audit 證明歷史結果完全相容且使用者接受復用時，以 provenance link 參照原 run，不複製或改寫其原身份；CARGO 舊結果暫禁止復用。

| Model ID | 每資料集 | 實驗 ID | AFM | GRL | Intra | Cross | Frozen | AC |
|---|---|---|---|---|---|---|---|---|
| M14 | Full | `{C,L}-F-AFM-GRL-ALIGN` | Y | Y | Loss | MLP | N | ON |
| M15 | w/o AFM | `{C,L}-F-NOAFM` | Fixed subtraction | Y | Loss | MLP | N | ON |
| M16 | w/o GRL | `{C,L}-F-NOGRL` | Y | N | Loss | MLP | N | ON |
| M17 | w/o Alignment | `{C,L}-F-NOALIGN` | Y | Y | — | — | N | ON |
| M18 | Frozen ViSA PV8 | `{C,L}-Z-VISA-E240` | 原版 | N | 原版 | 原版 | Y | ON |
| M19 | Frozen Proposed | `{C,L}-Z-AFM-GRL-ALIGN` | Y | Y | Loss | MLP | Y | ON |

`{C,L}` 不是 literal ID；展開為 CARGO `C-`、LAGPeR `L-` 各六筆。所有新 model/experiment config、registry、claim、console、README、主表、Frozen audit、efficiency task 對應使用一致 ID。M18 原始架構及 native feature 以既有 PV8 為準；M19 與 M14 的方法完全相同，除凍結 encoder 及必要 deterministic mode 之外不可另改配方。

8 個正常消融 + 4 個 Frozen 邏輯任務 = 12。舊 Frozen ViSA 只有通過本次嚴格驗收且使用者接受復用才可作新控制組的證據，不代表一定新增 12 次訓練；CARGO 舊 Frozen PV8 已發現近零指標，先 BLOCKED_AUDIT。官方 JX8 復現及正常 ViSA PersonViT PV8 是另外兩類必要對照，各資料集各一組；優先復用已完成數據。新正式主表 16 個邏輯模型列（8/資料集），其餘既有模型照原狀保留並在歷史/原有比較表中顯示（M06/M07/M09 只留在 README 之外的歷史檔），不強制新訓練。不得將 LAGPeR top-2 JX 對照當唯一官方 top-3 復現；`L-R0-OFFICIAL` top-3 及 `L-R0` top-2 都保留原身份；PV8/Frozen PV8 保持既定 top-2，prompt/GCN/experts 不改。若 baseline 與新模型的訓練方法存在其他差異，揭露而非隱藏。

## 3. LR 與正式訓練鎖定

以下是 scheduler 前基準 LR；所有新增 trainable weight 和 bias 遵循同組基準 LR，沒有隱性 bias/heads factor 倍率；保留原 weight decay 規則。Frozen 與 normal 以相同 scheduler/warmup 設定比較，凍結參數不加入 optimizer，不能用 `lr=0` 代替真正凍結。

| 參數 | Proposed 正常 | Frozen Proposed | PV8 正常 | Frozen PV8 |
|---|---:|---:|---:|---:|
| Patch Embed / pretrained PosEmbed / CLS | 0.0016 | excluded | 0.0016 | excluded |
| ViT Attention/FFN/Norm / b1 | 0.0016 | excluded | 0.0016 | excluded |
| Sky/Ground View Tokens | 0.0016 | 0.0016 | 0.0016 | 0.0016 |
| AFM（每層） | **0.008** | **0.008** | — | — |
| GRL classifier | **0.008** | **0.008** | — | — |
| Cross Mapper | **0.008** | **0.008** | — | — |
| ReID/View Heads、BNNeck 可訓練部分 | 0.008 | 0.008 | 0.008 | 0.008 |
| ETGM/DLFM/Router/GCN/Local Heads | — | — | 0.008 | 0.008 |

- AFM LR 維持已驗收 B4/B5 的 0.008（不可降為 0.0016）。`VIEW_TOKEN_LR_FACTOR=0.2`，即使 Frozen encoder 的 factor=0 也不得讓 View Token 變 0；獨立規則。JX 官方原有 LR 政策保持，不回溯修改。
- 若 AFM 嵌入 `backbone.base.blocks.*` 或 `b1`，必須使用明確參數來源集合，override LR，禁止被舊 prefix 導致 0.0016 或 0。LR 分組與 Frozen 分組分離：View Token 是新增可訓練參數，但 LR 0.0016。
- 所有參數輸出完整 `name/shape/dtype/numel/origin/requires_grad/optimizer group/base LR/weight_decay/reason`，核對實際 optimizer 及 wrapper（ContiguousParams）映射，不只 YAML。既有 BN 固定 bias 等原本刻意不可訓練的參數仍按原規則，不能誤認為 Frozen encoder；明列例外。

| 設定 | CARGO | LAGPeR |
|---|---:|---:|
| Epoch | 120 | 120 |
| Physical batch | 256 | 128 |
| instances/PID | 4 | 8 |
| PID/batch | 64 | 16 |
| Steps/epoch | 200 | 318（本機已報；與正式 train manifest 核對） |
| Total steps | 24000 | 38160（依實測 318） |
| Resolution H×W | 256×128 | 256×128 |
| Stride | 12×12 | 12×10 |
| Patch grid | 21×10 | 21×12 |
| Warmup iters | 2000 | 2000 |
| Seed | 0 | 0 |
| Optimizer | SGD | SGD |
| Schedule | CosineAnnealingLR | CosineAnnealingLR |
| AMP | 開啟 | 開啟 |
| Activation Checkpointing（AC） | **強制 ON** | **強制 ON** |
| Accumulation | 1 | 1 |
| checkpoint period | 沿既有正式設定 2 epochs | 同左 |
| train | 完整官方 train | 完整官方 train |
| Test | 固定 E120 完成後才評估 | 同左 |

其餘正式 cfg（SGD momentum、weight decay、clip、warmup factor/method、eta min、sampler、augment、num_workers 等）沿 pinned dataset 原配方及既有正式入口，不因新增模組自行改動；輸出 resolved config diff。若兩資料集的正式設定或實際 LAGPeR steps 不一致，停止該 run，查核 manifest；禁止為配合數字任意截短、加長或改 sampler。num_workers 若硬體需設定，按原正式策略固定並記錄，不能偷偷變更 resume identity。B256/B128 GPU preflight 失敗即 BLOCKED，不自動降低 batch、resolution、precision 或調 loss。

### 3.1 Activation Checkpointing（AC）：本次使用者最終硬性規定

1. 全部 M14～M19、兩資料集共 12 組，resolved config 必須有 `activation_checkpointing: true` 與 `MODEL.BACKBONE.ACTIVATION_CHECKPOINTING=True`；所有新正式入口、smoke、resume 都繼承，不提供正式關閉選項。AMP 同時開啟，physical B256/B128、accumulation=1 不變。不允許 OOM 時靜默關 AC、降 batch、改精度或凍結更多參數；失敗保存證據並 BLOCKED。歷史 run 不追溯更改 AC 或身份。
2. 依既有 non-reentrant `torch.utils.checkpoint.checkpoint(..., use_reentrant=False, preserve_rng_state=True)` 實作。AC 開關必須實際傳入 backbone wrapper、base、第 12 層 b1 等執行路徑，涵蓋前 11 blocks 和最後 b1；AFM 的每層寫回必須在等價 forward 的位置執行。不可因 checkpoint 將 AFM 省略、執行兩次邏輯更新，或將 G/V/Patch detach。Frozen encoder 的 `eval()` 只控制 Dropout/DropPath 等 mode，不應讓訓練 AC 被 `block.training == False` 或 `b1.training == False` 靜默關閉；以外層訓練狀態、grad enabled、實際輸入梯度需求及 resolved AC policy 判斷。`model.eval()` 的純推論不啟用重算。對不需要任何 input/parameter gradient 的純 frozen 前綴，若確實沒有可重算圖，記錄原因及覆蓋率，不可藉此停用需要反傳的 blocks。
3. 不可直接把含 stateful BN、Memory Bank 更新、router 統計、隨機副作用的整段 meta forward 包進 checkpoint。重算區域必須是可安全重算的純 tensor 運算；保留 autocast 與 RNG 一致性。Bank 更新、計數及其他狀態變更在 logical step 執行一次，不能在 backward 重算時重複。若 AFM 或其他模組包含狀態 buffer，先從實作查明，將 stateful 部分留在安全區域；不得為 AC 擅改數學公式。
4. 實測 AC：每個新變體及兩資料集的 normal/Frozen 模式都要記錄 resolved config、實際 checkpoint wrapper call、block index、forward/recompute evidence（non-reentrant early-stop 可能使部分 hook 不重跑，不以每個 hook 必須兩次作判準）、grad enabled、mode、peak allocated/reserved VRAM、AMP scaler 與有效 optimizer updates。不能只在 YAML 打勾。Frozen 的早期 AFM/View Token 要由末端 ReID loss 穿過 Frozen blocks 實際取得有限非零梯度。檢查歷史 ViSA ETGM/Experts 等既有 AC 路徑不被破壞；不得新增不安全的 stateful checkpoint 範圍。
5. 在隔離小批次、固定相同 E0 權重/輸入/RNG、相同 mode 與 precision 下測 AC-on vs AC-off 的 H/F/各 loss、active trainable gradients、單步 parameter delta、Frozen hash、Bank 更新次數與 BN buffers。FP32 用明列合理 tolerance；AMP 使用獨立的 dtype-aware tolerance 與 unscaled gradients，不要求跨精度 bitwise 相等。用真實 full batch 再跑 AC+AMP 至少 5 次確認成功更新。AC-off 僅是測試對照，絕不可被寫進正式 config、run identity、正式訓練命令或發布結果。
6. 新增 `activation_checkpointing_audit.json`、`ac_parity.json`，每個 variant 記錄 AC 實際啟用證據與 parity、正式 smoke identity；resume 要驗證 AC 鎖與原 run 一致。把 AC 被關閉、Frozen eval 導致 checkpoint 路徑跳過、重算造成 bank 重複 update 等納入負向測試；任何一項失敗不得標 READY。效能任務維持 `eval()+inference_mode()`，不把訓練 AC 當成推論加速。

## 4. Frozen 嚴格規格（最高優先級）

### 4.1 目前已知 GitHub 實作與不足（靜態檢查，不是假定實驗失敗）

遠端 `8ab20edc539e8995f47949dbe46be1fe790a143c`：
- `visa_workspace/model.py` L12–15, L34–37, L58–63, L94–100：按 `backbone.base.patch_embed. / blocks. / norm. / backbone.b1.` 前綴與 CLS/pos token 精確名稱凍結，`train_frozen` 將 blocks/b1 等整個子樹 eval。對既有 PV8 合理，但新 AFM 若在子樹內會被誤凍結、誤設 eval；必須修正新架構邊界，不能把既有 PV8 已完成結果宣告錯誤。
- 同檔 L155–175：載入後只直接比較 `backbone.base.*` 權重，沒有直接將 `b1` copied tensors 與 PersonViT checkpoint 的最後 block/norm 一一核對；補做。原 Backbone `b1=deepcopy(base.blocks[-1],base.norm)`，不是獨立隨機初始化。
- `train.py` L161–185、L206–224、L284–289、L319–332：有整體 encoder hash、optimizer exclusion、checkpoint/resume hash 及 preflight finite step；未證明兩個 View Token/AFM/mapper/GRL 都收到各自非零梯度且有實際參數變化；AMP scale 未下降不能替代逐參數更新證據。現有測試 `tests/test_workspace.py` L768–792 是 CPU build/optimizer/scheduler 驗證、未傳真實預訓練權重給 build；不等同真實 GPU train step。
- `fastreid/utils/params.py` ContiguousParams 會將 trainable `.grad` 預設指向 zero buffer，不能用 `grad is not None` 判定 trainable 有取得梯度；須核對 autograd hook/非零 norm 及實際 delta。Optimizer 使用 flattened buffer，不能只比 Python object id，還需映射 slice/共享 storage 與 optimizer state。既有 wrapper 的凍結排除機制保留。
- `base.pos_drop` 不在原 `train_frozen` 的子樹清單；已檢查 LAGPeR Frozen PV8 resolved DROP_RATIO=0、ATT_DROP_RATE=0、DROP_PATH_RATIO=0.1，blocks eval 關閉 stochastic depth，故目前不能據此判定舊 run 有錯；新規格仍要驗證 mode 與隨機行為，明確處理 pos dropout。
- LAGPeR 已完成 `L-Z-PV8/21ddc99fe387469497eece8975de6da3`：`frozen_parameters.json` 164 tensors（CLS `[1,1,768]`、b1 14、無 view token）；SHA `68dbdbe32120610fdfb7678d4d8f2bf563b619cd34ef7f2989801fdc56e653f0`，excluded=true；optimizer 兩個 view token LR .0016，其餘 .008，無 encoder names。這是既有證據，不是最終 checkpoint 逐 tensor 驗證。

### 4.2 凍結的正確定義

Frozen **僅凍結所有實際來自 PersonViT E240 encoder 的參數，以及其複製/轉換版本**，整個 E0→E120 一直不更新，禁止 staged unfreeze。

| 必須固定 | 必須可訓練（存在時） |
|---|---|
| patch_embed 所有原 encoder weight/bias/norm | Sky/Ground View Token（兩者均可學，0.0016） |
| CLS 初始 `nn.Parameter`（原 Teacher 完全相同） | AFM 各層新增 mask/網路參數（0.008） |
| 完整轉換後 `pos_embed`（CLS 位置、複製的 View 位置、插值 patch 位置） | GRL classifier 全部參數（0.008） |
| 12 個 ViT blocks 的預訓練 attention、QKV/proj、FFN、LN、bias 等 | Cross Mapper（0.008） |
| base.norm 及 b1 複製的第 12 block + norm，包括可能未走 forward 的原 base 最後 block/norm | ID/View heads、BNNeck 可學部分（0.008） |
| 任何其他從同一 checkpoint 載入/複製的 encoder tensor | 原 ViSA PV8 的 ETGM、DLFM、Router、GCN、prompt、image_pe、out_token、Local Head（0.008；須確認非預訓練） |

- 不允許凍結 `backbone` 整體、不允許把 View Token/AFM 加入 encoder frozen 清單。原 CLS 參數凍結不代表 G feature 凍結；G 仍依影像、View Token 和 AFM 動態變化。不得以 CLS 是否需要學習為理由讓一個 Frozen 組的預訓練 CLS 解凍。
- PersonViT 原始來源：LUPerson self-supervised Teacher E240（依原本來源/revision/hash）；保留原 `convert_personvit.py` 轉換策略。兩資料集分別轉換 grid；原 Teacher CLS tensor 必須與 converted `cls_token` 完全一致；兩個 View Tokens 不可從 checkpoint 無意載入；`pos_embed` 用 CLS 位置複製到新 view slot，再插值 patch grid。兩 Frozen 組用同一資料集的同一 converted weight hash、共通 encoder tensors bitwise equal、共通 task token 初值一致。禁止 silent fallback、missing key 默默用隨機值、CARGO grid 檔誤用到 LAGPeR。

### 4.3 實作：精確來源清單而非模組前綴

1. 在 model build 時建立 `parameter_origin_manifest.json`：實際 loaded keys、轉換規則、b1 對應來源 key、原始/轉換 SHA、model full parameter name、shape、dtype、numel、E0 byte SHA、是否執行的路徑、來源分類（pretrained/direct, pretrained/transformed, pretrained/copied, new/task, permanently fixed task）。使用模型建構階段的明確參數映射，不能依最終是否有梯度推測來源。
2. 先載入 Teacher 權重並驗證完整 encoder coverage；將 `base.blocks[11]` / `base.norm` 與 `b1` 的相應子模組逐 tensor 比對，若重構成其他等價路徑要提供一對一 mapping。比較轉換後 tensor 的 shape/dtype/bytes 與 model tensor。缺失、重複、來源不明、意外權重或非預期 mismatch 一律 BLOCKED；新增 AFM 不能要求出現在 Teacher checkpoint 中。原載入 `strict=False` 不視為驗收通過。
3. 從 manifest 產生 exact parameter name / object identity whitelist `frozen_encoder_names`。所有從預訓練載入、複製或轉換的參數與別名都覆蓋；trainable task allowlist 單列。兩集合 disjoint，完整覆蓋預期，處理共享 storage/alias：不得有 frozen tensor 與可更新 optimizer buffer 共享資料。新方法 AFM 若嵌套於 `blocks` 或 `b1` 仍屬 task，不被 prefix 影響。保存 normal 和 frozen 的對照完整清單，核對同源 encoder 對應一致。
4. 在 optimizer 建構前執行 `p.requires_grad_(False)`、`p.grad=None`；不把 frozen 參數加入任何 optimizer group/flattened buffer/state。其他新 task 參數依原 trainable 政策開啟；永久固定 BN bias 等原例外明列。不能只設 `FREEZE_ITERS`、`PRETRAINED_LR_FACTOR=0` 或 optimizer lr=0 作為凍結。禁止任意把全 model requires_grad=True 覆蓋 whitelist。
5. Frozen encoder 的 stochastic modules 固定 eval（DropPath/Dropout 等），新增 AFM/heads 保持 train；不能簡單 `.eval()` 整個含 AFM 的 block 後忘記恢復 task module。可使用精確 encoder module mode 管理、把 AFM 放在獨立註冊的 task 子樹或在 parent eval 後明確 restore task train mode；不改 AFM forward 運算位置。`model.train(True)`、train loop、resume、eval→train 切換後再 assert 每個指定模組 mode；推論時所有模組 eval。凍結參數/狀態 buffers 亦需不變，原 task BN buffers 可以更新。兩 Frozen 組使用相同 deterministic encoder policy，非 frozen 模式沿正常 training mode。
6. **禁止在 frozen Transformer forward 使用 `torch.no_grad()` / `inference_mode()` / `detach()` / `.data` 截斷 autograd。** Frozen params 的 `requires_grad=False` 不阻斷 input gradient。需要梯度從最後層穿過 frozen blocks 傳給較前層 AFM 和 View Tokens。Activation checkpointing 必須保留 autograd，使用既有 non-reentrant 模式；保留 autocast、forward hooks 及 RNG 策略，不在 checkpoint recomputation 中重複更新 bank/計數。
7. `hash_parameters` 現有 aggregate hash 保留，另加每 tensor hash（名稱、shape、dtype、canonical contiguous bytes）和 checkpoint 對照；涵蓋 E0（load 後、optimizer build 前後）、每個 save、resume restore、E120/最終載入。若存在凍結 encoder buffers，同樣驗證；不能只對 checkpoint 檔 hash（整檔會變）。發現一個 frozen tensor 變化、optimizer overlap、非 None grad 就 BLOCKED，保存 mismatch names/max_abs_delta/hash，不覆寫完成的 checkpoint。

參考伪碼（需配合實際 model 介面，不能直接假設變數存在）：

```python
origin = build_verified_origin_manifest(model, teacher_state, converted_state)
frozen = {r.name for r in origin if r.origin.startswith('pretrained/')}
task = {r.name for r in origin if r.origin == 'new/task'}
assert frozen and not (frozen & task)
for name, p in model.named_parameters():
    if name in frozen:
        p.requires_grad_(False)
        p.grad = None
# task trainability 依原模組政策（不覆蓋原永久固定 BN bias）
apply_explicit_mode_policy(model, frozen, task)
optimizer, wrapper = build_optimizer_with_exact_lr_policy(model, origin)
assert_no_frozen_optimizer_storage_overlap(model, optimizer, wrapper, frozen)
assert_task_lr_and_mode(model, optimizer, wrapper, origin)
```

### 4.4 Agent 必做測試矩陣（未通過不允許 E120）

必須提供真實執行 log / JSON。小型 CPU tests 是必要但非充分；真實 E240、GPU、兩資料集實際 physical batch 及正式入口 smoke 同樣必要。所有測試僅使用 train，禁止取 official test。煙霧 run 放隔離目錄、用獨立 seed/狀態，絕不可成為正式 E0 checkpoint。

| ID | 測試 | PASS 條件 |
|---|---|---|
| F01 | 真實權重/轉換映射 | 原始 Teacher SHA、converted SHA、完整 load audit；CLS、pos、patch、12 blocks、norm/b1 逐 tensor 比對無 mismatch；兩 Frozen 組對應 encoder hash 相同；兩資料集 grid 正確 |
| F02 | Frozen/Trainable 清單 | 凍結參數來源完整；兩個 View Token、所有活躍 AFM、GRL、Cross Mapper、heads 不在 frozen；兩個 Frozen 組邊界一致；正常版相同 encoder 可學 |
| F03 | Optimizer 真實分組 | exact names + storage ranges；frozen 完全排除；View Tokens .0016；AFM/GRL/Mapper/heads .008；正常 encoder .0016；未出現重複、錯 LR 或漏掉 trainable 參數；scheduler init 前/後與 warmup 實際 LR 同列 |
| F04 | Mode/隨機性 | Frozen encoder eval、task train（含 nested AFM）；`train()→eval()→train()`、resume、AMP/AC 狀態均正確；同固定 input/task state、關閉 task 隨機性時 frozen 運算可重現；不要求整個含 task dropout 的訓練輸出固定 |
| F05 | View Token 梯度 | 使用混合 A/G 真實 train batch；兩者均有有限、非零梯度及累計實際 delta；記錄 unscaled grad norm；不可只用 grad!=None；若某 step 無該域不要求該 step 更新 |
| F06 | AFM 梯度穿越 Frozen blocks | 所有 12 層 AFM 各自 hook 證實執行；末端 ReID loss（隔離其他 loss）反傳到早期 AFM 及 View Token，非零有限梯度；多步 optimizer 後各活躍 AFM 模組有非零 delta；不可靠 weight decay 變動冒充梯度 |
| F07 | GRL 符號測試 | 同一 H、同一 classifier、同一 CE，對比 GRL off/on 的 input gradient：`grad_adv=-grad_plain`（λ=1、依 dtype tolerance）；classifier gradient 相同且有限、非零；CE ×0.1 恰好一次；正常 train 中 classifier 有更新；關閉時無 loss/module 執行 |
| F08 | Alignment / bank | H Intra、F Inter、獨立 empty bank；具 A/G 同 PID 的 train batch 後有效 bank 增長、兩 loss 可產生有限有效梯度；不錯接 Z/F/H；bank 不共享、不重複 update；Mapper 有實際 delta；noalign 無 bank/Mapper/loss |
| F09 | AFM / w/o AFM dataflow | Full 12 次 AFM、無額外 G−V；w/o AFM 恢復原前 11 層減法 + 原 b1 + 最終 G−V，GRL/Alignment 接同 H；匹配 reference hook；輸出 F/H `[B,768]`；其他開關不暗改 |
| F10 | 冷啟動 E0 與 frozen hash | smoke 前、每次 backward/step 後、save/load 後 encoder grad=None、bitwise/hash 不變；View Token 等 task delta 非零；normal 對照 encoder 有有限梯度及更新；不要把 inactive copied base block 無梯度視作 normal fail，須明列未走 forward 的原 duplicate |
| F11 | AMP、AC、真實 batch | 兩資料集所有 12 邏輯任務實際入口 smoke（可復用既有 baseline 的相容證據但新驗收須補做）；完整 B256/B128，不 OOM、不改精度、至少 5 次成功 optimizer update（必要時多跑 train batches 使兩域及 bank ready）；記錄 loss、actual step、scaler、grad/delta、GPU/VRAM，不能用 scaler 未降單獨判定更新 |
| F12 | Resume 與狀態隔離 | 隔離 smoke checkpoint restore；frozen hash、optimizer groups、scheduler、scaler、bank、seed、sampler、train mode 一致；禁止跨實驗 resume；正式 E0 不載入 smoke state；必要時測 AC recomputation 不重複 bank 更新 |
| F13 | 推論路徑 | `model.eval()` 無 GRL、bank、loss、train-only classifier；新 Proposed 輸出 pre-BN F/H；native baseline 不改；official evaluator protocol 保持。使用 train-derived 小樣本 sanity，非官方 test |
| F14 | Negative tests | 故意將 AFM 放進 frozen prefix/錯 LR、凍結 View Token、detach、漏 b1、缺 CLS、凍結參數加入 optimizer、修改 frozen tensor、兩 bank alias 等，測試應確實失敗；不在正式模型/歷史 checkpoint 上注入錯誤 |

非零梯度必須區分 module-level 與 tensor-level：對真正活躍模組證明至少有必要參數非零及更新，個別 tensor 無梯度需列原因；不要求所有 bias 在每一步非零。用 FP32 / unscaled gradient 驗證、autograd hook 或隔離 backward，避免 AMP 下溢與 ContiguousParams zero buffer 假陽性。若 gradient 證據異常先查，不以任意調權重掩蓋；若真實模型規格導致某參數必然 idle，記錄並排除或依原版保留，不偽造梯度。

### 4.4.1 AC 專項 Gate F16（全部新任務）

F16 必須依 §3.1 完成，包含每種變體的實際 AC 呼叫與安全重算證據、隔離 AC-on/off parity、Frozen gradient passage、bank/BN 無重複狀態更新、full-batch AMP+AC 有效 optimizer step、resume 鎖定、負向攔截測試。F16 與 F11 互補：F11 驗證真實訓練能跑，F16 驗證 AC 不是名義開啟而實際被跳過。保存原始 log/JSON，缺環境或權重則 BLOCKED；不可代以 PASS。F15 是舊 Frozen 異常調查，F16 是全部新任務的 AC 專項驗收。

### 4.5 既有 Frozen PV8 成果的非破壞性核查

- 核對 `L-Z-PV8` 已保存 run/weights/manifest、checkpoint bytes、E0 冻結清單/aggregate hash、最終 checkpoint 每個 frozen tensor 對 converted Teacher/b1 對應值、View Token 與 task modules 初末差異（有 E0 值/可重建同源初始化才比較）、optimizer groups、版本與 LR、protocol、seed。核查 CARGO `C-Z-PV8` 已完成但異常的 run（詳見 §4.6）。若缺本機/遠端權重，先報未核實，不能聲稱已完整通過。
- 舊 run 無逐步梯度證據，不可事後聲稱舊 run 所有步都符合新測試；可依實際 checkpoint 不變及同 code smoke 補充證據並標明「新 smoke 與歷史 run 的區別」。若原 Frozen boundary、LR、E0、E120、結果一致且證據足夠，保留原 run 並復用；不合格時原資料保持原樣，新增 audit note/新 ID 或 revision 待使用者執行，不改舊結果、不自動重跑。
- 若兩 Frozen 比較的預訓練權重或共同初始化不一致，不能報同條件結論；標 BLOCKED，列出所需修正。不能把較低的 Frozen 表現本身當成凍結 bug 證據。

### 4.6 CARGO Frozen PV8 近零結果：強制異常調查，不可跳過

已直接查證遠端 main `8ab20edc539e8995f47949dbe46be1fe790a143c` 的 README/registry 及尚未合併的 PR #33（head `5bb88eec64929e6e06fed16e4dec03d2e08c0ab0`）。main 的 CARGO Frozen PV8 欄位為缺值，不是數值 0；PR 的 raw Plain JSON 則是真的 Rank-1 四個協定均 0，mAP 近零。PR 在查詢當下 open/unmerged。歷史 run `867ff53a0dc24c11926d2a793679628e`、training commit `f92e208a2cab45f1d7892d07bc08cfdd33b055ab`、E120 checkpoint SHA `d656d31ebd1b290b94a28691b5e3417dc3762d8d9dc5bb420b56b8f1ca59f265`。原始 120 筆 epoch log，E1 loss 52.5490335910，E120 loss 16.7727844359，總 24000 steps。有效 query 及 gallery 數與既有 CARGO protocol 一致。

| Protocol | R1 (%) | mAP (%) | valid queries | gallery |
|---|---:|---:|---:|---:|
| ALL | 0 | 0.0993015995 | 312 | 50712 |
| AG | 0 | 0.0376722515 | 94 | 32268 |
| GG | 0 | 0.2011932290 | 112 | 32268 |
| AA | 0 | 0.1493903915 | 40 | 18444 |

PR frozen manifest 164 tensors（含 b1 14、CLS，無 View Token），optimizer 紀錄兩個 View Tokens LR 0.0016、其餘 trainable 0.008，未見凍結參數列入；這僅支持配置/清單，不證明實際 forward/gradient/weight update 正常。歷史 LAGPeR Frozen PV8 AG/GA/GAG 19.69796/12.93268、15.79120/14.98144、5.38411/4.52723（R1/mAP），也應核查，但不可僅以低分判定 bug。

**新增 Gate F15：Frozen PV8 near-zero root-cause audit（優先於正式 GPU 訓練）**。不合併 PR、不改寫原數字、不因異常自動重訓 E120；保留原始 run、code、log、checkpoint、eval cache、provenance。若缺原權重、資料、環境或權限，明確 BLOCKED。以下必須依序做，記錄可重現命令與原始證據：

1. 固定歷史 commit、checkpoint/converted PersonViT SHA、resolved config、官方 split/evaluator SHA，檢查同一 checkpoint 是否被完整 strict load（含 BN running_mean/var、b1、CLS/pos、View Tokens、ETGM/DLFM/heads）；比對 on-disk E120、載入後 model tensor、frozen E0 hash；若公開 checkpoint 是另格式，驗證轉換 mapping 與來源。不可由另一權重重算後冒稱歷史復現。
2. 同一 E120 權重用獨立命名 cache 重跑原生 Plain（不覆寫原始 eval）；核對 query/gallery path→feature row、PID、camera/view ID、距離方向、有效 query、self/same-camera 排除、FP32、cache identity；用可手算合成資料驗證 evaluator，並以已知正常 CARGO PV8/official baseline 同環境測試。若正常對照亦近零，優先查 evaluator/preprocess/checkpoint loader；不能先改 model。
3. 對固定小型、具兩視角與多 PID 的 train-derived held 批次及固定正式診斷輸入，逐層 hook G/V、前 11 層減法、b1、G−V、local、concat、pre/post-BN；檢查 finite、zero norm 比例、逐維標準差、跨圖/跨 PID 特徵變異、有效 rank、平均 cosine、重複向量比例、同/異 PID 距離、view 切分、BN running stats（非有限/零 variance/異常 magnitude），區分某條分支崩潰與整體崩潰。獨立診斷原生 concat / INV / Local / pre/post-BN，維持原生主結果，不因 test 分數改 tap 或調參。
4. 用歷史訓練 code 與新 Frozen policy 分別建立隔離 E0 smoke，實際 PersonViT、B256、AMP+AC；比較 frozen exact manifest、原始/載入/step 後權重 hash，檢查 Sky/Ground View Token、expert/router、DLFM/heads 真實非零梯度和 tensor delta；對照 FP32/AMP、AC on/off 的同 seed 小批梯度（僅診斷，不改正式設定）。特別驗證 ContiguousParams 原始/flatten buffer alias、真實 optimizer step（排除 scaler skipped step、weight decay 假更新）、loss 分項、triplet 有效正負 pair、ID classifier 訓練準確率、view CE；用小型固定 train batch 的短時 overfit 診斷梯度/標籤問題，不以此代替正式訓練。凍結 CLS 不等於凍結 G activation；不得擅自解凍 CLS 作為修復。
5. CARGO/LAGPeR Frozen 逐項比較 code、初始化 tensor、資料轉換（21×10 vs 21×12）、sampler、batch、stride、BN、scheduler、loss、eval tap、輸出維度及梯度。報告確定的差異與尚未證實假說；不因兩資料集分數不同就斷言某個因子是原因。
6. 輸出 `frozen_pv8_anomaly_audit.md/json`、`checkpoint_load_audit.json`、`feature_health.json`、`evaluator_regression.json`、`frozen_smoke_comparison.json`，分開原歷史數據/重現診斷/修正版。若找到實際 bug，最小修正且附負向回歸測試；若原生結果重現且所有正確性檢查通過，允許結論「在此 frozen setting 表現極差」，不得為提高結果擅自解凍權重或更換超參數。若未能釐清，狀態 `BLOCKED_AUDIT`；新 Frozen pair 不能宣稱已驗收。正式 E120 仍由使用者執行，舊結果永久保留。

來源：
- https://github.com/david2003-bite-10-23/CV_FINAL/pull/33
- https://github.com/david2003-bite-10-23/CV_FINAL/blob/5bb88eec64929e6e06fed16e4dec03d2e08c0ab0/results/runs/C-Z-PV8/867ff53a0dc24c11926d2a793679628e/plain.json
- https://github.com/david2003-bite-10-23/CV_FINAL/blob/5bb88eec64929e6e06fed16e4dec03d2e08c0ab0/results/runs/C-Z-PV8/867ff53a0dc24c11926d2a793679628e/train.jsonl
- https://github.com/david2003-bite-10-23/CV_FINAL/blob/5bb88eec64929e6e06fed16e4dec03d2e08c0ab0/results/runs/C-Z-PV8/867ff53a0dc24c11926d2a793679628e/frozen_parameters.json
- https://github.com/david2003-bite-10-23/CV_FINAL/blob/5bb88eec64929e6e06fed16e4dec03d2e08c0ab0/results/runs/C-Z-PV8/867ff53a0dc24c11926d2a793679628e/optimizer_groups.json

## 5. 任務、README、Registry、報告遷移

- 建立單一 canonical 新規格，更新 `visa_workspace/spec.py`, `model.py`, `train.py`, `evaluation.py`, `results.py`, `render.py`, `registry/`、`experiments/` wrappers、console、validation/checklist 等實際依賴。先搜尋所有 `METHODS`, `required_checks`, `UNCLAIMABLE`, `MASTER_LAGPER_RETRIEVAL`, `SPEC_SHA`, frozen/efficiency keys 等引用。不可僅改 README 造成入口仍跑 αQE/RR。新增方法的 required checks 只要求 plain/必要 diagnostics/可重現/權重及獨立 canonical efficiency 等，不要求後處理。既有 run identity/spec hash/舊 reports 必須保持原樣；以版本化 schema/legacy loader 支援歷史。
- 正式矩陣與任務分配拆分：CARGO 正常 4、LAGPeR 正常 4、Frozen 4（含可復用 baseline）、獨立效能集中任務、診斷與報告。顯示已完成、待做、BLOCKED、復用、historical、superseded 的真實狀態；不改其他已完成實驗；不重新分配別人已 claim 的 lease。變更需列明 old→new 任務 ID，所有被停止的額外 retrieval 任務只取消 active entry，保留 artifact/原紀錄；不得 `git rm` 歷史資料或清理 `.local`。
- `README` 正式主軸改為 AFM/GRL/Loss→MLP 與消融/Frozen，移除額外 retrieval/postproc 入口與正式展示；保留非指定的原資訊及已完成資料的歷史入口。原 `MASTER_RESULTS.csv` 等歷史表不直接覆寫為只有 Plain；可生成 `FINAL_PLAIN_RESULTS` / 新版 `FINAL_ABLATIONS` / `FINAL_FROZEN` / `FINAL_EFFICIENCY`，用 filter view 建立主表。現有已完成 E6/E7/M13/PV4 及其他歷史數據可在原表/附錄留存，正式新架構主表不混入 postproc。不要將 M13 matched gallery 當 main results。
- 官方 CARGO ALL/AG/GG/AA、LAGPeR AG/GA/GAG 全部 Rank-1/mAP，原始完整官方 gallery、camera exclusion 與有效 query 計數，禁止用 VDT 雙向替換 CARGO 官方 AG。Test 只在固定 E120 後執行；禁止 test 選 checkpoint、hyperparam、tap 或方法。單 seed 如實披露，不聲稱統計顯著。
- 課程要求：自行復現 official ViSA、至少一項改進、controlled same initialization baseline、同 pretrained weight 的 frozen comparison、關鍵 ablation、Params/GFLOPs/Latency、成功及失敗檢索圖、預訓練來源/資料與可能重疊限制、可重現性。來源依舊 `docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md` 課程條款及原課程 PDF；不把本組決策（120E 等）冒充教師要求。

### 5.1 README 改為簡報敘事順序（使用者補訂，優先於舊 README 版型）

認領/任務進度獨立集中於 README 頂部或一個專用區塊；其餘內容不以模型 ID 或訓練任務排序，而以實際簡報報告順序排列。先讀現有簡報/報告大綱；若沒有可核實的現行簡報，使用以下定案順序並記錄為本次採用的預設。其他未指定的已完成數據保留，不因重新編排刪掉或改數值。每個研究結論指向原始證據，不以示意數據填表。

1. 題目、研究問題、課程目標（Year + Venue）。
2. 原始 ViSA：VAB、ETGM、DLFM 的資料流與問題；官方 paper/code 差異。
3. 資料集、官方 protocol、PersonViT 初始化與受控 baseline；原版 ViSA 復現與 PersonViT baseline 數據。
4. 前期分析與研究動機：ETGM expert 使用率、容量、patch/random selection、global/local/patch 冗餘、G/V/G−V，保留已完成且未被排除的數據及來源。
5. Proposed：AFM（12 層）、GRL on H、Loss(H)→cross MLP→Loss(F)；方法圖、公式、各模組作用。
6. 訓練設定及固定 LR/weights、protocol。
7. Main results：CARGO、LAGPeR Plain。
8. 三模組消融（Full / w/o AFM 恢復原固定減法 / w/o GRL / w/o Alignment）。
9. Frozen 比較（只顯示新正式 Frozen ViSA 與 Frozen Proposed 名稱/ID；缺證據為 — / BLOCKED，不能填假數值）。
10. 機制診斷與成功/失敗 Plain 檢索圖；不展示額外 retrieval/postprocessing。
11. **獨立 Efficiency Table**（CARGO/LAGPeR；集中式單機任務），最後結論、限制及可重現性。

**M06/M07/M09 及其 C/L 對應舊 ID 一律不得出現在新 README**：包括認領、checklist、表格、diff 表、訓練進度、架構圖 alt text、圖例、說明、連結、命令、舊 Frozen 結果、生成器預設以及摘要。現有歷史原檔不修改，README 不另外列被排除模型的歷史連結；使用獨立內部 audit/歷史索引保留可追溯性。舊 M06/M09 停用、M07 active 展示退出；若有 lease 先與原 owner 協調，不破壞正在執行的流程；新 Frozen control 仍必做，不能用刪掉 M07 當成取消老師 Frozen 要求。新增 ID 與原 artifact 不混同。README generator regression：渲染後檢查禁用字串及舊 ID 完全不出現，認領區只保留有效任務，驗證新方法各章順序、兩資料集各四組消融與 Frozen pair、獨立效率表、既有非排除數據未遺失；歷史檔 hash 前後一致。不得只手改 README 而讓下一次 generator 把舊項目重新帶回。

### 5.2 GitHub 修改範圍與交付矩陣（Agent 必須逐項檢查）

| ID | 路徑/子系統 | 修改要求 |
|---|---|---|
| G01 | `visa_workspace/spec.py` | M14～M19 兩資料集矩陣，AC/AMP/Plain 強制，保留 legacy 規格 |
| G02 | `visa_workspace/model.py` | 新模型建構、實際預訓練來源與 Frozen whitelist、mode 管理 |
| G03 | Backbone | AFM ×12 / 官方固定減法切換、AC non-reentrant 實際生效 |
| G04 | Meta Architecture | GRL on H、Loss→單 Cross Mapper、精確監督、bank 與推論 tap |
| G05 | `fastreid/solver/build.py` | LR 依來源/明確模組分組、View Token 獨立、ContiguousParams 驗收 |
| G06 | `visa_workspace/train.py` | Frozen hash、真實梯度/step、AC/AMP、checkpoint/bank resume |
| G07 | `visa_workspace/evaluation.py` | 新模型原生 Plain、保留官方 baseline 原生路徑及歷史 evaluator |
| G08 | `experiments/` | 12 組新入口與 config，無 ID collision，不啟動 E120 |
| G09 | `registry/` / console | 認領/狀態、歷史隔離、退出 M06/M07/M09、停止額外 retrieval |
| G10 | `tests/` | F01～F16、舊版回歸、AC 負向測試、README 禁用模型 ID |
| G11 | `visa_workspace/render.py` | 報告敘事順序、README 完整排除、資料證據不變 |
| G12 | Retrieval 額外工作流 | 停止新任務及正式報告引用，保存歷史 |
| G13 | `visa_workspace/benchmarking.py` 等 | 獨立單機 Efficiency 任務及可比性驗收 |
| G14 | `report/` | 正式新表/圖、診斷及成功失敗案例，歷史檔不可覆寫 |
| G15 | `docs/specs/` 與 identity/version locks | 版本化 migration、舊 artifact/identity/readability 保護 |

上列是需查核範圍，不代表必須修改每一檔案。採最小必要 diff；輸出 G01～G15 的 modified/unchanged/BLOCKED 狀態與理由。保留 M00、M01、M02、M03、M04、M05、M10、M11、M12、M13 的原身份、原結果、原程式/設定及未指定資料；不得重排其任務狀態或重跑。舊 M06/M07/M09 所有 README 展示取消，不刪 code/metrics；不混用新 M18/M19 與原 run ID。新 README 認領區以外以研究脈絡排列，主結果、消融、Frozen、效率各有獨立表，前期 Pilot 及已有非排除資料依適合章節呈現。舊模型需要以新 efficiency 任務測量時，不意味重新訓練。

## 6. 獨立 Efficiency Benchmark（單組員、單機、單任務）

必須保留。新建/延續獨立 project task `EFFICIENCY-CANONICAL`，不用再依附各訓練者本機、也不必等待其他模型訓練機器提供可比 latency。復用現有 `visa_workspace/benchmarking.py`、`registry/benchmark_hardware.json`、`registry/project_checks/shared_efficiency.json` 等集中機制；先核對 hardware lock，使用者/組員指定唯一 benchmark 機器及 owner，未指定即待分配，不自動更改已核准硬體。不是 12 組的第 13 個訓練模型；是獨立測量任務。可先處理已完成且證據足夠的 models，待新權重交付再補；不需重訓。

CARGO、LAGPeR 分表，正式必做模型全部列入（JX 官方、PV8、4 新消融、2 Frozen）；其他原已完成模型效能列保持，不刪舊表。必報：Total Params、GFLOPs、Inference Latency；加 Trainable Params、Inference-active Params、Throughput、Peak VRAM。按實際 forward 分開 total registered / trainable / inference-active，說明 Frozen 只改 trainability，GRL head 為 training-only，不能把總 params 和 inference params 混用。ETGM dynamic routing FLOPs 用實際代表性 A/G 輸入，記錄 unsupported ops、FLOP convention（MAC×1 或 ×2，全表一致）、batch/解析度/stride/dtype；不因工具漏算就報 0。固定數值不等同證明真實 latency 完全相同。

建議且已採用前次決策：同一台 GPU/CPU/driver/PyTorch/CUDA、FP32、`eval()+inference_mode()`、GPU resident input、B1 latency、B64 throughput、100 warmup、500 measured iterations、5 rounds、CUDA events + synchronization；記錄 mean/median/p95/SD、每輪與原始 sample、GPU 溫度/clock/背景負載；不計讀圖、H2D、後處理、gallery 搜尋，計入實際 embedding forward 與必要 norm；相同 input seed、A/G 比例、shape、版本、算子政策。B64 OOM 不自動換較小 batch 並混表，標 N/A 或所有模型以新統一規格另表。保留原 hardware lock/已核可一致的 measurement；若以前測量規格不同，新表獨立，不覆寫歷史 latency。禁止混用不同機器結果。所有 config/checkpoint SHA、canonical measurement identity、原始 log 存檔。成功/失敗 retrieval visualization 是 accuracy 報告任務，不是 αQE/RR，也不計 latency。

## 7. 最低必要機制分析及報告補齊（不新增完整訓練隊列）

先查現有資料並復用；額外分析使用既有 checkpoint、train-derived held（研究性結果），正式 test 上只能對固定模型做預先定義的最終展示/分析，不用結果反向選模。未有資料標 pending；不得擅自加 E120 sweep。

| 診斷 | 需要的證據 | 目的 |
|---|---|---|
| 原 ViSA 全局/局部 | G、V、G−V、Local、Concat 的 R1/mAP，明確 pre/post-BN tap；相同 query/gallery | 解釋移除 ETGM/DLFM 的動機；不能僅以 INV>Local 就宣稱冗餘 |
| Global/Local/Patch 冗餘 | G−V vs local 的 linear CKA、distance/rank correlation、top-k overlap、per-query AP/R1 成敗交集與互補；patch pooled/選中 patch 可作另列 | 檢查不同座標空間資訊是否重複；CKA 不等於互補或因果 |
| ETGM 使用率 | shared/sky/ground 分開、實際 top-k frequency、router probability、entropy、active experts、view/PID 分布及計數 | 既有證據優先；不均衡不等於無效 |
| Random Patch | 若實際 baseline/既有 E6 確實有 patch selection，比較 learned vs random 相同 K/其餘流程、多固定 seed、paired query/gallery；若原版沒有該 selector 明確標 N/A | 避免將不適用的 patch 選擇機制強加在原 ViSA；只做現有權重診斷，不擅自重訓 |
| AFM | 12 層 mask 分布、G 修正幅度/角度、A/G 分別統計；Full vs w/o AFM | 證明自適應與固定減法的差異 |
| GRL | Full vs w/o GRL，在同一 held split 對 H 做獨立 view probe（train fit, held evaluation, balanced acc）；V probe 與身份 metrics 作對照 | 不把對抗頭自身低準確率或 t-SNE 當解耦證據 |
| Alignment | H/F、Full/noalign 的域內同 PID、跨域同 PID、不同 PID distance/variance，bank coverage | 確認對齊及無 collapse；Loss→MLP 第一階段沒有獨立 Z，不能畫成有三個 forward embedding |
| 必做 visualization | 固定選擇規則，成功/失敗 query top-k、PID/view、rank、正負匹配；每資料集 | 課程必做，不使用額外後處理 |

報告主線：Introduction / Original ViSA & source differences / Preliminary evidence / Proposed method AFM+GRL+Alignment / training protocol & pretrained source / main results / ablation / frozen verification / efficiency / mechanisms / success-failure visualization / limitations。方法、資料集引用 Year + Venue 與可核實來源。三模組消融支持條件式貢獻，不宣稱完全隔離所有交互作用。Parts/SSM/M13 歷史結論如需引用標為 exploratory，不宣稱已證明可刪除所有 local feature；不放額外 retrieval/postprocessing 結果到正式報告。

## 8. 交付順序與驗收產物

### Phase A：只讀盤點與固定規格
- `git status`, HEAD, remote, local runs, hash, active leases, existing registry/README/tests。先存 old registry/spec snapshot/hash（非刪除）。
- 找到本機 S14/B2/S19A/B4/B5/M13 真實 forward/loss/optimizer，產出 `source_audit.md` + `resolved_method.json`，列來源路徑/commit/line/sha、所有實際超參數、AFM12/GRL on H/單 Cross Mapper 等決策；對任何缺失標 BLOCKED。先確認 B2 是 Loss→MLP，不因歷史名稱誤用雙 MLP。
- 查核現有正式 baseline：`C-R0`, `L-R0-OFFICIAL`, `C-F-PV8`, `L-F-PV8`, `C-Z-PV8`, `L-Z-PV8`，原始 run 保留；報 reuse eligibility、缺證據項。

### Phase B：實作及非破壞遷移
- 建立新 method/variants 與 frozen exact manifest/LR/gradient policy、registry/task matrix 版本化、README 新正式入口；舊重現/完成資料原封不動。
- 更新測試（不只是放寬舊 hard-coded count/hash assertion；舊 schema 的 regressions 保留、新 schema 新增版本化斷言）。測試原 baseline forward/config/舊報表不受影響，特別是官方 top-k、原 native eval。
- 列出所有修改檔案及理由、舊/新 config diff、task migration diff、history preservation manifest。任何歷史完成 artifact SHA 變化即 BLOCKED，除非單純新增並可證明原值保留；不得直接重寫已完成 run metadata。

### Phase C：實際測試（本次授權執行，非正式訓練）
- CPU unit/regression、真實 PersonViT load、F01–F14 GPU smoke、F15 近零 Frozen 根因調查、F16 AC 專項測試，兩資料集所有邏輯模型；若本機無權重/資料/GPU 等，明列不能執行的 checks 及指令，不能宣告 PASS。必要時既有 baseline 新測試以 isolated audit run 執行，不重訓 E120。
- `frozen_audit.json`, `parameter_origin_manifest.json`, `frozen_parameters.json`, `optimizer_groups.json`, `lr_audit.json`, `mode_audit.json`, `gradients.jsonl`, `parameter_delta.json`, `bank_audit.json`, `forward_trace.json`, `negative_test_results.json`, `activation_checkpointing_audit.json`, `ac_parity.json`, `smoke_report.md`（每 run 或合併指標索引）。全附 code/config/checkpoint/input manifest sha。不得上傳私人本機路徑或資料影像。
- 所有適用 gate（含 F16 的 AC 實際生效與 parity）通過才標 `READY_FOR_USER_RUN`；F15 未釐清時 Frozen pair 必須 BLOCKED，不影響其他無依賴工作的交付。失敗保留 log、阻止開始 formal queue，不能默默降配置。現有完成且 audit 充分的任務標 `REUSE_VERIFIED`，不再排入新訓練。

### Phase D：交付使用者可自行執行的命令
- 提供 PowerShell（Windows）及現有入口支援的等價命令，包含：切到 repo、audit、逐資料集 full batch smoke、CARGO 4 正常 run 隊列、LAGPeR 4 正常 run 隊列、各自 Frozen pair（skip only verified reuse）、官方 E120 Plain evaluation、獨立 Efficiency task、report/diagnostics。使用實際實作後的 CLI 參數，禁止編造不存在的 `--flag` 或腳本。
- 提供依序執行及失敗即停的隊列，正常訓練/凍結均從 E0、正式不讀 test，checkpoint resume 僅同身份；正式訓練命令必須明確顯示 AC=ON、AMP=ON 及 resolved config 檢查；正式訓練命令須由使用者自行執行，本次 Agent 不得擅自啟動 E120，也不得假裝已完成結果。
- 最後回覆：實際修改內容、未修改的歷史清單、12 邏輯任務狀態、M06/M07/M09 的 README 排除驗收、F15 異常調查、F16 AC 驗收、復用的基線、所有測試 PASS/FAIL/BLOCKED、明確問題與對應證據、可執行命令、剩餘必做指標/視覺化。不可將未測或缺證據標成成功。

## 9. 已核對來源（固定 commit；本機 B2/B5 仍需 Agent 查證）

- 遠端正式入口：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/visa_workspace/model.py
- Trainer：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/visa_workspace/train.py
- Optimizer：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/fastreid/solver/build.py
- ContiguousParams：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/fastreid/utils/params.py
- ViSA backbone：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py
- Formal matrix：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/visa_workspace/spec.py
- M13 GRL 配方：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/research/parts_vadv/configs/e120/visa_personvit_parts_vadv01.yml
- Existing tests：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/tests/test_workspace.py
- L-Z-PV8 frozen proof：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/results/runs/L-Z-PV8/21ddc99fe387469497eece8975de6da3/frozen_parameters.json
- L-Z-PV8 optimizer proof：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/results/runs/L-Z-PV8/21ddc99fe387469497eece8975de6da3/optimizer_groups.json
- PersonViT 轉換：https://github.com/wyw211/cv-final-project/blob/768b863d0cbc96cc549d3a395083fea8bf78299e/tools/convert_personvit.py
- Master results：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/report/tables/MASTER_RESULTS.csv
- Efficiency transport：https://github.com/david2003-bite-10-23/CV_FINAL/blob/8ab20edc539e8995f47949dbe46be1fe790a143c/visa_workspace/benchmarking.py

**最終約束：本次只定案一種 Proposed（AFM×12 + GRL(H) + Loss(H)→Cross MLP→Loss(F)），以及三種 leave-one-component-out、兩組 Frozen 對照／資料集；不新增未授權的候選架構或超參數掃描。全部 12 組新正式任務 AC=ON、AMP=ON，禁止自動降級。保留歷史、先驗證、再由使用者啟動正式訓練。**
