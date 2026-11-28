# ViSA Final Project｜雙人 Codex 協作工作區建置與完整實驗規格 v1.5

**決策日期：2026-11-28。正式截止：2026-12-16（Asia/Taipei，繳交時刻依課程公告）。**

此文件為完整施工指令，取代 v1.4、v1.3、v1.2 與所有舊架構規劃；附錄中的歷史方法文字僅作指定實作依據，不授權啟動舊 Pilot。必須實際驗收、保留來源與證據；不得聲稱未執行工作已完成。

## v1.5 最新決策與施工入口（唯一生效版本）

本文件直接交給初始化 Codex 使用；不是要求 ChatGPT 或 Codex 在沒有授權、GPU、資料集的環境下宣稱已完成施工。先保存本文件至 `docs/specs/`，讀完全部及附錄，核對目標遠端並盤點舊成果，再建立工作區。舊版本只供歷史追溯，衝突處以本版為準。

1. 正式矩陣兩資料集各8組，共16組 E120（12 fine-tuned、4 Frozen）；取消 M08 Frozen PV4。Full=PersonViT E240+4 Experts/組+E6 SRCPS+E7 MLP/Switch。E6、E7 各為不可拆的研究因子；不新增任何20E pilot 或內部消融，不為180/181步歷史差異補跑。
2. Batch 不強制跨資料集一致：CARGO 依已知團隊 baseline B256、4 instances/ID；LAGPeR 依其 baseline（暫採官方 B128、8 instances/ID，需實際核實）。資料集內8組完全一致；未核實的 LAG baseline 不准開正式訓練。全部 Expert Top-K=2（包含 JX8、PV8、Frozen），Graph Top-K=64；LAG 官方 Expert Top-3 是明確揭露的 override。AMP、Activation Checkpointing 全開、無梯度累積，固定120E。禁止自動改 batch 逃避 OOM。
3. 只有16個正式模型認領任務；每個任務包含訓練、Plain/αQE/RR、效率、相關診斷、HF 發布、重現檢查及完整性驗收。不另建常規 EVAL/HF/EFF/REPRO 認領任務。既有合格成果復用；缺什麼補什麼。訓練期間不得讀 official test；訓練退出後用同一鎖定 E120 執行最終三種評估（Plain 主表、QE/RR 附表）。同一 owner 可直接用本機已核驗 E120；跨機補做須從公開 HF 固定 revision 匿名下載及驗證。
4. 歷史 Pilot/validation 全量歸檔（同學 GitHub、本機 E3–E7 等），只需要實際程式、設定、split、日誌、數據及來源；不要求歷史權重上傳、不新增或補訓 Pilot。原本本機權重保留。沒有證據就標缺失，不造數。
5. README 是人類的完整研究首頁，含導引、完整模型/實驗/超參數表、直觀進度與當前真實數據、模型下載和重現命令；不塞 Agent 內部指令。AGENTS.md/PROJECT_RULES.md 等是 Agent 規則；report/ 和 REPORT_PACKAGE.zip 獨立供 GPT 寫論文。由同一鎖定規格及中央原始數據生成表格。
6. Agent 有工程執行自主權，不可擅改研究、課程、驗收規則；遠端 CAS 認領，三態 TODO/RUNNING/COMPLETED，完成全流程才 finalize；預設連續認領下一個 ready 模型（可由組員停止/指定），不需每次詢問。未知權限/科學差異留 blocker。
7. HF 暫定：共用 Organization＋單一公開 Model Repository，16份 E120 推論權重，優先 safetensors；本機續訓 checkpoint 不公開。組員可批准改為不同公開 namespace/repo，統一 manifest 與 README 下載入口不變；不能無授權公開、不能因 org 尚未建立即阻擋合法替代方案。兩人各自 token，不共享憑證。
8. 正式結果完整需求為48份方法級 Retrieval（168 protocol 格、336指標）、16份效率記錄、16份公開權重，均整合於模型任務，不是額外訓練或獨立認領。統一硬體 latency 可最後集中補測，另有專案級歷史匯入、資料稽核、圖表、報告及繳交工作（不是額外模型）。

## 0. 研究權責與工作範圍

- ChatGPT／研究決策文件：定義研究問題、比較群組、固定超參數、必要實驗、資料使用、驗收標準與報告素材格式。組員批准科學規格。
- 兩位組員：管理 GitHub/Hugging Face 帳號權限、提供資料集及現有權重、執行 Codex、確認遷移與最終提交；自行製作簡報。GitHub collaborators 由使用者手動加入。Codex 不自行新增或邀請成員、不開放公眾寫權。
- Codex：工程執行者。建立 repository 結構、移植原程式、登記及認領工作、查證設定、訓練、評估、上傳權重、整理數據、測試重現性、生成報告素材。允許修復不改變科學定義的工程問題，不允許自行調參、變更研究主張、增減正式訓練、使用 Test 作開發決策或編造結論。
- 主線固定為既有團隊方案：**PersonViT 行人預訓練 + 每組 4 Experts + E6 + E7（Full）**。對照為原始 ViSA（JX/ImageNet 初始化、8 Experts）；同 PersonViT 權重 8/4 Experts 的控制實驗驗證參數效率。原始 VAB、Expert 內部、Aggregate、GCN、DLFM 後段與 ReID Loss 保持不變；僅 E6 選取與 E7 Router/Balance 是新增變因。αQE 與 k-reciprocal Re-ranking 是額外推論後處理，不是網路訓練改進。
- Depth Anything、Depth B3、RGBD、Semantic Token Masking、PCL、illumination 改進、expert input fix 等一律是歷史探索或 future work。若已有成果可原樣保存並標註，不排入新訓練或最終主方法，不做選模 gate、不自動合併、不掃超參數、不延伸到第三資料集。
- 目標是最低充分的學術研究證據，不為了把表格填滿而無限新增變體。每個必要新訓練先做一次 seed=0；已有可比結果優先復用。不得聲稱單 seed 結果具有統計顯著性，也不能看到正式 test 結果後加跑種子挑高分。

## 1. 目標 repository、權限與初始化輸入

遷移來源：https://github.com/wyw211/cv-final-project 。它是只讀上游，本次另建新的公開 GitHub repository，不向上游推送、不 force-push、不改寫歷史。使用者建立新 repo 或在已授權的目標工作區讓 Codex 初始化。記錄實際 `TARGET_GITHUB_REPO`、目標 remote 與源碼 commit SHA；若未提供目標 URL 且當前 remote 仍是舊 repo，只能本機準備，禁止推送至舊 repo。新 repo 可保留原 repo 合法 Git 歷史或用保留來源 commit 的遷移方式；保留作者 attribution、LICENSE、官方上游來源及其許可條款，不把他人程式冒稱自行開發。不得把外部模型或資料集非法公開。

模型權重：僅16組正式 E120 推論權重必須上傳至公開 Hugging Face model repo；歷史 Pilot/validation 不要求上傳權重。所有公開權重必須具有合法散布權。允許使用任一組員有權寫入的 namespace（可一個或多個）；優先共用一個，但不以組織帳號為阻擋。`weights/manifest.json` 集中索引 repo_id、revision、path、SHA256。每人使用自己的最小權限 Token／`hf auth login`，不交換 Token，不將任何憑證提交至 Git。兩人手動授權 GitHub；外人只讀或提交待審 PR，不能直接改動 main 或 registry-state。

仍需真實輸入（不是交給 Codex 決定研究方向）：目標 repo URL、授權可用的 HF 帳號、兩人的 GitHub 帳號、作者姓名與學號（報告階段），現有本機權重及資料集路徑。不得猜測。缺權限時照常完成本機結構、檢查與非阻擋工作；禁止無授權發布。公開 repository 不放個人 Token、絕對私人路徑、未經同意的姓名學號、受限資料集／原圖、完整私人 Moodle 截圖、未獲授權的權重。正式作者資訊可在私下給 GPT 的報告包加入。

## 2. 課程要求（最高優先）

來源：課堂《Final Project Announcement》9 頁；2026-11-19 13:47 的 Moodle 助教答覆、2026-11-23 13:20 的 Moodle 授課教師答覆（使用者於本次對話提供完整英文文字）。下列規定依原文更新；詳見 §2.1。教師未限定的數值及實驗數目是本組研究決策，不能冒稱教師指定。

1. 必須自行復現官方 ViSA，與論文公布數字及本組復現 baseline 比較；以官方程式與 config 優先於論文文字。不能只引用他人權重或結果冒充自行復現。兩位組員既有原 repo 的本組成果經查證可遷移。
2. 必做 CARGO（ALL、A→G、G→G、A→A）及 LAGPeR（A→G、G→A、G→A+G），AG-ReID.v2 已從簡報劃除；不得以 CARGO 的 VDT 雙向指標取代官方單向 AG。所有必要 protocol 報 Rank-1、mAP。
3. 至少一項效能／效率改進、controlled baseline、關鍵設計消融、成功及失敗 retrieval visualization；不必每個數字皆優於論文，不必所有消融皆完整 120 epochs。
4. 全部正式比較模型報 Params、GFLOPs、Inference Latency，公平控制測量環境。即使只研究準確率也要報效率。
5. 可改公開預訓練、backbone、解析度、patch/stride、embedding、架構及超參數；揭露來源與外部資料。使用不同預訓練時，必須提供同一 backbone 權重、不 fine-tune 的原版／改進方法對照。本組決定兩資料集各兩組 Frozen、120 epochs；不是老師明文指定的數量或 epoch。
6. 官方 Test 僅用於最終評估，不得用於 training、validation、調參、選模、early stopping、選後處理參數。Plain 為主要結果；αQE／Re-ranking 額外列且報後處理成本，不得用後處理結果取代主要表格。教師明確允許額外 Re-ranking，須與主結果分列並報 computational overhead。αQE 未被單獨點名，但屬同類 test-time technique，依同樣規則處理；不需因 Re-ranking 本身另設待教師批准的 blocker。禁止用 test labels 選近鄰、利用 test 結果調後處理或挑報最佳方法。
7. 書面報告使用官方 CVPR 2027 Submission Template（與 HW5 同模板）、camera-ready、有姓名學號，正文最多 8 頁（references 不計）。不套用 HW5 四頁限制或 HW5 其他專屬要求。書面最終語言由組員和 ChatGPT 決定，不阻擋中文工作區／報告素材。
8. 提交程式必須可重現報告實驗，否則 Final Project 零分。完整訓練／評估 code、設定、依賴、下載與執行指令是本組必交；公開推論權重是本組為重現性設定的交付項，不稱老師明文指定 Hugging Face。老師未規定提交所有中途 checkpoint。

來源索引：
- 官方 ViSA：https://github.com/Cat-Zero/ViSA；團隊先前指定復現基準 commit `22ff906c28c63144d382c160d097b0de6f4f0510`，初始化時實際 checkout 並核實，不擅換 main。
- 官方 CARGO config：https://github.com/Cat-Zero/ViSA/blob/main/configs/CARGO/visa.yml
- 官方 LAGPeR config：https://github.com/Cat-Zero/ViSA/blob/main/configs/LAGPeR/visa.yml
- 團隊導覽：https://github.com/wyw211/cv-final-project/blob/main/TEAM_GUIDE.md
- 既有實驗紀錄：https://github.com/wyw211/cv-final-project/blob/main/NEXT_IMPROVEMENTS.md
- 實作差異：https://github.com/wyw211/cv-final-project/blob/main/CARGO_SETTINGS_AUDIT.md
- PersonViT：https://huggingface.co/lakeAGI/PersonViT

在新 repo 的 `docs/SOURCES.md` 保存實際來源、commit、讀取日期、引用及授權證據。網頁的 main 是線索，不是可重現版本。保留課程簡報與 Moodle 回覆來源層級。建立 `docs/COURSE_QA.md`，保存 §2.1 的規則及短段原文；完整 Moodle 問答若另由組員提供給 Codex，可保存在小組私有資料中。公開版本不附發問者姓名、學號、個人頁面連結或整份私人 Moodle 對話。

### 2.1 Moodle 原文依據與可執行規則（2026-11-19 / 11-23）

以下依使用者提供的完整問答整理；引文僅取關鍵句，公開 repo 使用去識別化版本。不是 Codex 自行推測的課程規則。

| 來源 | 確認要求 | 本組落地方式 |
|---|---|---|
| 11/19 回覆 Q1 | 復現優先官方 code/config；LAGPeR top-k、prompt length 可調 | baseline 依原版程式，列出 paper/code 差異；LAGPeR 本組固定 top-2、prompt 8 |
| 11/19 Q2 | CARGO 主 AG 為 aerial query、ground gallery；VDT bidirectional 可作額外結果 | 官方四協議主表；VDT 不列必要工作、不混入 AG |
| 11/19 Q3 | train ID 固定切 10% 驗證，選定設定後以 test 作最終評估；可報 final-epoch 與 best-checkpoint | 既有 CARGO 250-ID validation；本組只用事先指定 E20/E120，若已有 best checkpoint 僅可驗證為 validation-selected 後另列 |
| 11/23 Q1 | 允許公開預訓練／新 backbone；揭露來源、額外資料與用途；相同 backbone 權重下 frozen 對照強制 | Frozen PV8 vs Frozen Full，兩資料集各兩組；encoder 不 fine-tune，保留凍結參數證據 |
| 11/23 Q2 | 可調解析度、patch、stride、feature dimension、訓練設定及移除模組；以控制實驗／消融支持 | 本次只做 PersonViT、8→4 experts、E6、E7，其他不改；超參數不可由 test 決定 |
| 11/23 Q3 | backbone size / epoch 無固定限制；兩資料集完整 protocols、published / reproduced 比較、R1/mAP/Params/GFLOPs/Latency、消融、額外資料揭露皆必要 | 十六組正式模型、歷史 CARGO Pilot 歸檔，無額外架構搜尋 |
| 11/23 Q3 | 禁止 test training/validation/tuning/selection；主要結果不使用 re-ranking；允許另報 re-ranking 及 computational overhead | Plain 主表，αQE/RR 附表，鎖定參數、同一 checkpoint，不訓練第三次、不依 test 選最好的後處理 |

關鍵原文：

> Please primarily follow the released official code and configurations for the reproduction baseline.

> Please also include a controlled comparison between ViSA and your proposed method under the same no-fine-tuning (frozen-backbone) setting, using identical backbone weights.

> Never use test data for training, validation, hyperparameter tuning, or model selection.

> For test-time techniques such as re-ranking, report the primary results without re-ranking. You may present additional results with re-ranking separately, including computational overhead.

**注意：**Frozen 比較強制，但老師未指定四組、兩資料集各做兩組或 120 epochs；十六組正式矩陣、統一 120 epochs、每組 seed0、後處理全模型評估都是本組選定的研究規格。Re-ranking 並不違反課程，只要符合上面條件。αQE 是同類方法的合理適用，不宣稱老師逐字點名。若後續課程新增規定，交研究者批准版本修訂。

## 3. 模型定義與科學比較邏輯（固定）

| 簡稱 | Backbone | Experts/組 | E6 | E7 | Frozen |
|---|---|---:|---|---|---|
| JX8 | JX ViT-B/16 ImageNet | 8 | OFF | OFF | NO |
| PV8 | PersonViT Teacher E240 | 8 | OFF | OFF | NO |
| PV4 | PersonViT Teacher E240 | 4 | OFF | OFF | NO |
| E6 | 同 PV | 4 | ON | OFF | NO |
| E7 | 同 PV | 4 | OFF | ON | NO |
| Full | 同 PV | 4 | ON | ON | NO |
| Frozen PV8 | 同 PV | 8 | OFF | OFF | YES |
| Frozen Full | 同 PV | 4 | ON | ON | YES |

Experts/組指 Shared/Aerial/Ground 各 N 個，共3N。兩資料集 Expert top-2（LAG 官方 top-3 為明示 override）；保持原 sparse dispatch、Expert 內部、aggregate、VAB、共享 GCN、DLFM Attention/FFN、原 embedding/head 與原 ReID loss。RGB 3-channel；不使用 Depth、Human Parsing、Token Masking、PCL、光照增強或其他 router。實際張量形狀及 loss 必須由 pinned code 和 smoke 展開；不以論文推測覆蓋官方實作。

資料流：RGB → VAB/ViT → INV/SPE features + patch features → ETGM（E7 開關決定三組 Router 及 balance formula）→ 原 semantic aggregation → DLFM 原始 INV/SPE cosine score → E6 開關選擇原 Top64 或 SRCPS → 原 gather → 原共享 GCN → 原 attention/FFN/fusion → 原 embedding/BNNeck/head。E7 balance 僅在 training 計入總 loss；E6 在 training/inference 均作用。兩開關可獨立啟用，不需引入新的融合層。

| 研究群組 | 比較（兩資料集正式，除歷史 Pilot） | 解釋 |
|---|---|---|
| G0 歷史 | 同學全部實驗、本機 E3–E7 | 保留正負結果與來源，不新增合體/內部 Pilot |
| G1 原版復現 | published vs JX8 | 官方 protocol、同口徑 |
| G2 Backbone/Expert | JX8/PV8/PV4；既有 LR 控制 Pilot（僅歸檔） | JX8 vs PV8 含 LR 差異；PV8 vs PV4 隔離 Expert 數量 |
| G3 模組消融 | PV4/E6/E7/Full | 同一 PV4 底座的 E120 2×2 因子矩陣 |
| G4 Frozen | Frozen PV8/Full | 同一權重、同一凍結範圍；F-PV8 vs F-Full 直接滿足老師要求 |
| G5 後處理 | 同 E120 的 Plain/αQE/RR | 不訓練；模型任務內三種獨立方法 |
| G6 效率 | 全16組 | 同環境公平比較 |
| G7 診斷/定性 | PV4、E6、E7、Full；JX8 對照 | 不新增訓練；只描述聯合模組行為 |
| G8 重現/報告 | 全必要成果 | 程式、公開權重、報告包與驗收 |

G3 正式消融：E6-PV4 與 E7-PV4 是單項效果，Full-E7 與 Full-E6 分別為 E6/E7 在另一模組存在時的邊際效果；`interaction = Full - E6 - E7 + PV4`，各 dataset/protocol/metric 分別計算百分點。只描述觀察到的效果，不宣稱單 seed 統計顯著。E6 的 λ 與 β、E7 的 MLP 與 Switch 不獨立做訓練因子，不將聯合效果歸因於單一內部機制。歷史同學 v3 有額外變因，不能當作 Switch-only 嚴格對照。保留既有負結果。Frozen PV8/Full 只比較同凍結群組；另與同模型 fine-tuned 結果比較 fine-tuning policy。若 Full 不如單項，仍完整報告，不事後依 Test 改主模型。

E6 與 E7 完整實作規格見附錄 A/B；附錄只授權固定聯合開關，不授權額外模型、超參數搜尋或 Pilot。原始 selector 零懲罰精確回歸、Router synthetic test 等屬工程驗證，不是新消融訓練。

## 4. 固定實驗群組及全部設定

### 4.1 群組層級固定值

群組是公平性單位。資料集之間不強制 Batch/取樣一致；同一資料集八組正式模型必須共用已核實的 baseline physical batch、instances/ID、sampler、資料切分、每 epoch 步數等。唯一指定跨資料集一致的新路由條件是 Expert Top-K=2。先讀實際 YAML inheritance/default/CLI、launch script、resolved config、optimizer、runner/sampler/scheduler，再鎖定 effective config 及 commit。歷史配置不一致則保存原值並標 legacy/incomparable。不得讓 Codex 用結果擇優。

| Group ID | Split | Physical B | Instances/ID | Epoch | Steps/epoch | Warmup steps | Pretrained LR factor | 允許變因 |
|---|---|---:|---:|---:|---|---:|---:|---|
| C-OFFICIAL | 完整官方 train |256|4|120|200（核對原 baseline）|2000|1.0|無|
| C-FORMAL-PV | 同 C |256|4|120|同 C|2000|.2|PV 8/4；PV4 E6/E7 開關|
| C-FROZEN | 同 C |256|4|120|同 C|2000|0|Frozen PV8/Full|
| L-OFFICIAL | 完整官方 train |128*|8*|120|由核實 baseline runner 計算|2000|1.0|無|
| L-FORMAL-PV | 同 L |128*|8*|120|同 L|2000|.2|PV 8/4；PV4 E6/E7 開關|
| L-FROZEN | 同 L |128*|8*|120|同 L|2000|0|Frozen PV8/Full|

* LAGPeR 暫以 pinned 官方 B128、8 instances/ID（16 IDs/batch）為 baseline；若團隊另有實際、已批准的 baseline，先核對其 config、launch、log，向組員列出差異並鎖定，不得自行選擇。CARGO B256、4 instances/ID（64 IDs/batch）依既有團隊 baseline，亦需查驗。若證據矛盾或無法取得，記 blocker；不能以猜測啟動訓練。跨資料集無需相同 steps。CARGO 預期 120×200=24,000 steps，LAG 由 baseline 實際 runner/loader/sampler 算出；記 n_train_images/IDs、steps_per_epoch、total_steps、split hash、scheduler curve。Warmup 2000 optimizer steps 與 LR 保留；若實際來源與既定規格衝突，揭露並由研究者確認。不得把其他 batch 的 optimizer/scheduler state 接續。歷史 Pilot 的20E/180或181 steps/LR/split 均記真實值，不新增控制實驗、不以120E cosine 截短冒充20E。

官方架構復現 M01 使用官方 pinned code 與可追溯配置、明示團隊 override（包括 LAG Expert Top-2，而非官方 Top-3；CARGO batch 如有 override 亦列明）。老師要求復現以官方為主；若需要嚴格未修改官方結果，先匯入已存在且可驗證的原版數據另列，若無則如實標明並由組員確認是否另需嚴格復現；不擅增第17組。不將 top-3 或不匹配 batch 的舊結果充當本版正式對照。

### 4.2 各資料集架構與共同超參數

| 項目 | CARGO | LAGPeR |
|---|---|---|
| Backbone | ViT-B/16, 768D | ViT-B/16, 768D |
| Physical train batch / instances / IDs | 256 / 4 / 64 | 128* / 8* / 16*（依 §4.1 核實） |
| RGB input H×W | 256×128 | 256×128 |
| Patch / stride | 16 / (12,12) | 16 / (12,10) |
| Patch grid | 21×10 (210) | 21×12 (252) |
| Prompt length/depth | 16/2 | 8/2 |
| Expert top-k | 2 | 2（官方3，明示 override） |
| Graph top-k | 64 | 64 |
| Original ViSA loss | 官方實際 loss、權重、reduction | 同原則 |
| MoE balance | code 預期 0.0001；鎖定前核對 | 依同 pinned code 核對 |
| Pixel mean/std | 每通道 127.5 / 127.5 | 同 |
| Base LR | 0.008 | 0.008 |
| Pretrained LR PV | 0.0016（.2 factor）| 0.0016（.2 factor）|
| 新模組／heads LR | 原 solver policy（base .008）| 同 |
| Optimizer | SGD, momentum .9, Nesterov 依原 effective config（預期 False）| 同 |
| Scheduler | CosineAnnealingLR | 同 |
| Minimum LR | 1.6e-6，遵循原 param-group scheduler 實際定義 | 同 |
| Warmup factor / method | .01 / linear | 同 |
| Weight decay | .0001；bias/norm 實際獨立值原樣鎖定 | 同 |
| Gradient clipping | 原官方實際規則，不自行改（預期 norm 5） | 同 |
| Drop path/dropout | 原模型 config；LAG drop path .1 / drop .0 / att drop .0 | 官方原值 |
| Augmentation | 原始 resize、flip、padding/crop、REA p=.5；精確順序與所有參數原樣鎖定 | 同原則 |
| AMP / Activation checkpointing | ON / ON | ON / ON |
| Early stop | OFF | OFF |
| Train workers | 預設8，僅記錄不改科學定義的環境變更 | 同 |
| Eval batch | 新評估工作統一128（與各資料集訓練 batch 獨立）；若因 OOM 降低僅可經等價性檢查，不改特徵 | 同 |
| Checkpoint | 每5 epoch + final | 同 |
| 新 run seed | 0，python/numpy/torch/cuda/worker/sampler 一起記錄 | 同 |

官方復現以 pinned official source 為準；現有團隊的 checkpointing、LR-factor 和 experts 開關是工程擴充，需以「關閉改進」等價測試證明 baseline 行為與 official 一致。任何未展開的 optimizer、loss 或 augmentation defaults 由原始版本機械解析並列成 resolved config，不由 Codex 擇優。預期值與實際來源矛盾時鎖定失敗並報差異，不默默改；同組所有已訓練歷史設定皆需保留。訓練時硬體差異可記錄，不把 latency 跨 GPU 比。不得因 OOM 改已鎖定的 physical batch 或用 gradient accumulation 冒充 physical batch（batch-hard triplet/sampler 的樣本集合不同）；先修 AC、AMP、釋放不必要 tensor 等不改模型/訓練定義的工程方式，仍失敗報 blocker。

### 4.3 初始化權重與 Frozen 定義

- JX 官方預訓練 `jx_vit_base_p16_224-80ecf9dd.pth`，實際來源、revision、SHA256 必須保存。
- PV 使用 `lakeAGI/PersonViT` 的 `vitb.lup.256x128.wopt.csk.4-8.ar.375.n8/checkpoint0240.pth`（LUPerson Teacher E240，而非 E260）。沿用原 `tools/convert_personvit.py`，核對原始／轉換檔 SHA256、所載入的 tensor、missing/unexpected keys。CARGO grid21×10，LAG grid21×12；LAG 必須正確插值／適配 position embedding，不能直接把 CARGO 轉換檔誤用。禁止權重失敗時自動 fallback 到 ImageNet。分別記錄兩種權重原始訓練資料及授權，若可能與 benchmark 重疊先查證、揭露，不宣稱未經證實的完全無重疊。
- 同一資料集所有 PV8/PV4/E6/E7/Full 及 Frozen 變體共用相同 pretrained tensor hash、seed 與共同模組初始化。因專家數量變更可能改變 RNG 消耗，採固定 seed streams／shared initial state 或可追溯的相同初始化策略；shared layers 對應 hash 核對，不要求不同數量 Experts tensor 一一相同。歷史 run 無證據時不能聲稱 bitwise 相同。
- Frozen: 凍結視覺編碼器，包括 patch embedding、pretrained positional embedding、CLS token、全部 ViT blocks（base 及 b1）、encoder norms 等同一 PV 初始化的 encoder 參數；不凍結 ETGM、GCN、DLFM、ReID heads 及 ViSA 額外的 task/view tokens（若確為新初始化的任務專屬參數）。不要以 Python module 名為 `backbone` 就把整套 ViSA（含 experts）全部凍結。輸出完整凍結/可訓練 parameter names、shape、初始 hash、optimizer 排除清單。兩組凍結層固定 eval mode 或同一無隨機性的凍結策略；不把任務模組設 eval，保留透過凍結運算到可訓練 task tokens 的梯度。每次保存核對凍結權重首尾 hash 相同、無梯度與無 optimizer 更新；相同初始化與同樣凍結邊界是硬規則。任何老師原文要求更寬凍結邊界則需研究者修訂，不由 Codex 擅自更改。

### 4.4 資料切分與 Test firewall

CARGO Pilot 沿用原 repo 的 `fastreid/data/datasets/cargo_val.py`。只使用官方 train：依原 parser 排序整數 PID，Python `random.Random(0).sample` 抽 250 identities 作 validation，2250 train IDs；同一 RNG 接續從每個 validation ID 存在的 A/G 視角各抽一張 query，其餘 gallery。Cam1–5 Aerial、Cam6–13 Ground。使用原 evaluator camera/view exclusion 與有效 query 定義。保存 exact ordered relative path, pid, cam, view, train/query/gallery、split SHA256；train/val PID 無交集、query/gallery path 無交集。不可另用 numpy RNG 或隨機抽圖。正式 train 使用完整 official train（含曾切作 pilot val 的 IDs），所有設定在開跑前已決定。

正式 LAGPeR 採官方 train/query/gallery 定義及三種協議；由官方 parser 生成固定 manifest 並核對 train/test 身分隔離。此次不新增 LAGPeR pilot 或調後處理參數，直接採固定的 official baseline＋事前鎖定 PV 系列完整矩陣、既有 CARGO validation 確定的後處理參數。若發現已有 LAGPeR pilot，歸檔但不改正式規格。

禁止官方 test 在任何訓練時被 dataloader 或週期 hook 讀取，包括框架在最後一個 iteration 自動觸發的 eval；不要只把 EVAL_PERIOD 改大卻留下 end-of-training test hook。正式訓練與 final_eval 分離，測試前生成 allowlist（experiment/run ID、final E120 weight SHA、config hash、protocol、postproc、決策版本），先提交鎖定再執行。同一 checkpoint 的 Plain、αQE、RR 三個預先指定評估均屬最終評估，整合在同一模型任務中；本機 E120 可在 §8.1 的 identity 與 final-eval lock 通過後直接評估，不因先看 Plain 分數才決定其他方法。跨機補做須先驗公開 HF；共用合法且已驗證的 feature cache，與 checkpoint/split/evaluator hash 綁定。既有歷史成績不作此輪參數選擇。Pilot E5/E10/E15/E20 只能使用 train-derived validation；比較固定 E20，不選最高分。所有 official test 最終使用事先指定 E120；不選最高 test 分數，不根據結果換方法或調參。重現性驗證可以重算已鎖定的相同結果，但不是新一輪模型選擇。

舊 repo 宣稱 test 僅做最終評估，須以 logs/config/commit 檢查。若有中途讀取 test 或曾按 test 選模，保留原始記錄、標記 `test_contamination`、排除無偏正式主張、交研究者確認。不得僅重訓一次就稱從未有過洩漏。缺證據標 `unverified`，不是自動判定合規／違規。舊資料曾有 test 探索時，新 repo 的重跑不能使其變成真正未見過的 test；揭露受影響的設定、何時被固定、哪些結果只能算歷史探索，不將新鎖定當作消除過往資料洩漏。正式工作區不自動重跑有爭議的模型。

## 5. 最終實驗清單與優先順序（不可擅自擴張）

### 5.1 正式模型（16組 E120）

| ID | Group | 模型 | Epoch | 初始盤點 | Priority |
|---|---|---|---:|---|---|
| C-R0 | C-OFFICIAL | JX8 | 120 | 已有文本，待驗收 | P0 |
| C-F-PV8 | C-FORMAL-PV | PV8 | 120 | 待盤點 | P1 |
| C-F-PV4 | C-FORMAL-PV | PV4 | 120 | 已有文本，待驗收 | P0 |
| C-F-E6 | C-FORMAL-PV | PV4+E6 | 120 | 待盤點 | P1 |
| C-F-E7 | C-FORMAL-PV | PV4+E7 | 120 | 待盤點 | P1 |
| C-F-FULL | C-FORMAL-PV | PV4+E6+E7 | 120 | 待盤點 | P0 |
| C-Z-PV8 | C-FROZEN | Frozen PV8 | 120 | 待盤點 | P0 |
| C-Z-FULL | C-FROZEN | Frozen Full | 120 | 待盤點 | P0 |
| L-R0 | L-OFFICIAL | JX8 | 120 | 待盤點 | P0 |
| L-F-PV8 | L-FORMAL-PV | PV8 | 120 | 待盤點 | P1 |
| L-F-PV4 | L-FORMAL-PV | PV4 | 120 | 待盤點 | P0 |
| L-F-E6 | L-FORMAL-PV | PV4+E6 | 120 | 待盤點 | P1 |
| L-F-E7 | L-FORMAL-PV | PV4+E7 | 120 | 待盤點 | P1 |
| L-F-FULL | L-FORMAL-PV | PV4+E6+E7 | 120 | 待盤點 | P0 |
| L-Z-PV8 | L-FROZEN | Frozen PV8 | 120 | 待盤點 | P0 |
| L-Z-FULL | L-FROZEN | Frozen Full | 120 | 待盤點 | P0 |

兩資料集各6組 fine-tuned＋2組 Frozen；合計12+4=16。C-R0、C-F-PV4 已有文本成績，先找原始 code/config/weights/logs 與 test 使用證據，不假定已驗收；若其他已有成果也直接復用。若兩組通過驗收，最多14組尚待訓練（仍須盤點其他成果），不代表實際缺口。E6、E7、Full 從共同預訓練起點獨立 E120，不從 E20 或 E120 ReID 權重續訓。Full 不依賴 E20 合體結果，也不依賴單項正式 test 結果。Frozen 可平行，不能看 Test 挑模型。保留固定 E120，不 early stop。

### 5.2 CARGO Pilot 與所有歷史研究（只匯入，不新增訓練）

| ID | 模型 | E | 目的 |
|---|---|---:|---|
| C-P-JX8 | JX8 LR×1 |20|LR 對照 |
| C-P-JX8-LR02 | JX8 LR×.2 |20|LR/預訓練對照 |
| C-P-PV8 | PV8 LR×.2 |20|預訓練/Expert 對照 |
| C-P-PV4 | PV4 LR×.2 |20|Expert 對照與歷史參考 |
| C-P-E3 | 本機 Depth E3 |20|歷史，不加入正式模型 |
| C-P-E4 | 本機 Token Mask E4 |20|歷史，不加入正式模型 |
| C-P-E5 | 本機 Lightweight E5 |20|歷史，不加入正式模型 |
| C-P-E6 | 本機 SRCPS E6 |20|已完成歷史單項 |
| C-P-E7 | 本機 MLP+Switch E7 |20|已完成歷史單項 |

**禁止新增 C-P-FULL、MLP-only、Switch-only、E6 λ-only、β-only、E4 及其他組合/內部 Pilot。** 不為 E6/E7 歷史數據做新匹配控制或重訓；180/181 steps 差異必須明示，不宣稱完全公平。前四類既有 LR/預訓練/Expert 控制同樣只匯入；缺少成對證據就明示限制，不補跑任何 Pilot、不造數。若只有平均值，不反推出個別 seed。

兩來源全量盤點，不以此表限制同學 Pilot 數目：對 https://github.com/wyw211/cv-final-project 實際 clone/read 並鎖 commit；掃 TEAM_GUIDE、NEXT_IMPROVEMENTS、EXPERIMENT_PURPOSES、configs、tools、runs、results、logs、Git refs/history 中可追溯成果。包含 JX seeds、v1 Expert input fix、v2 Expert Query、v3 Router Collapse、PCL、JX-v1-4E、PV-v1、PV-PCL、L1/L2/L3 illumination、TTA、αQE、RR、αQE+RR、centering、night/day、Depth feasibility、AC/Resume/smoke/效率及其餘實際發現的項目。各類分 Training Pilot / Formal / Postprocessing / Diagnostics / Engineering，歷史探索不成為新訓練任務。本人本機優先掃 `experiments/visa_personvit4_pilot`，以真實工作目錄為準；已知 E5_lightweight_expert、E6_srcps、E7_mlp_switch_router；E3/E4 以實際目錄核實。保留 source diff、原始 configs、split/seed/steps、既有 checkpoint 的來源記錄（權重檔非必要）、all protocol R1/mAP、loss/時間、來源 SHA、權重授權、歷史 test 使用情況。歷史 checkpoint 不要求遷移或上傳，禁止刪除本機原檔。若只有數字，標 evidence-only；同一 run 用 ID/hash 去重。

本機已上傳 log 轉錄（CARGO E20 val，R1/mAP；仍需本機核對 raw/weights）：

| Model | ALL | AG | GG | AA | Steps/Epoch |
|---|---|---|---|---|---:|
| E5 | 93.40/87.72 | 90.00/85.88 | 96.40/92.81 | 89.96/84.15 |181|
| E6 | 94.20/87.91 | 91.20/86.33 | 96.40/92.98 | 91.97/84.83 |181|
| E7 | 93.80/88.05 | 90.00/86.40 | 96.00/93.03 | 90.76/84.55 |181|

三組 B256、AMP/AC、split 短指紋 7a23f70a7c00、ALL 5084 images。E4 先前規格轉錄 ALL 93.80/87.72、AG 90.40/85.74、GG 96.40/92.85、AA 90.76/84.53；E3 由本機原始資料取得，不猜測。上表不當作正式 test 結果。建立 `results/PILOT_MASTER_RESULTS.csv`、`docs/HISTORICAL_EXPERIMENTS.md` 和按來源 run 的完整資料；歷史權重不是歸檔驗收項；缺失的原始程式/設定/數據如實記錄，不為此重訓。

### 5.3 每個模型的完整成果（同一認領任務）

每個模型包含：train、Plain、αQE、RR、efficiency、HF、repro、適用的 diagnostics/qualitative 資料與驗收。這些是 completion checks，不是獨立認領 ID。所有正式三種方法逐 protocol 提供 R1/mAP、query/gallery 數、後處理耗時等；一份 E120 可共用 feature cache，不重訓也不疊加方法。

專案級整合工作（非新的模型或常規獨立評估任務）：兩資料集 E6/E7 診斷各一（4項，從 PV4/E6/E7/Full 的原始資料或合法固定樣本整合）；7個 qualitative protocol 的 JX8/PV4/Full 同 query 成功／失敗圖；published/TA reference、官方差異/預訓練/資料 split/Frozen audit、統一硬體 benchmark 缺口、中央數據、報告圖表與資料包、乾淨 clone、Release、正式 PDF/簡報/繳交。E6 比較 Patch indices、raw relevance、局部冗餘、空間覆蓋、INV/SPE overlap、fallback；E7 比較 Shared/Aerial/Ground 實際 selected frequency、p、entropy、有效 experts、負載不均。以合法 train-derived 診斷樣本或既有訓練紀錄為主，正式 train-derived 樣本不冒充 held-out validation；只作觀察性分析，不新增內部消融。這些可分工，但不建立16×各種評估的任務矩陣；跨模型部分須在必要模型 ready 後執行，不讓模型任務等待另一模型形成死鎖。

### 5.4 缺口矩陣與模型 ID

正式 ID 保留 v1.4 的 C-/L- 名稱，README 人類識別使用 M01–M07、M09；不得重新編號 M09，不得為 M08 建立 active task。映射：

| Model | CARGO canonical ID | LAGPeR canonical ID |
|---|---|---|
| M01 JX8 | C-R0 | L-R0 |
| M02 PV8 | C-F-PV8 | L-F-PV8 |
| M03 PV4 | C-F-PV4 | L-F-PV4 |
| M04 E6 | C-F-E6 | L-F-E6 |
| M05 E7 | C-F-E7 | L-F-E7 |
| M06 Full | C-F-FULL | L-F-FULL |
| M07 Frozen PV8 | C-Z-PV8 | L-Z-PV8 |
| M09 Frozen Full | C-Z-FULL | L-Z-FULL |

每個 ID 建立 code/config/train/E120/plain/aqe/rr/efficiency/diagnostics/hf/repro 的 evidence matrix。已有成果先匯入驗收，未確定是否有本機權重/正在跑時不得重跑。C-R0/C-F-PV4 只有既有文本線索，不自動標完成。遷移舊 registry 的獨立子任務為模型 checks，保留歷史紀錄；若有人仍在執行舊任務先確認停止/交接，不能直接重啟同一工作。

總量：16個模型任務（12一般＋4 Frozen），48份方法結果（16×3）、168個 protocol 格（8×4×3+8×3×3）、336個 R1/mAP 值、16份效率記錄、32份方法級後處理成本記錄（各自含所有 protocol）、16份 HF 權重、16組重現檢查；新增 Pilot=0、歷史權重上傳=0。所有數字為交付需求而非需重新計算的工作量。

### 5.5 既有結果盤點參考（不是已驗收數據）

來源 `TEAM_GUIDE.md` 2026-11-26、`NEXT_IMPROVEMENTS.md` §10–16。下表每格 Rank-1 / mAP %。用上游原始檔案／log/commit 核驗，不能把此轉錄充當重新執行的輸出。

| CARGO Test | ALL | AG | GG | AA |
|---|---|---|---|---|
| ViSA published |70.51/65.46|71.28/69.00|88.39/83.90|82.50/67.78|
| C-R0 Plain |68.91/64.59|69.15/68.16|85.71/82.02|77.50/66.99|
| C-F-PV4 Plain |74.04/69.90|73.40/72.24|86.61/84.13|80.00/69.70|
| C-R0 αQE |73.40/69.02|73.40/72.15|87.50/84.54|72.50/68.52|
| C-F-PV4 αQE |77.88/73.38|74.47/75.79|91.07/89.03|80.00/73.12|
| C-R0 RR |70.83/66.81|72.34/73.71|85.71/82.81|60.00/57.02|
| C-F-PV4 RR |79.81/74.32|73.40/73.72|92.86/87.19|72.50/66.60|
| TA B64 參考 |68.59/62.98|70.21/70.20|85.71/78.14|82.50/66.98|

| CARGO E20 Validation | ALL | AG | GG | AA |
|---|---|---|---|---|
| JX8 LR×1（兩 seed 平均；R1未知）|NA/81.05|NA/79.23|NA/89.63|NA/75.47|
| JX8 LR×.2|77.20/61.17|69.20/57.93|86.40/77.21|64.26/54.27|
| PV8 Plain|94.40/87.91|89.20/86.05|96.80/92.89|90.36/84.47|
| PV4 Plain|94.00/87.88|89.60/86.00|96.80/92.98|91.16/84.60|
| PV4 αQE|93.60/92.36|88.80/89.92|96.40/95.46|91.57/89.60|

LAGPeR published result 必須讀原論文及補充資料後逐格帶 citation 匯入，不猜測數據。CARGO 效率既有文件報 275.62M vs190.40M（含 heads）、42.06 GFLOPs /21.03 GMACs 兩者相同，RTX5070Ti FP32 batch1 latency 約15ms/14.5ms；另有 271.78M vs186.56M 不同統計口徑。不可混用。原報告的 throughput 差異受測試順序影響，需揭露，不宣稱已證實速度提升。AA official test 有效 query 約40，R1 離散大，夜間失敗分析保留歷史證據。αQE GPU 既有約0.41s（整個 gallery/query 的設定）與 CPU 成本另列，不冒充模型單張 forward latency。

## 6. 評估、後處理、效率及圖（統一執行）

- Primary table = published / own JX8 / PV4 / Full，PV8 可作正式消融同表，Frozen 另表；所有 plain cosine（原官方實際 embedding normalization、距離、query exclusion、無有效正樣本的規則、R1/mAP evaluator）。每個 dataset 列完整 protocols，不以平均值替代，也不把 GA 算入 CARGO AG。對論文／官方 code protocol 差異附註。
- αQE 固定 k=2, alpha=3，使用原 `tools/posthoc_val.py` / `tools/eval_test_aqe.py` 的 gallery/database expansion 與 query expansion；採原實作權重、self exclusion、正規化及鄰居順序。RR 固定 k1=20,k2=6,lambda=.3，採原 k-reciprocal Jaccard 與原距離混合、原 normalization 與 tie handling。兩種獨立執行，不做疊加、TTA 或 camera/illum centering。僅用 feature 計算近鄰，不用真實 PID/cam 標籤選近鄰；labels 僅供官方評分器。先追溯既有 validation 選參原始紀錄、commit、split 及 method config；若缺來源則標 blocker，不得用 test 補選。LAGPeR 使用同一事先鎖定值（跨資料集固定套用，不宣稱在 LAGPeR 最優），不調參、不以 test 分數決定是否保留。保留 plain 及全部後處理結果（即使某協議變差）。
- 效率：優先用原有 RTX5070Ti 共同測量；若不可用，指定其中一台共同 GPU 全16模型重測，不混不同 GPU latency。沿用既有口徑：FP32，input256×128, batch1, eval/no_grad, 50 warmup, 200 timed forward，至少兩次且模型順序反轉；CUDA synchronize／events，median ms，另記 mean/std/P95（若可從 raw timings 得），吞吐 batch64 可作額外。固定 device、driver、torch/CUDA、clock/thermal 背景條件與前處理/傳輸是否包含；正式 inference latency 定義為已在 device 上的網路 forward，不混入資料載入。可依同方案使用相同 GPU 評估已有權重，若舊結果只有兩次中位數就按原值匯入，缺細節補測而非填猜。
- Params：精確整數 total（含分類 heads）、trainable、inference-only 另列，主要 table 採全模型 total 同口徑。Frozen 的 total 不因凍結變小；trainable separately。GFLOPs：原 `torch.utils.flop_counter`（如版本可用），FLOP/MAC 口徑及 unsupported ops、實際 routing top-k 記錄。若工具漏算 GCN/attention 等，標出不支援與估算，不宣稱精確 FLOPs。A/G 各測或證明形狀與 active paths 相同後合併。LAG 與 CARGO stride 等設定不同，不直接拿兩者 FLOPs 當模型優劣。
- 後處理成本：各資料集/模型及 protocol，query/gallery 數、特徵維度、CPU/GPU、wall time、gallery offline expansion vs per-query（可分開時）、peak RAM/VRAM，單獨表。使用相同硬體及固定特徵，先測 Plain 距離／檢索時間，再各自測 αQE/RR 完整檢索時間與額外時間（同口徑，差值允許負值不截零）；至少三次計時，報 median 及原始樣本；同步 CUDA、記錄 CPU/RAM、是否 cache、FAISS device。分列 model forward、feature extraction（含/不含 I/O 要註明）、retrieval、post-processing、end-to-end，避免把整個 gallery 的 RR 時間與單張模型 forward 直接相加或比較。RR 大矩陣不可用近似算法冒充原方法；等價 chunking/memmap 需小樣本驗證一致。
- Qualitative：同一必要 protocol 至少 3 個成功和 3 個失敗（若不足如實記錄），固定 seed0 從合法候選抽樣、top-10，同一 query 的 JX8 plain vs PV4 plain vs Full plain；額外可展示 PV4+αQE，但須標示。不得依 test 失敗分析重新設計模型。保存圖與 caption、匿名化 query identifier、rank、正誤、來源及對應 run ID；保留既有夜間分析（val 與 test 標籤區分）。資料集原圖受授權限制時禁止把圖片/可反推個人的 features 公開；圖包以合法的授權方式提供給組員／老師，公開 repo 可放生成指令及匿名 metadata。不得把沒有合法圖片的占位圖說成真實結果。

## 7. Repository 最終形式與資料邊界

三類讀者分離：README 給人看；AGENTS/規則/registry 給 Agent 看；report/ 給 GPT 寫論文。中文文件，英文機器欄位。沿用 pinned FastReID/ViSA 程式，不強制重寫或複製16套核心；每個模型具獨立可重訓、評估、效率入口及鎖定設定。

```text
README.md
AGENTS.md
PROJECT_RULES.md
EXPERIMENT_PLAN.md
EXPERIMENT_PROTOCOL.md
ENVIRONMENT.md
LICENSE / NOTICE
fastreid/  configs/  tools/     # 官方相容共用核心（或 core/，不重複建兩套）
protocols/                     # 固定 machine-readable specs、allowlist、hash
registry/experiments/          # 16靜態模型 specs，狀態鏡像
registry/project_checks/       # 專案級非模型交付物
experiments/<dataset>/<Mxx>/
  README.md
  experiment.yaml             # canonical ID、研究變因、群組、required checks
  config.yaml
  train.py
  evaluate.py
  efficiency.py
  run.py
  modules/                    # 僅必要專屬變更
history/peer/                 # 舊 GitHub 完整研究索引及可合法遷移程式
history/local/                # 本機 E3–E7 及其他既有實驗
results/runs/<canonical_id>/<run_id>/
  resolved.yaml
  provenance.json
  commands.md
  train.jsonl
  train.log
  plain.json
  alpha_qe.json
  reranking.json
  efficiency.json
  diagnostics.json            # 適用才要求；跨模型結果另存
  artifact_manifest.json
  attempts/                   # 原始失敗或修復紀錄，不覆寫
results/historical/
results/published/
results/figures/
results/MASTER_RESULTS.csv
results/MASTER_EFFICIENCY.csv
results/MASTER_TRAINING.csv
results/PILOT_MASTER_RESULTS.csv
weights/manifest.json
scripts/workspace.py
scripts/download_weights.py
scripts/collect_results.py
scripts/render_readme.py
scripts/build_report.py
scripts/benchmark.py
tests/
docs/specs/
docs/COURSE_QA.md
docs/SOURCES.md
docs/INITIAL_AUDIT.md
docs/DECISIONS.md
report/                        # §12，與 README 正文分離
.github/workflows/
.gitignore
```

結果只在中央 results 保存一次；實驗 README/資料夾用相對連結，避免雙份數據。歷史 run 也可引用同一已存原始檔；來源 commit、原路徑與 hash 必須保留。大檔、完整 checkpoints、features/cache、dataset、token、私人路徑、個資與不合法圖片不得 commit；提供 `.gitignore` 及去敏範例 `local.example.yaml`。每台電腦自己的 `local.yaml` 存資料集、GPU、cache、checkpoint 根目錄及 HF repo（不含 token）。Python/CUDA/driver/依賴版本、GPU、OS 保存至 run provenance；同方法跨機不能直接比較 latency。

## 8. Agent 工作與三態認領（強制）

`TODO` 未認領，`RUNNING` 已認領且未完整驗收，`COMPLETED` 全部必要成果已驗收。只有16個正式模型 ID 可作常規模型任務；不設 EVAL/HF/EFF/REPRO 子任務 ID。專案級歷史匯入/稽核/圖表/報告可由組員或 Agent 分工，記 project checklist，不混入16個模型分母。phase 表示 ready/archive_pending/blocked/retry_pending/preflight/training/paused/retrieval/efficiency/uploading/verifying；stale 是標記不是第四狀態。已存在 E120 時依證據從缺失步驟恢復，不開新訓練。

```yaml
id: C-F-E6
model_id: M04
status: TODO
phase: ready
priority: P1
owner: null
lease_id: null
run_id: null
heartbeat_at: null
current_epoch: null
target_epoch: 120
blocked_reason: null
config_sha256: null
split_sha256: null
code_commit: null
completion_checks:
  code_config: false
  training: false
  plain: false
  alpha_qe: false
  reranking: false
  efficiency_local: false
  efficiency_canonical: false
  diagnostics_applicable: null
  hf_weights: false
  reproducibility: false
  synced: false
  verified: false
```

以上是 schema 示例，不能冒充真實進度。canonical state 為遠端 `registry-state` branch，每個 ID 一個狀態檔。main 只保留靜態 specs 及自動生成的狀態鏡像。CAS：fetch 最新 tip → 檢查 TODO/enabled/owner、實際依賴及 inventory → 建 unique lease/run → 基於該 tip commit → non-force push → 再 fetch 驗遠端 owner/lease。non-fast-forward 必須重新檢查，不能 merge 覆蓋；已被領取即挑別組。只有成功確認後可啟動正式 GPU 工作。Issue/README 勾選不是鎖。遠端真實雙客戶端 race test 最多一個勝出，隔離 test ID。更新、發布及 finalize 均核對 lease。禁止 force-push。

Agent 預設在組員啟動並授權的工作時段內連續執行：先已有成果匯入、P0 JX8/PV4/Full/Frozen 核心，後 P1 PV8/E6/E7；同台預設一次一個訓練 run，可自行安排純 CPU 工程工作，無需逐項請示。發現 blockers 選其他 ready 工作。沒有持續運行的本機程序、電腦關機、或未授權時，不能宣稱會自動背景完成。組員可指定單一任務或停止。首次啟動讀 AGENTS、PROJECT_RULES、PLAN、PROTOCOL、local config，核對 remote、身份、硬體、dataset、已有成果及遠端狀態，再 claim。

每5 epoch 或15分鐘 heartbeat（長評估同樣每15分鐘），記實際 progress 與時間；24小時未更新標 stale，不自動搶占。關機先存 checkpoint、paused；Crash 保存 log、最近可恢復 checkpoint；網路斷線保留本機資料，不另行認領，恢復時核對 lease。移交需兩組員確認原進程停止、權重可取得及 lease 轉移；不得僅憑 heartbeat 過期搶工作。失敗可由 owner/授權組員釋放回 TODO/retry_pending 並保留 run history。resume 核對 config/split/init/code/optimizer/scheduler/scaler/RNG/sampler/step；整 epoch 恢復不冒充 mid-step。重跑用新 run_id，禁止覆寫已驗收成果。若暫時缺 canonical benchmark，可保留已完成階段、標待統一測量並依 CAS 釋放為 TODO/blocked（保留 run_id 及已完成 checks），釋放 GPU 去做下一組；任務仍未 COMPLETED，後續補齊時重新認領原 run 並核對 lease，不造成其他模型等待。

### 8.1 同一模型任務的端到端工作流

1. `preflight`：lock config/split/權重來源，真實 GPU smoke（AC/AMP、物理 batch、有限 loss/gradient、Frozen 等）。若合格既有 run 已存在，匯入並驗身份，不重訓。
2. `train`：固定 E120，禁止 official test hook，包括最後一個 epoch/iteration 自動評估。保存完整本機 resume checkpoint 及 E120 hash。
3. `final-eval`：訓練程序退出，提交已鎖定的 E120 allowlist（run ID、config/split/evaluator、weight sha、全部三種方法與 protocols）。同一 owner 可直接從已核驗本機 E120 strict load；不須先上傳又下載。提取 Query/Gallery 一次，分別執行 Plain、αQE、RR，固定參數與 §6 評估；不依分數決定是否執行其他方法。feature cache 綁定模型/checkpoint/evaluator/split/preprocess hash。已有合格同權重結果直接復用；缺哪種/哪個 protocol 補哪個，評估不更新參數。
4. `efficiency`：同一流程計 Params/GFLOPs/本機 latency/VRAM/訓練時間/後處理成本；按 §6 在指定共同 GPU 補齊正式 latency/overhead。相同 architecture 的理論 Params/FLOPs 可在證明等價後引用共同測量（Frozen trainable params 仍個別列），必要的每模型正式效率 record 不可缺。跨機時間各自標 hardware，不能混成公平比較。共同 benchmark 為專案級補測入口，不是16個額外 claim。
5. `upload`：公開 E120 權重與 §9 manifest，匿名完整下載/hash/strict load 驗證；上傳與評估順序可為工程效率調整，但全項必要。已發布同 hash 直接引用。HF 失敗只補上傳；無權限不稱完成。
6. `verify`：完整 code/config/數據、適用單模型診斷、HF、重現檢查，push 至指定 repo，中央索引與 README 自動更新；跨模型圖與分析列專案 checklist。只有所有本模型 required checks（含 canonical efficiency）通過才標 COMPLETED。訓練跑完不等於完成。

**跨機補做**：若另一 Agent 接手已有 E120 模型，必須先確定原 owner 停止並正式轉 lease；查 manifest 已在遠端，repo public/non-gated、固定 revision、檔案與 SHA256/bytes/epoch/config/split/model run 一致，`hf_hub_download(..., revision=<commit>, token=False)` 實際匿名下載與 hash、strict load；不得拿舊本機私人權重冒充。無 HF 或 hash 不符就記 blocker，不重訓；由原 owner 補發布或組員批准合法交接。首次發布及跨機乾淨重現要用空 cache 真下載；後續驗證合格 cache 可用但先確認公開存取性與 hash。若權重缺失先尋原檔，僅無法恢復且研究者確認才重訓必要模型。純歷史歸檔不依賴 HF。

所有正式執行入口（run.py、train.py、evaluate.py、notebook、repair、resume）統一 guard，不留繞過 test firewall、lease、config lock 的 Agent 路徑；老師唯讀重現模式另提供 `reproduce`/download/evaluate，使用固定 public artifact、自己的輸出目錄、只讀 repo、不需寫權或 claim、不寫正式 registry、不改研究設定。此區分避免老師無法重現。

### 8.2 權限分級與規則保護

- **硬性不可擅改**：課程規定、已批准16模型與研究變因、固定超參數/seed/loss/sampler/split/Frozen/AC/AMP/epoch、E6/E7、test firewall、後處理與效率口徑、主要結果口徑、權重公開與驗收要求、歷史原始數據、權限邊界。AGENTS.md、PROJECT_RULES、protocols、驗收 tests 的科學規則不得被 Agent 修改以放寬檢查。變更需組員明確批准、docs/DECISIONS 版本化、列影響與既有 run 相容性，再更新 lock 與 README。
- **受控工程修改**：bug/環境/路徑/IO、AC/AMP 相容性、等價效能優化、feature caching、CLI、CI、schema、文件生成。保證數學與研究定義不變，先測試、留 commit/diff、必要時隔離新 run；若會改訓練數值語義、資料/梯度/precision 或公平性則先報研究者，不自行批准。
- **自主執行**：環境安裝、排程、claim、續訓/失敗重試、結果整理、合法 HF 上傳、git 同步、圖表、報告素材。無須每次人員批准。禁止私自邀請成員、分享 token、刪資料、向舊 repo push、任意擴張任務。使用受保護 main（或 PR）及受控 registry 分支；CI 檢查規格 hash/allowed changes，不能聲稱僅靠 AGENTS.md 就技術上不可繞過。

## 9. Hugging Face 權重方案（暫定，可由組員調整）

優先一個共用 HF Organization＋公開 Model Repository（名稱/namespace 由組員確認），兩人分別使用自己有寫入權限的 HF token。`pip install -U huggingface_hub`、`hf auth login`；不得將 token 寫入 repo/log/config，禁止共享 token。GitHub collaborators、HF 成員與角色由組員手動授權。若組織尚未建立，可經組員批准使用一個或多個有合法權限的公開 HF model repo；統一 manifest 抽象 repo_id，不硬編 namespace。老師無須登入、無需 GitHub 寫權即可下載。公開前核對 ViSA/PersonViT/資料集衍生權重發布許可；無合法散布權時記 blocker，不擅自發布，交組員決定合法替代方式及修訂。不可猜 repo URL 或宣稱已上傳。

```text
<public-hf-model-repo>/
  CARGO/M01/<run_id>/model.safetensors
  CARGO/M01/<run_id>/config.yaml
  ... M02/M03/M04/M05/M06/M07/M09
  LAGPeR/M01/<run_id>/model.safetensors
  ... M02/M03/M04/M05/M06/M07/M09
```

正式16組只發布各自指定 E120 完整推論 state_dict（含 Frozen 完整 encoder、buffers、必要 head 與配置）；safetensors 優先，若不能等價匯出採純 state_dict `.pth` 並說明。不得任意 FP16/量化縮小或刪除必要 tensor；safetensors 本身不保證壓縮。驗證原 checkpoint vs 匯出權重輸出一致（同精度、固定輸入）。本機 resume checkpoint 保留 optimizer/scheduler/scaler/RNG 等及中間 epoch；不要求公開。歷史 Pilot/validation 不需要權重、不刪已有本機檔。外部預訓練來源提供官方連結、hash 與合法轉換指令，不無權二次散布。

`weights/manifest.json` 每條記 `experiment_id, model_id, dataset, run_id, epoch, repo_id, revision, path, bytes, sha256, format, code_commit, resolved_config_sha, split_sha, init_weight_sha, source_license, verification_timestamp, anonymous_download_verified, strict_load_verified, forward_equivalence_verified`，若配置另存 HF 亦記 revision/path/hash。revision 必須為不可變 HF commit SHA，不使用 main/latest 作正式連結。首次發布後使用 `token=False`、空 cache 實際完整下載、SHA256、strict load、固定輸入 forward；不能只 HEAD 或用 owner token。禁止覆寫已驗收文件，同 hash 可引用；共享 HF repo 同時提交不同模型目錄，檢查最新 revision、不覆蓋他人檔案，必要時重試提交。上傳與 finalize 前核對 lease。若切換儲存方案，保留舊 manifest 歷史，重新核驗新 immutable artifact；不改研究數據或權重 hash。

README Model Zoo 用 manifest 生成每模型 CARGO/LAGPeR 的可點擊下載（`https://huggingface.co/<repo_id>/resolve/<commit>/<path>`，正確 URL encode）與 model page、size、簡短 SHA、reproduce 命令；未驗收顯示 Pending，不造 URL。`scripts/download_weights.py --dataset CARGO --model M06`、`--all`，以 manifest 實際匿名下載並校驗；提供老師不需 claim 的 eval 命令。所有命令為施工要求，不是已存在腳本。

## 10. 中央資料 schema 與驗收

raw metrics 每筆至少含 `experiment_id, model_id, run_id, group_ids, dataset, split, protocol, epoch, global_step, seed, postproc, rank1_pct, map_pct, n_query, n_valid_query, n_gallery, code_sha, resolved_config_sha, split_sha, checkpoint_sha, evaluator_sha, hardware_id, source_kind, verification_level, timestamp`。複合鍵 `(experiment_id,run_id,split,protocol,epoch,postproc)` 唯一；百分比0..100，保留原精度、顯示兩位小數；缺值 null/NA，不以0替代。Published/TA、historical validation、legacy reported-only、正式 test 分開，禁止混表。Loss、LR、step、epoch、GPU、時間、resume/錯誤保存 raw train logs。歷史分 VERIFIED/IMPORTED/REPORTED_ONLY/MISSING，不假造缺失數據或要求權重；重現能力未證實如實標記。

Efficiency schema：`run_id, weights_sha, params_total, params_trainable, params_inference, gflops, gmacs, flops_definition, unsupported_ops, view, hardware, dtype, batch, resolution, warmup, repeats, n_timed, latency_median_ms, latency_mean_ms, latency_p95_ms, throughput, memory, measurement_code_sha, postproc_cost`；canonical/local 分開，保存原始 timings、GPU/CPU、precision、成本單位。已有合格效率資料直接引用。模型任務下可分 attempts/protocol results，但中央正式資料只有一個批准 run 的一組權重，不按 test 分數選。原始輸出不覆寫；修正解析錯誤附舊值及變更原因。

完成條件：固定 E120/total steps、無未解決科學 blocker、可執行完整訓練及評估 code/config/commit/split/init/evaluator hash、48方法矩陣對應本模型的所有必要 protocol、效率三必報指標與 overhead/必要輔助值、適用診斷、公開 HF 下載及重現證據、遠端原始結果、README 自動索引全部通過。共同硬體效率未完成時不得顯示正式效率已完成。專案級跨模型圖、報告和提交另有完整性表，不影響已齊全單模型的 state。`collect_results` 生成四張 master CSV、差值及表格，核對來源 hash、重複鍵、缺值、group matching、資料洩漏、checkpoint 與 HF 一致性。禁止手填 master/README/report 數字。

## 11. README（人類可讀的完整研究首頁）

README 是公開研究導覽與當前成果，不是 Agent 工作契約。中文、清楚 TOC 與相對連結，開頭說明研究問題、原論文、截止日期及最新狀態時間/commit；進度表與主結果放前面以便一眼查看。其餘章節：原始與改進方法圖、完整16模型設計/群組/控制變因、完整超參數（含兩資料集 baseline batch/instances/IDs、Top-K=2、官方差異、LR/warmup/steps、AC/AMP、E6/E7、Frozen 範圍、後處理與效率設定）、結果、歷史研究、Model Zoo、重現 Quickstart、引用、report/ 入口連結。不可把 AGENTS.md、CAS/lease/schema、內部指令或論文資料包全文塞入 README。研究方法與設定可以詳列，Agent 規則另存。

必須自動產生下列人類表格，空格標 `—` / Pending，不造假，若尚未核實 baseline 值用「待核實」。

| 表格 | 欄位/範圍 |
|---|---|
| 總進度 | 完成/16、TODO/RUNNING/COMPLETED、百分比、最後同步時間 |
| CARGO/LAGPeR 各自進度 | M01–M07/M09、模型名、負責人（公開 alias）、Epoch/120、Plain/QE/RR、效率、HF、整體狀態、阻礙簡述 |
| 正式 Plain 主表 | Published、TA另列、8模型，各官方 protocol R1/mAP；CARGO ALL/AG/GG/AA，LAG AG/GA/GAG |
| 消融表 | Backbone/Expert、E6/E7 2×2、Frozen 2×2 fine-tune vs frozen；同口徑差值與限制 |
| 後處理 | 全16模型三方法，各 protocol R1/mAP、相對 Plain 百分點及成本，獨立於主表 |
| 效率 | Params/Trainable/GFLOPs/Latency/VRAM/時間、共同硬體與本機區分 |
| 歷史 | 所有既有 val/Pilot 的真實數據、來源與可信度，與正式 test 分開 |
| Model Zoo | 每模型兩資料集 E120 下載連結/驗收/大小、重現入口 |
| 專案完整性 | 資料稽核、跨模型圖、共同 benchmark、report package、提交等完成狀態 |

示例表頭（僅形式，不是實際數值）：

| 模型 | 訓練 | Plain | QE | RR | 效率 | HF | 完整 |
|---|---|---|---|---|---|---|---|
| M01 | 待盤點 | — | — | — | — | — | 待驗收 |

| Model | ALL R1/mAP | AG R1/mAP | AA R1/mAP | GG R1/mAP |
|---|---|---|---|---|
| M01 | — | — | — | — |

README 由 canonical registry snapshot + protocols + results + weights manifest 自動生成；允許人工編寫方法導引的靜態區塊，數字區塊用標記自動重建，CI 驗證 deterministic。main 若需 PR，展示快照時間/commit，不把舊頁說成即時。不得手動修改狀態使其看似完成。Quickstart 面向老師：clone、環境、合法取得資料、下載公開權重、reproduce 命令及預期輸出；無需 Agent token、lease 或寫權。Agent 內部 claim 指令在 AGENTS 或操作文件，不在首頁正文。

## 12. 最重要的最終產物：給 ChatGPT 的完整報告資料包

`report/REPORT_DATA.md` 是詳細中文研究事實集，不是正式八頁論文，也不是簡短 summary。**盡可能完整、具體、足以讓不曾看過 repo 的 GPT 寫出整份 CVPR 報告。** 不壓縮重要資訊，不以「詳見程式」代替實際說明。由 raw data、規格與真實程式產生數據及追溯資訊；方法敘述需按實際 code 核對。Codex 不寫正式論文、不自行誇大研究貢獻。

必須包含以下內容與詳細程度：
1. 專案題目、研究問題、課程要求、作者欄位（待兩人提供）、貢獻分工、source repo/official commit/本組 final commit；清楚列出哪些為外部既有、哪些為本組實作。
2. 研究背景及動機：aerial/ground 視角差、遮蔽、光照、縮小 crop 等問題；ViSA 原方法的動機與限制；引用具 Year/Venue/DOI/URL/完整 BibTeX（不編造論文）。PersonViT 預訓練來源及目標、為何研究 8→4 experts、後處理角色。
3. 原始 ViSA 完整架構：輸入、patch/stride/grid、CLS/view token、VAB invariant/specific 計算、ETGM 每組 experts、router input/top-k/weight、expert 結構、token aggregate、GCN top-k 與共享方式、DLFM attention/FFN、輸出 embedding、所有 loss 公式/權重/reduction。張量形狀逐模組；明示 paper vs code 差異及來源，不憑記憶補出公式。至少一張可編輯 SVG 資料流圖，從真實架構生成。
4. Proposed 逐項與原版對照：預訓練更換及轉換、每組 experts 8→4、E6/E7 固定聯合模組與 Full 資料流、其他架構保持、pretrained LR policy、訓練的 param groups、Frozen 的精確凍結 tensor/可訓練清單、初始化及 hash；推論後處理 αQE/RR 原理與公式（獨立，無新增 train loss）。方法圖及 before/after table。
5. CARGO/LAGPeR 資料集統計：官方來源、真實 train/query/gallery ID/images/cameras/views 數、split 名單 hash、pilot 2250/250 規則、每 protocol query/gallery/有效 query 與排除條件。不能用 5000/4231 benchmark 總 ID 當 train ID。官方 AG 單向與 paper 標示差異；測試防護與舊實驗 audit。
6. 完整 Implementation Details：每群組 fixed values 及 allowed variables、所有 effective model/solver/data/eval 超參數、epoch/batch/instances/steps/warmup/optimizer/LR factor/scheduler/WD/clip/augmentation/AMP/AC/seed/環境與 GPU，差異理由；官方 config vs 團隊 override；每 run 的來源及對應檔案；同一模型 run ID、各方法結果來源、實際權重 hash/HF revision、執行人與評估環境。
7. 主結果：兩資料集完整 published/own reproduction/PV4/Full plain R1+mAP，全部 protocols；PV8 formal Expert 對照，Frozen PV8/Full 對照，TA 參考另列。以百分點報差，不混 val/test，明示不公平跨群組比較的限制。最佳值/次佳值格式可以生成，不能選擇性省略變差協議。
8. 消融：已有 C Pilot JX LR1 vs LR.2、JX vs PV 同 LR、PV8 vs PV4 的可驗證成對證據（缺失則明示，不補訓）；正式 PV8 vs PV4、兩資料集 PV4/E6/E7/Full 2×2、Frozen；完整 metrics、訓練曲線（若實際取得）、原始證據與有效比較的限制。不把探索的負結果冒充主要貢獻或將 20-epoch val 當 120-epoch test。
9. 效率：全正式模型 Params（total/trainable/inference）、GFLOPs/GMAC、Latency、環境、測量原始數據、mean/median/std/P95 可取得者、後處理額外成本；分析為何固定 top-k 時 Expert 減少可能僅省參數。CARGO 原兩種參數口徑需解釋，不混用；不同 GPU 不直接相減。訓練時間/VRAM 若有則另附。
10. 後處理附表：兩資料集共16個模型 plain/αQE/RR 的 R1/mAP 全協議、參數、同模型相對 plain 的百分點差值與成本；正文優先 baseline/final，完整數據留在報告資料包；不把 RR 或 αQE 當主模型勝過論文的無條件證據，保留失敗與劣化。
11. 定性研究：成功/失敗圖、相同 query baseline/final 對照、每個圖 caption/協議/排名/真假配對、夜間等失敗分析、實際統計和引用 run ID。不可捏造原因（推測須標推測）。
12. 歷史失敗／未採用方向：PCL、expert input fix、光照 L1/L2/L3、TTA、centering、Depth 可行性等按已有結果整理；Depth/B3、Semantic Token Masking 是 future work，不宣稱納入 final 或追加任何效果數據。若未完成，不補寫結論。
13. Discussion、Limitations：每個結論逐一連到數據 row/run ID；區分權重、LR、架構與後處理，不宣稱統計顯著；小 query 數、資料偏差、外部預訓練、模型成本、單 seed、既有 test 歷史不確定性。列出所有待補缺口和限制，不隱藏。摘要寫作素材提供可驗證的主要數字及研究貢獻，不生成正式論文。
14. Reproducibility：全新 clone、環境建立、資料集取得／合法使用、下載權重、SHA256、train/eval/efficiency/visualization commands、每 run commit/config/split/init/HF revision、最終重現測試結果。書面格式依 §2；正式 PDF 最終由人員與 GPT 完成。

另在 `report/` 分檔保存 RESEARCH_MOTIVATION.md、ORIGINAL_ARCHITECTURE.md、PROPOSED_ARCHITECTURE.md、IMPLEMENTATION_DETAILS.md、DATASET_STATISTICS.md、EXPERIMENT_DESIGN.md、MAIN_RESULTS.md、ABLATION_ANALYSIS.md、FROZEN_ANALYSIS.md、EFFICIENCY_ANALYSIS.md、POSTPROCESSING.md、HISTORICAL_RESEARCH.md、FAILURE_ANALYSIS.md、LIMITATIONS.md、REPRODUCIBILITY.md；REPORT_DATA.md 為完整入口及詳細事實集。不得將報告資料包正文寫入 README。另輸出 `report/references.bib`、`report/tables/` 下原始可機械讀取 CSV/JSON 及可供 LaTeX 的表格、`report/figures/` 下實際可合法分享圖、`figure_manifest.json`（每張圖 caption、source run、hash、用途、權限）、`provenance_index.json`。`REPORT_PACKAGE.zip` 至少包含完整 REPORT_DATA.md、reference bib、上述表格、實際 SVG/PNG/PDF 圖檔、provenance index、精簡必要 config 摘要。相對連結在 ZIP 內要可解析，不依賴本機絕對路徑。報告包附缺失清單、生成時間、commit、SHA256；若圖片不可公開，提供經授權的私下報告包，公開 repo 不含受限內容。最終只需把 ZIP 交給 ChatGPT，即可撰寫正式書面報告，不需重新尋找模型資料。簡報由組員自己製作。

## 13. 初始化 Codex 施工及驗收

1. 核對 `git status`, `git remote -v`, `git rev-parse HEAD`，保護原 repo、正在訓練的 run 與本機 checkpoints。clone/read 上游（只讀），鎖實際 commit，盤點指定本機目錄及同學成果。`docs/INITIAL_AUDIT.md` 列每個正式 ID 的 raw/code/config/weight/test evidence、差異、缺失、owner、是否可復用；歷史所有實驗另索引。舊 README 數字不能當重新執行證據。若目標 repo URL/授權缺失只做本機施工，不 push 舊 repo。
2. 建 §7 目錄、AGENTS/PROJECT_RULES/PLAN/PROTOCOL、docs/COURSE_QA/SOURCES/DECISIONS、fixed machine-readable protocols/allowlist、16模型入口、registry-state、project checks。鎖 CARGO/LAGPeR baseline 各自 batch/sampler；Expert Top-K=2，AC/AMP 全開。E6/E7 依附錄，測試原版路徑及實際解析配置。既有 history 完整匯入，歷史權重不是必要項。不為新 repo 空白重訓全部。
3. 實作 CLI（名稱可等價但要文檔一致）：`workspace.py list [--ready]`, `claim --id/--auto`, `run-next`, `run --id`, `repair --id`, `resume --id`, `heartbeat`, `release-claim`, `preflight`, `train`, `final-eval`, `efficiency`, `upload`, `download`, `verify`, `collect`, `sync`, `report`, `finalize`。`run` 從 claim 到 end-to-end；`run-next` 自動挑 ready 並依已授權模式連續執行；`repair` 計算缺口，只補缺項，無權重且尚未查清時不能開訓。各入口 help/dry-run、非零 exit、清楚 blocker。read-only `reproduce`、`download_weights.py --dataset ... --model ...`、`benchmark.py --missing` 為老師/共同 benchmark 提供入口。實作實際程式，不能只建立 README 占位。對外重現不要求寫 repo/claim；正式 Agent 寫入入口要 guard。
4. 真實 GPU preflight：dataset manifest、pretrained 原始/轉換 hash/keys、GPU/CUDA/AMP/AC、tensor shapes、forward/backward finite、loss/optimizer groups、各自 baseline physical batch smoke（8E、Full、Frozen）、FROZEN hash/gradient、原版等價、全部 protocol。smoke train-only，不產生選模分數、正式重新初始化。無 GPU 記 blocker，禁止聲稱通過。
5. CI：輕量 GitHub Actions（不用 hosted runner 訓練120E）；schema、恰好16 ID/no M08、禁止新增 Pilot、同資料集 batch/instances/sampler lock、兩資料集 top-2/AC/AMP、allowed_diff、E6/E7 unit tests、Frozen、test firewall 含最後 epoch hook、split/hash/duplicate/metrics、resume identity、規則保護、狀態 transition、Git CAS 真實 race、不同 ID 的輸出隔離、已有 E120 repair 不重訓、合併流程在訓練後自動跑三種 eval/效率、缺一項不 finalize、同 owner 本機 E120 allowlist 合格才可 eval、跨機缺 HF/private/gated/hash mismatch/不可匿名下載阻止評估、匿名 public fixed revision 可重現、read-only 老師入口不需 lease、history 無權重不阻擋、README/master/report deterministic、secret/large-file scan、不可公開原圖。真實遠端 CAS 及 HF 下載須實測（小合法 artifact、隔離正式狀態）；只跑 mock 不能稱實測通過。測試不能為讓不合規 run 通過而放寬。
6. 初始化提交/PR 到正確新 repo，公開 README 完整人類導引、模型進度與真實表格；提供 Agent 指令於 AGENTS/docs；實際測試證據/未完成 blockers 列 `docs/INITIAL_AUDIT.md`。組員設定 GitHub/HF 權限，兩 Agent 依規則自主運行，不需逐次分配。
7. 後續每個模型一體化執行 §8.1，已有成果只補缺口。P0 優先 JX8/PV4/Full/Frozen，P1 PV8/E6/E7；必要時基於硬體 readiness 選其他可做項，不能重複認領。每組完成後 push raw、HF、registry、README 與 report 素材；共同 GPU benchmark 只補 canonical 缺失項。資料與模型全部到齊後整合4診斷、7協議圖、報告資料包。
8. 乾淨 clone：另一組員依公開 README 建環境、合法資料、匿名下載 fixed revision/hash/strict load；至少實際重算兩資料集 JX8/PV4/Full 六個主模型完整協議，其他正式模型驗證可下載/strict load/可執行 train 與 eval（按可用資源重算，不能宣稱未執行已重現）。歷史 Pilot 只核對 code/config/data provenance，不強求重新 eval 或權重。固定 evaluator/weight/split，兩位小數成績差超0.01 pp 時查 precision/硬體/ties、記差異；不挑分數、不直接改原數據。完整重新訓練不是 checkpoint eval + smoke，須明確區分。
9. 最終 release：組員查驗 REPORT_PACKAGE.zip，GPT 撰寫正式 CVPR 論文、組員製作簡報。固定 submission tag（例 final-submission-2026-12-16，不覆寫）與 GitHub release、HF revision、hash；正式 PDF 經人員確認後提交。未完成報告/簡報/繳交不得打勾，不宣稱已向課程提交。若缺必要成果明示限制，由組員決定，不造數。

## 14. 截止日與資源安排

截止 2026-12-16，內部目標（非老師規定）：11/28–29 初始化及盤點；12/10 前盡量完成必要訓練，12/12 前整合評估/共同 benchmark/圖與報告素材；12/13–15 乾淨環境驗證、論文與簡報。兩台機器各自實測 baseline physical batch（CARGO256、LAG 暫128、依 §4.1 核實）及 step time/epoch 數，重新估工時；不得以過去 B256 工時硬套 LAG 或承諾完成日期。OOM 先工程修復 AC/AMP/釋放 tensor，不改 batch/accumulation；仍失敗就 blocker。已完成模型缺評估/權重只補項。趕期限不可擅自減 epochs、取消 required 評估或 Frozen、改 split 或用 test 選模；真的有缺口交組員批准研究修訂並保留不完整狀態。初始14組剩餘訓練僅假設 C-R0/PV4 合格，非實際盤點結論。

## 15. AGENTS.md 可直接移植的契約

你是研究執行 Agent。先讀 PROJECT_RULES、EXPERIMENT_PLAN、EXPERIMENT_PROTOCOL、本版 spec、目標模型 config 與遠端 registry-state。你可自主排程、認領、安裝環境、修復不改科學語義的工程問題、續訓、評估、測量、同步、上傳合法公開權重與整理素材；不需每次請示。但不得自行改研究與課程規則、16模型矩陣、baseline batch/sampler、Expert Top-K=2、AC/AMP、E120、seed、LR、Loss、Frozen 範圍、E6/E7、test firewall、驗收標準、後處理、公開權重規則，不得透過修改規則/CI 讓不合規 run 通過。所有科學變更需組員批准與版本化記錄。禁止新增 Pilot、M08、內部消融、Depth/Mask 等淘汰方向。保護舊成果、原始日誌、資料及 token；不 push 舊 repo、不 force-push、不公開受限資料、不造數。

每次讀最新遠端狀態，先查既有成果，不與他人重複；CAS 認領成功才執行正式模型。單一模型任務含 E120、Plain/αQE/RR、效率、適用診斷、公開 HF、重現及同步驗收；缺項用 repair，絕不為缺評估重訓。訓練期間禁讀 official test；鎖 E120 與全部評估方法後可用自己的核驗本機權重，跨機補做須轉交 lease 並匿名下載驗證 HF。全部必要 checks 通過才 COMPLETED。每5 epoch 或15分鐘 heartbeat，stale 不可搶占；失敗保留證據。歷史 Pilot 只歸檔 code/config/split/log/metrics，不要求權重或補訓。報告數據由 raw 生成；README 給人看，完整進度、成果、實驗、超參數、下載與重現；Agent 內部指令另存；GPT 論文素材在 report/ 和 ZIP。HF 組織/單 repo 為暫定配置，變更需組員批准，統一 manifest 與公開匿名下載標準不變。

成功條件：兩位組員把新 GitHub 交給本機 Codex，無須再解釋研究背景即可按固定規格工作；老師可直接從 README 理解研究、下載公開 E120 權重、重現結果；GPT 可依獨立報告資料包撰寫正式論文。遇不可解 blocker 留真實狀態、可用成果及最小待決事項，轉做其他已批准工作。

## 附錄 A：E6 SRCPS 固定實作規格

來源：2026-11-28 E6_SRCPS_Implementation_Spec.md 的最終 SRCPS 設計，非 Human Parsing 版本。以下僅移植實作條款。E6 只作完整開關；禁用時直接原 selector；啟用時 λ=.10、SPE β=.03，不做內部消融。

### A.2 架構與唯一變因

```text
RGB → VAB / PersonViT E240 → Patch features + ETGM semantic tokens
                               ↓
DLFM 原始相關性計算（INV、SPE，各自原始聚合方式不變）
                               ↓
INV 原始 Top-48 → A 補選 16 → INV 最終 64 個索引
                               ↓（只傳遞索引／布林 membership）
SPE 原始 Top-48 → A+D 補選 16 → SPE 最終 64 個索引
                               ↓
原始 gather → 原始 Shared GCN → 原始 DLFM attention / FFN / fusion
                               ↓
原始 embedding / BNNeck / loss / optimizer
```

選取順序只限制索引產生，不要求 INV 先完成 GCN 或 Attention。SPE 的前 48 個由 SPE 自己的原始排名決定，完全不受 INV 懲罰。兩個分支可選到同一 Patch，不做互斥或硬性重疊率限制。

| 項目 | INV | SPE |
|---|---:|---:|
| 原始高分保留 | 48 | 48 |
| 改進補選 | 16 | 16 |
| 候選原始排名（1-based） | 49–96 | 49–96 |
| 局部冗餘懲罰 λ | 0.10 | 0.10 |
| 跨分支重疊懲罰 β | 0 | 0.03 |
| 空間核 σ | 1.0 grid unit | 1.0 grid unit |
| 最終 Patch 數 | 64 | 64 |
| 分支內索引重複 | 不允許 | 不允許 |
| 跨分支重疊 | 允許 | 允許 |

新增可訓練參數：0。不得改變 GCN 輸入尺寸、建圖、權重、原始分數用途、Attention、FFN、fusion、embedding（預期底座 1536 維，需實測核對）或 Loss。

### A.3 原始分數、排序及座標

#### A.31 原始相關性

先定位底座 DLFM 中產生 INV/SPE cosine score 及 Top-64 的實際函式，記錄檔名、行號、tensor shape、token 聚合、排序與 gather 規則。不得假設使用 max/mean 或重新設計語意查詢。`raw_inv`、`raw_spe` 指底座真正用於排名的每圖每 Patch 分數，shape 預期 `[B,N]`，若原始流程有有效 Patch mask 必須沿用。

新增選取邏輯使用每圖、每分支獨立的相關性正規化：

```text
R_i = (raw_i - min(raw)) / (max(raw) - min(raw))
```

範圍以該圖該分支全部有效 Patch 為準；不得跨 batch、跨分支或跨影像做 min-max。這是將先前確認的 0–1 尺度具體化的工程預設，固定不調參。以 FP32 計算；若分數近常數（range <= 1e-8），直接對該分支使用原始 Top-64，不利用無意義的微小數值差異製造排名。遇非有限分數時依附錄 A.6處理。

原始 raw scores 如仍用於後續特徵加權等運算，必須保留原 tensor、dtype、autograd 及原用法；新正規化與懲罰分數只用於索引選取，不直接輸入 GCN，不替換原始 cosine 權重。

#### A.32 原始 Top-48 與候選集

必須先取得底座原始 Top-64 結果作為回歸參考，前 48 名保護集合須依原始排名定義。若原始 topk 回傳未排序，先核對其規則；保護集合指原始分數排名前 48，而非任意未排序輸出的前 48 個。正常無 ties 時前 48 必須與原始 Top-64 的最高分 48 個一致。

候選範圍固定原始分數第 49–96 名；不得按每次補選的動態分數重新擴大候選池。若 N<96 則截斷到 N；若有效 N<64 則視為不符合底座契約，停止並報錯，不偽造索引。相同分數的決策必須可重現，優先原始排名，再以索引做穩定 tie-break；邊界 ties 要保護原始 Top-64 成員優先。λ=β=0 必須直接呼叫未修改的原始 selector，不依賴自製排序模擬它。

#### A.33 Patch 網格座標

由實際 patch embedding/grid 與 token flatten 順序得到每個 Patch 的 `(row,col)`，以 grid unit 為距離單位，非像素距離。不得硬編碼 21×10 或假定固定 N。核對 CLS、view、其他額外 token 不會進入 patch 候選；驗證水平、垂直相鄰距離為 1，對角距離為 sqrt(2)。若 INV/SPE 用不同 local tensor，需核對兩者索引對應相同原圖 grid；若無法確認，禁止直接以 index equality 當成重疊，先修正映射或回報阻塞。

### A.4 方案 A：分支內局部冗餘抑制

使用該分支原先送入 gather 的候選 Patch 特徵 `f_i`，不新增特徵投影或改用其他 backbone layer。若 INV/SPE 共用原始 local features，則可共用其相似度矩陣；若原底座使用不同特徵，必須各自計算。

```text
K(i,j) = max(0, cosine(f_i, f_j)) * exp(-||grid_i-grid_j||²/(2σ²))
D_i(P) = max_{j ∈ P} K(i,j)
Score_A(i) = R_i - λ * D_i(P)
```

`K` 為非負且不超過 1。以 FP32 正規化 features，採安全 epsilon，零向量 cosine 定義為 0。每選一個候選後更新已選集合 P，並增量更新其餘候選的 D。此方式只有特徵相似且位置接近時才施加較大懲罰，不會因遠處兩個 Patch 類似而施加同等懲罰。

INV 從固定前 48 名開始，逐次取 Score_A 最高的尚未選取候選，直到補滿 16 個。候選必須維持原始 rank 49–96 內。不得強制所有補選都與原始 Top-64 不同；原始第 49–64 名仍可再次勝出。

### A.5 方案 D：INV 優先、SPE 輕微互補懲罰

先完整產生 INV 64 個索引，形成 per-image membership mask。SPE 固定前 48 名不變，補選才引入：

```text
C_i = 1 if i in INV_final_indices else 0
Score_AD(i) = R_i - λ * D_i(P_spe) - β * C_i
```

`β=0.03`，只懲罰完全相同的原圖 Patch 索引。不得懲罰 INV 鄰近區域，不得加入 INV 特徵相似度懲罰，不得使用 hard exclusion。C 在 SPE 16 次補選期間保持不變，D 隨 SPE 已選集合更新。

例如：候選 A 的 R=.96、D=.20、C=1，得分 .91；候選 B 的 R=.92、D=.20、C=0，得分 .90，因此 A 仍勝出。重疊不是錯誤，只有在候選分數接近時鼓勵互補。

### A.6 參考演算法與工程實作

以下是語意參考 pseudocode，不是直接覆寫底座的程式。請依原始 tensor 介面實作並測試：

```python
# 原始 forward 的 cosine 計算保留
raw_inv, raw_spe = original_score_computation(...)

# 只對索引計算使用 detach/no_grad，且關閉 autocast 使用 FP32
with torch.no_grad():
    if lambda_local == 0 and beta_cross == 0:
        idx_inv, idx_spe = original_selectors(raw_inv, raw_spe)
    else:
        idx_inv = select_branch(raw_inv, inv_local, grid,
                                keep=48, extra=16, rank_end=96,
                                lam=0.10, sigma=1.0,
                                cross_membership=None, beta=0.0)
        inv_mask = indices_to_membership(idx_inv, N)
        idx_spe = select_branch(raw_spe, spe_local, grid,
                                keep=48, extra=16, rank_end=96,
                                lam=0.10, sigma=1.0,
                                cross_membership=inv_mask, beta=0.03)

# 必須離開 no_grad 區塊：保持原始 gather 與後續 autograd
inv_selected = original_gather(inv_local, idx_inv)
spe_selected = original_gather(spe_local, idx_spe)
# 接回原始 GCN/DLFM forward，不更動原始 weighting
```

`select_branch` 內部步驟：

1. 建立固定 Top-48 與 rank 49–96 候選索引；保留原始排序參考。
2. 計算候選對 Top-48 的 kernel 最大值，另預算候選對候選的 kernel。
3. 將選過索引設為不可再選；每一步以 `R - λD - βC` 在未選候選中取最大值。
4. 更新選取遮罩與 D：`D = maximum(D, K[:, newly_selected])`。
5. 重複 16 次，最後按底座原始 GCN 所需順序輸出 64 個索引；若原底座按分數排序則按原始 raw score 排序（非懲罰分數），若原底座依空間順序則維持空間排序。若原始順序沒有明確語意，記錄使用的決策，並以零懲罰直接原始路徑做精確回歸。

效能要求：

- B 維向量化；使用 batched matmul 計算候選與高分集合的相似度。建議最多建立 `[B,48,96]` 量級的候選對候選／保護集合矩陣，而非 `[B,N,N,768]` 或 Python 每張影像逐一運算。
- 不用逐 Patch `.item()`、GPU→CPU 同步、NumPy 或 CPU 排序介入正式 forward。16 次 greedy 的迴圈可使用 batch 向量化，不得每一步重新做完整特徵 matmul。
- 相同 grid 的空間核可重用，但不得引入可訓練參數或改變 checkpoint state dict；非持久 buffer 如需新增應明確記錄。
- 選取分支在 AMP 下以 FP32 完成，原始特徵與下游運算保持底座 dtype。無隨機採樣、無額外 RNG 消耗；AC 重算時索引決策應一致。
- fallback：若改進評分非有限、feature 無效、候選不足或無法產生 64 個合法唯一索引，該圖該分支走未修改的原始 Top-64，記錄原因。若 INV fallback，其原始 64 仍可作 SPE membership；若原始 selector 本身無法給出合法結果（如有效 N<64、原始 raw 非有限導致不可靠結果），停止並報錯，不掩蓋訓練數值異常。若 fallback 是整圖策略失敗，須輸出可追查的日誌。
- 不另設硬性相關性門檻或自適應替換上限：本規格採已確認的固定公式、權重及候選池。理論上單步最佳候選的 R 相較當步最高 R 最多因懲罰差下降 λ（INV）或 λ+β（SPE）；這不是整體 mAP 保證，也不是與原始 Top-64 平均分數的等價界限。


## 附錄 B：E7 固定實作規格

來源：E6_E7_Update.md 的 E7 章節；舊 E6 Human Parsing 不適用。MLP 和 Switch loss 必須同時開/關，不分開訓練。

### B.1 E7：MLP Router + Switch Load Balance

#### B.1.1 定案與範圍

E7 採用兩項機制作一個不可拆的正式研究因子：提升 Router 非線性決策能力，並令負載平衡考慮實際 Top-K 使用率。不是只改 loss 的舊 E7，也不是同學 v3 四項改動。

| 項目 | 原始共同底座 | 新 E7 |
|---|---|---|
| Router | 單 Linear 768→4（核對） | Linear 768→64 → GELU → Linear 64→4 |
| Group | Shared/Aerial/Ground | 三組獨立，沿用原 group 行為 |
| Router input | 原版 | 完全不變，不改 patch mean 或加入其他 token |
| Softmax / Top-K | 原版 / 兩資料集 Top-2 | 完全不變 |
| Router Noise | 0 | 0，不加噪聲 |
| Expert / Aggregate | 原版 | 完全不變 |
| Load Balance | 原版 | Top-K Switch 型 L = E Σ f_i p_i |
| Balance coefficient | 預期 0.0001 | 保留原實際值及 group reduction，不放大 |
| 其他 loss / VAB / GCN / DLFM | 原版 | 完全不變 |

#### B.1.2 三組獨立 MLP Router

```python
# 示意，必須接回原 Router 對 logits/weights/indices 的 API。
router = nn.Sequential(
    nn.Linear(768, 64, bias=True),
    nn.GELU(),
    nn.Linear(64, 4, bias=True),
)
logits = router(original_router_input)
# 後續原有 softmax / topk / selected-weight normalization / dispatch / aggregate 不變
```

每組獨立初始化，不共用 Router 參數。原輸入特徵、梯度路徑、shape、softmax dimension、top-k 選取、selected probabilities 是否重新正規化、group sample mask 及原 batch 運算方式全部保留。新增層使用底座相容的 Linear 初始化；若沒有一致的初始化 helper，採 PyTorch Linear 預設並記錄。不得加入 dropout、LayerNorm、residual Router 或額外溫度參數。新 Router 不載入舊訓練權重；固定初始化 seed stream，保持其餘 shared tensors/sampler 與原底座一致。

參數估算（原三組皆 768→4 且 bias=True 時）：單組原 3076、新 49476；三組新增 `3*(49476-3076)=139200`，即 0.1392M。實際原碼可能不同，必須打印 model named_parameters 與分組統計，不把估算當實測。

#### B.1.3 Switch 型負載平衡（Top-K 適配）

對每個有效 group g，令 E=4、兩資料集 K=2、N_g 為實際參與該 group 路由的樣本數（若原始 routing 單位不是 image，依實際 routing items 而非硬套 B）。

```text
p_i = mean_{j in group} softmax(logits_j)_i  # 全 experts，pre-top-k
f_i = count(i in topk_j over group) / (N_g*K)
L_g = E * sum_i stopgrad(f_i) * p_i
```

`f` 來自**實際 dispatch 的 top-k indices**，不是 softmax argmax、不是 selected probabilities 的平均、不是把每個 group 都除以整個 physical batch。`sum(f)=1`，`sum(p)=1`（非空 group）。均衡路由時 L_g 參考值為 1，但此 loss 並非使用率均勻度的唯一指標，也不保證專門化或準確率提升。

```python
# 偽碼：單一非空 group 的全 expert logits 與實際選取 indices
probs = logits.float().softmax(dim=-1)  # [Ng, E]，保留梯度
p = probs.mean(dim=0)
with torch.no_grad():
    counts = torch.zeros(E, device=logits.device, dtype=torch.float32)
    counts.scatter_add_(0, selected_indices.reshape(-1),
                        torch.ones_like(selected_indices.reshape(-1), dtype=torch.float32))
    f = counts / (selected_indices.shape[0] * selected_indices.shape[1])
L_g = E * (f * p).sum()
```

如果原 Router 已回傳完整 pre-top-k probabilities，可直接使用其等價 FP32 表示；不要為了輔助 Loss 更改 forward dispatch 的精度、排名或聚合。對空 group 使用 zero/skip，遵循原 reduction 規則，不除以零，不引入 NaN。Shared 用全部適用樣本；Aerial/Ground 各按實際 group mask，只統計使用該 group 的樣本，排除未執行的 expert bank。單 GPU 本規格沿用原 batch；如原實作有分散式，說明統計 local/global 的定義，不擅改訓練架構。

總 loss 保留原始 CE/Triplet/View/Orthogonal 等實際 loss 項目與權重，**只替換原 balance 項的公式**。原程式如何聚合三組 L_g、是否有額外 scaling 需先稽核；保留既有外層 reduction 與 coefficient（預期 0.0001），不要同時保留原 balance 項形成雙重懲罰。記錄舊/新未加權和加權 loss 的實際尺度；同一係數不保證梯度尺度相同，這是本輪待驗證限制，禁止自行改 0.01 或增加 noise。

#### B.1.4 E7 驗收與診斷

- 確認三組 Router 為各自獨立的 768→64→4 MLP + GELU，其餘 named tensors、config 差異僅指定變因與共同 eval 設定。
- synthetic routing 測試：4 expert、K=2；均衡 / 全部固定選 E1,E2 / 非對稱 group sizes / 空 group。對固定機率 [0.27,0.26,0.24,0.23] 且全部選 E1,E2，f=[0.5,0.5,0,0]，L_g=1.06；均勻機率時 L_g=1。注意這兩者只檢查公式，不表示均勻機率必然導致均勻選取。
- 驗證 f detached、p 有梯度、新 MLP 兩層在非退化輸入下可取得有限梯度，原 ReID loss 路徑保留，無不必要 CPU/GPU 同步。檢查 AMP/AC 重算不重複累計 routing 診斷。
- CARGO B256 / LAGPeR 已核實 baseline batch（暫128） train-only smoke，檢查各自 top-k indices、聚合輸出、loss、optimizer param groups、VRAM；新 Router 使用原 Router 對應的非預訓練 group 規則（實際 audit 為準）。重新初始化後正式訓練。
- 每 epoch 聚合三組真實 selected counts、有效樣本數、f、p、entropy、有效 Expert 數、top-k 權重分布、load loss（raw/weighted）、可選 router gradient norms；不要平均各 batch 百分比而忽略 group size。沒有足夠資訊時不宣稱 expert 使用率改善。
- 不新增 E20 訓練或中途 test 評估；保存 E120 訓練診斷、固定診斷樣本，不能挑 checkpoint 或改設定。兩資料集皆驗 K=2 分母、group counts 與空 group；不得沿用 LAG 官方 K=3。


## 附錄 C：新增模組 Config Lock 與工程驗收

每個正式模型只允許 `expert_count, e6_enabled, e7_enabled, frozen, pretrained_identity, pretrained_lr_policy` 依所屬群組 allowlist 改動；E6/E7 的完整子參數是固定常數，不允許獨立改值。實際 resolved config、hash、初始化 tensor、sampler/RNG、loss/reduction 及 evaluator 需自動 diff。關閉 E6/E7 驗證原版等價；E6 必驗64個唯一合法索引、Top48保護、grid mapping、候選範圍、零懲罰精確原路徑、FP32 index scoring、原 gather 梯度、AC 重算、fallback/NaN；E7 必驗兩個 dataset 的 top-k、group 有效項分母、空 group、f detach、p 梯度、MLP 梯度與 original loss 外層權重。Full 必做一次真實 physical batch forward/backward/optimizer smoke，證明 E6 原始 score 接收 E7 的正常輸出、梯度有限、兩模組無意外耦合；smoke 不計 E20/E120、不產生選模指標，正式訓練重新初始化。所有正式模型一律 Mask/Depth/Parsing OFF。

禁止登記或執行新增 E20 Full、E7 MLP-only、Switch-only、E6 λ-only、β-only 或 E4 研究任務；CI 驗證正式模型 ID 恰為16組（無 M08）及固定矩陣。歷史 E6/E7 差異只揭露，不重跑匹配控制。最終報告只主張 E6、E7 聯合機制各自作為整體的效果，不聲稱其內部哪一部分帶來提升。
