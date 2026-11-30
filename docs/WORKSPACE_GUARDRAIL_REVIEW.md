# ViSA 工作區流程檢討

## 2026-11-28 已發生的流程缺口

| 事件 | 發生的問題 | 後續執行規則 |
| --- | --- | --- |
| 終端進度修正（`0024fbf`、`2c3a55e`、`eb96f98`） | 直接推到 `main`。公開 GitHub API 未回報生效的分支保護，專案的 PR 規則仍然適用。 | 先讀倉庫與目標分支規則。以獨立分支提交，開 PR 並等組員審核與必要 CI 通過。 |
| LAGPeR Baseline `L-R0`（`808aaec`） | 當時只記錄一位組員確認沒有可復用 E120，缺少舊流程要求的第二位確認。 | 依最新決策，已登記且可分派的未認領任務可直接認領。開訓前盤點既有 E120 並核對本機資料、初始化權重及 CUDA。 |
| GitHub 驗收（`eb96f98`） | Unit tests 通過，`collect` 重建的 README 與已提交版本不一致，造成 `git diff --exit-code` 失敗。 | PR 前使用正式生成入口重建 README、CSV 與報告，確認生成結果已全部納入，乾淨 checkout 重建後應無 diff。 |

本紀錄保留已發生的缺口與提交引用，現有 Lease、run、checkpoint 及 GitHub 分支設定由原流程管理。

## 終端修正的科學設定核對

下表記錄當時的訓練設定。新版 PersonViT 的 View Token LR 見 [決策紀錄](DECISIONS.md)。

將原訓練快照 `808aaec` 與終端相容版 `eb96f98` 的 16 組模型逐一解析，對每組實驗規格與 resolved YAML 計算 SHA256。兩類指紋均 16／16 一致。模型實作、預設設定、資料協定、中央研究設定和實驗矩陣在兩版間的 Git diff 為空。終端相容版的程式差異位於輸出、工作認領、本機前提檢查與訓練身分驗證。已核對的訓練步數來自中央資料指紋，README 反映鎖定結果。

| 核對項目 | 正式設定 |
| --- | --- |
| 架構 | CARGO／LAGPeR 各 8 組。JX8、PersonViT PV8／PV4、E6、E7、Full 與 Frozen 按矩陣分組。 |
| LAGPeR Baseline | `L-R0`／M01 JX8、8 experts、Expert Top-2、Graph Top-64、B128、8 instances/ID、318 steps／epoch。 |
| 訓練 | 120 epochs、seed 0、SGD LR 0.008、momentum 0.9、weight decay 0.0001、warmup 2000、cosine、AMP 和 AC。未凍結 PersonViT encoder 使用 0.2 LR factor，新增 View Tokens 使用基礎 LR。 |
| 資料與 checkpoint | 依中央鎖使用官方 train，固定 E120 才開放正式 test。每 2 epochs 保存最新完整 checkpoint，完訓保留 E120。 |

[專案規則](../PROJECT_RULES.md) · [操作文件](OPERATIONS.md) · [中央研究設定](../registry/research_lock.json) · [原 CI 紀錄](https://github.com/david2003-bite-10-23/CV_FINAL/actions/runs/46157055296)

## 2026-11-30 E120 評估終端

LAGPeR M01 `L-R0` 的 E120 已提交。第一次評估因命令尾端混入 `[D` 被參數解析器拒絕，第二次已進入官方測試影像讀取，但終端在擷取期間沒有進度，最後由 `Ctrl+C` 中斷。後續評估入口應在第一個 batch 前顯示階段、時間戳和總張數，並在擷取與檢索期間回報已完成量。中止後沿用原 E120 與鎖定的 evaluator，按快取和評分已提交的範圍續作。 [評估操作](OPERATIONS.md#正式評估終端與中斷復原)
