# 訓練與評估協議

訓練透過獨立程序只載 official train parser 的路徑。週期與最後一輪 test hook 均停用。每兩個 epoch 儲存完整可續訓 checkpoint，新檔和 SHA256 清單提交成功後移除上一份。E120 驗證 hash 後用同一 checkpoint 和 evaluator 固定 Plain／αQE／RR。CARGO 用 ALL、AG、GG、AA，LAGPeR 用 AG、GA、GAG。原始資料分割按 pinned parser 核對，PID 與 query/gallery 路徑不得洩漏。官方 test 不進行選模或參數搜尋。

Plain 用 pinned cosine evaluator。αQE k=2、α=3。RR k1=20、k2=6、λ=.3。效率依 v1.5 的共同硬體、兩次反序和每協議額外成本。歷史數字和正式測試分列。老師使用固定 HF 權重和唯讀重現入口。
新增 `L-R0-OFFICIAL` 只將 Expert Top-K 鎖為 3，沿用 `L-R0` 的訓練和評估參數。固定 E120 後先公開並匿名驗證 HF 權重，再執行 AG、GA、GAG 的 Plain、αQE 和 Re-ranking。保留 Top-2 與 Top-3 各自的 checkpoint 身分。

新版 PersonViT（E240）run 的 `view_token_sky` 與 `view_token_ground` 基準 LR 均為 0.0016，包含 Frozen 組。Frozen 的 pretrained encoder 仍排除於 optimizer。JX View Tokens 基準 LR 為 0.008。既有 run 使用原先鎖定的程式、配置和 optimizer 紀錄。 [決策紀錄](docs/DECISIONS.md)
