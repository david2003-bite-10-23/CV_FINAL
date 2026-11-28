# 訓練與評估協議

訓練透過獨立程序只載 official train parser 的路徑。週期與最後一輪 test hook 均停用。每兩個 epoch 儲存完整可續訓 checkpoint，新檔和 SHA256 清單提交成功後移除上一份。E120 驗證 hash 後用同一 checkpoint 和 evaluator 固定 Plain／αQE／RR。CARGO 用 ALL、AG、GG、AA，LAGPeR 用 AG、GA、GAG。原始資料分割按 pinned parser 核對，PID 與 query/gallery 路徑不得洩漏。官方 test 不進行選模或參數搜尋。

Plain 用 pinned cosine evaluator。αQE k=2、α=3。RR k1=20、k2=6、λ=.3。效率依 v1.5 的共同硬體、兩次反序和每協議額外成本。歷史數字和正式測試分列。老師使用固定 HF 權重和唯讀重現入口。
