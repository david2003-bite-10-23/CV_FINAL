# 初始驗收

本機自動化入口為 `python -m unittest discover -s tests -v`。涵蓋 v1.5 指紋、本機 16 組有效配置、E6／E7、測試隔離、resume、repair、防錯驗收與兩個 Git 客戶端在臨時 bare repo 的 CAS 競爭。CI 也重產矩陣、README、結果和資料包，檢查 Git tree。一方取得租約的本機實測不能替代指定 GitHub repo 的遠端實測。

物理 batch 短測證據放在本機 `.local/preflight/<ID>/preflight.json`。每組隔離建模和 optimizer，吃真實 train；AMP warmup 後至少五次有限更新才通過。LAGPeR 未取得本機正式資料。正式 E120、匿名 HF 固定 revision、共同 GPU、七協議圖及乾淨 clone 的驗收由各自證據決定。

測試未取得 GitHub 寫入與 HF 發布權。這兩項維持待確認，保護已存在成果的訓練與重現條件見 [初始稽核](INITIAL_AUDIT.md)。
