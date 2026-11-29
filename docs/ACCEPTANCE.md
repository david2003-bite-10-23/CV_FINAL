# 初始驗收

本機自動化入口為 `python -m unittest discover -s tests -v`。涵蓋 v1.5 指紋、本機 17 組有效配置與唯一 Top-3 例外、E6／E7、測試隔離、resume、repair、防錯驗收與兩個 Git 客戶端在臨時 bare repo 的 CAS 競爭。CI 也重產矩陣、README、結果和資料包，檢查 Git tree。一方取得租約的本機實測不能替代指定 GitHub repo 的遠端實測。

物理 batch 短測證據放在本機 `.local/preflight/<ID>/`，新執行依 commit 和 attempt 分層。每組隔離建模和 optimizer，吃真實 train；AMP warmup 後至少五次有限更新才通過。LAGPeR 未取得本機正式資料。正式 E120、匿名 HF 固定 revision、共同 GPU、七協議圖及乾淨 clone 的驗收由各自證據決定。

本機實測通過 Hugging Face 公開測試檔的固定 revision 匿名下載與 SHA256。GitHub 寫入和正式 ViSA 權重發布仍待目標與授權；實際判定也見 [初始稽核](INITIAL_AUDIT.md)。
