# M05 P04 DMGF V2

CARGO 與 LAGPeR 的 M05 分別保留 `C-F-E7` 與 `L-F-E7` 任務 ID，採用已執行的 CARGO P04 DMGF V2 Pilot。M05 回到原版 Top-2 Router、Aggregate 與 balance loss，沿用正式 PV4 的 PersonViT E240 和訓練設定。

ViSA 分別用 INV、SPE 選取 64 個區域。DMGF V2 用 RGB 正規化相似度圖和四頭深度注意力圖增強所選區域，再交給 ViSA 原本的圖和輸出。深度用有效像素 P5/P95、單 patch 192/256 有效像素門檻、分支通道閘門與 RMS 殘差限制。CARGO 保留 Pilot 的 12×12 stride 和 21×10 網格。LAGPeR 保留正式 12×10 stride，因此使用 21×12 網格和對應相對位置偏置。

在本機設定 `dmgf.teacher_snapshot` 指向固定版本的 Depth Anything V2 Small 資料夾。若有 CARGO 全量 Pilot 深度快取，可設定 `dmgf.cargo_pilot_cache`。程式核對 teacher、資料及 SQLite 雜湊後直接使用。其他缺項使用本機 teacher 補算，工作區不下載資料或模型。需要生成快取時，環境需有 `transformers==4.49.0`。訓練和評估快取分開，官方 test 在 E120 鎖定後才讀取。訓練後端將原始深度快取雜湊寫入 run identity。效能量測使用同一固定合成 RGB 與離線深度輸入，計時範圍為模型 forward。

Full／Frozen Full 維持暫停認領。這四組沿用原有定義和已完成證據，待重新啟用時再決定是否納入新版 M05。舊 E120 若需重跑官方評估，使用原 run 綁定的程式版本與 evaluator。
