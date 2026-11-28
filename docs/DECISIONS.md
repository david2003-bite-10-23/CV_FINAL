# 決策紀錄

- 2026-11-28 採 v1.5 為唯一施工規格。正式訓練固定兩資料集各八組。歷史 CARGO Pilot 181 steps 保留於歷史。
- 先施工於獨立本機工作區。新公開 GitHub 專案的目標與帳號待核實。HF namespace 可由組員後續核准切換。
- 本機同步讀取用於可重現 resume。新程式的資料與權重指紋由實際檔案生成。
- 依使用者最新指示，正式模型每 2 epochs 保存 checkpoint，成功提交後只留最新，完訓時只留 E120。此決策更新 v1.5 的 checkpoint 頻率與保留規則。歷史實驗檔案原地保留。
- LAGPeR 由使用者從課程 Moodle 手動下載及解壓。工作區只讀取設定的本機資料夾。
- 2026-11-29 提交 LAGPeR Top-3 修訂供 PR 審核。新增 `L-R0-OFFICIAL`（M00），既有 16 組 Top-2 不重編、不重算。原 v1.5 原文保留。 [修訂規格](specs/LAGPeR_OFFICIAL_TOP3.md)
