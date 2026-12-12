# 來源與授權稽核

- ViSA 官方程式 commit `22ff906c28c63144d382c160d097b0de6f4f0510`。 [Cat-Zero/ViSA](https://github.com/Cat-Zero/ViSA)
- 團隊研究分支取 `768b863d0cbc96cc549d3a395083fea8bf78299e`。本機舊 Pilot 使用 `70425b607d759197c8f8f115c16f00a2e7a5337b` 及各自具名 diff。 [團隊程式與歷史成果](https://github.com/wyw211/cv-final-project)
- Quan Zhang 等人，CVPR 2026 pp. 4383–4392。CARGO 取論文表 1，LAGPeR 取補充表 4。CARGO 論文 A↔G 標示與程式 AG 單向協議分列說明。 [CVPR 頁面](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_View-Aware_Semantic_Alignment_for_Aerial-Ground_Person_Re-Identification_CVPR_2026_paper.html) · [表格原文](https://arxiv.org/html/2605.18192v1)
- PersonViT Teacher E240 使用原發布權重，LUPerson 自監督預訓練。資料重疊及散布許可待來源證據，避免推論未經檢查的結論。 [PersonViT 權重來源](https://huggingface.co/lakeAGI/PersonViT)

兩個 GitHub repo 的 license API 均回傳 404。使用者已確認取得 ViSA 官方與同學原始碼的公開散布權，授權推送至 `david2003-bite-10-23/CV_FINAL`。來源檔原有作者及版權標記保留。JX 預訓練與資料集衍生權重的散布權仍需獨立查證。
- LAGPeR 的 M00 依固定官方設定採每組八個 Expert、Top-3 與 prompt 8。LAGPeR 的 M01 仍採團隊統一 Top-2。 [修訂與差異](specs/LAGPeR_OFFICIAL_TOP3.md) · [固定官方 LAGPeR YAML](https://github.com/Cat-Zero/ViSA/blob/22ff906c28c63144d382c160d097b0de6f4f0510/configs/LAGPeR/visa.yml)

- SeCap, *Self-Calibrating and Adaptive Prompts for Cross-View Person Re-Identification in Aerial-Ground Networks*, CVPR 2025. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_SeCap_Self-Calibrating_and_Adaptive_Prompts_for_Cross-view_Person_Re-Identification_in_CVPR_2025_paper.html).
