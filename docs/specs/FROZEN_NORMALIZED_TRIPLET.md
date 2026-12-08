# Frozen 修訂：正規化 Triplet

**狀態：提案。** 合併本修訂的 PR，代表負責人同意變更 M18、M19 的 loss，並開放四組 Frozen 認領。v3 原文不改寫。

## 修改

| 範圍 | 原設定 | 修訂 |
| --- | --- | --- |
| `{C,L}-Z-VISA-E240`（M18）、`{C,L}-Z-AFM-GRL-ALIGN`（M19） | Triplet 用未正規化特徵的歐氏距離 | Triplet 用 cosine 距離（`MODEL.LOSSES.TRI.NORM_FEAT=True`） |
| M14–M17 與所有歷史 run | 未正規化 | 不變 |

M18 的 INV 與 Local，以及 M19 的 H 與 F，所有 Triplet 都套用。權重 1.0、margin、hard mining、學習率、batch、seed、epoch 和凍結範圍都不變。

這修改了 v3 兩處規定：M18 使用原始 ViSA loss，以及 M19 除凍結外與 M14 配方相同。因此：

- M18 與 M19 可以互相比較，兩組使用相同的 Triplet。
- M19 對 M14、M18 對正常 PV8，同時差在凍結與 Triplet，不能把差距全部歸因於凍結。
- 報告須說明這項修改、原因與選擇方式。

## 原因

見 [Frozen 異常調查](../FROZEN_PV8_ANOMALY_AUDIT.md)。原 Triplet 在 CARGO Frozen 會讓不同影像的特徵趨於相同。

## 選擇方式

只使用 CARGO 訓練影像，沒有使用官方測試集。測試正規化 Triplet 前先定好規則：兩個模型用正規化 Triplet 都沒有崩潰就採用，否則移除 Triplet。「崩潰」事前沒有訂數值門檻，M19 是依完整曲線判斷。

## 限制

- 每種設定只有一次 1,000 步（5 個 epoch）的短測試，seed 0。這不是正式成績，也不能預測 E120。
- M19 的 F 特徵分散度降到 0.30，1,000 步時仍在下降。正規化與移除 Triplet 的 mAP 只差 0.3，不足以判斷優劣。
- 沒有在 LAGPeR 測試修正後的訓練效果。兩個資料集採用相同設定，是為了維持一致。
