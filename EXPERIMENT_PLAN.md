# 固定正式矩陣

參考 [機器規格](protocols/v1.5.json)。CARGO 8 組，LAGPeR 9 組，合計 17 組，每組 E120。下表列出唯一的 Top-3 例外。優先查驗既有 JX8 和 PV4，再調度 P0 與 P1。

| 模型 | CARGO 任務／Top-K | LAGPeR 任務／Top-K |
| --- | --- | --- |
| M00 Official JX8 Top-3 | — | L-R0-OFFICIAL／3 |
| M01 JX8 | C-R0／2 | L-R0／2 |
| M02 PV8 | C-F-PV8／2 | L-F-PV8／2 |
| M03 PV4 | C-F-PV4／2 | L-F-PV4／2 |
| M04 E6 | C-F-E6／2 | L-F-E6／2 |
| M05 E7 | C-F-E7／2 | L-F-E7／2 |
| M06 Full | C-F-FULL／2 | L-F-FULL／2 |
| M07 Frozen PV8 | C-Z-PV8／2 | L-Z-PV8／2 |
| M09 Frozen Full | C-Z-FULL／2 | L-Z-FULL／2 |

`L-R0-OFFICIAL` 沿用團隊協議，比較 `L-R0` 時只改 ETGM Expert Top-K。Top-K 消融固定以 Top-2 減 Top-3。原預訓練對照繼續使用 Top-2 的 `L-R0`。 [修訂規格](docs/specs/LAGPeR_OFFICIAL_TOP3.md)

每個正式 run 涵蓋 train、三種 retrieval、兩類效率、適用診斷、權重、重現驗證和同步。跨模型圖與最終報告屬專案 checklist。
