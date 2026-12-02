# CARGO SRCPS

SRCPS 改 ViSA 的 DLFM patch 選取。各 INV／SPE 分支鎖定原生排序前 48 個，再用 relevance 與重複度挑出其餘 16 個。最後仍各輸出 64 個 index。

| 評估 | ALL R1／mAP (%) | AG | GG | AA |
|---|---:|---:|---:|---:|
| M03 PV4 E120，官方測試 | 74.04／69.90 | 73.40／72.24 | 86.61／84.13 | 80.00／69.70 |
| M04 SRCPS E120，官方測試 | 72.76／68.55 | 74.47／71.74 | 87.50／83.85 | 82.50／69.22 |

兩列是不同訓練 run 的 Plain 成績，官方測試切分相同。使用 M04 權重對 260 張官方 train 影像做診斷時，兩個分支的 Top-48 全部保留。INV／SPE 的 Top-64 平均共選由 32.49 降至 28.49 個。

- [E20 Pilot 驗證結果](../../history/local/C-P-E6/metrics/E020_plain.md) · [E20 原始實驗程式](../../history/local/C-P-E6/source/)
- [E120 正式結果與診斷](../../results/runs/C-F-E6/2fe616a54f354f3887fe6779fe800c1a/) · [分視角彙總與原始證據 SHA256](summary.json)
- [正式 selector 實作](../../visa_workspace/srcps.py) · [正式診斷程式](../../visa_workspace/diagnostics.py) · [正式執行入口](../../experiments/CARGO/M04/)
