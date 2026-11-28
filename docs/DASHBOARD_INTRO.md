# ViSA 空地行人重辨識

在 CARGO 和 LAGPeR 檢驗較少的 Expert、PersonViT 初始化、SRCPS 與 MLP/Switch Router。正式結果使用鎖定 E120 的 Plain 指標。研究約定截止 2026-12-16。

[方法圖](report/figures/model_flow.svg) · [規格](EXPERIMENT_PLAN.md) · [環境](ENVIRONMENT.md) · [來源](docs/SOURCES.md) · [歷史](docs/HISTORICAL_EXPERIMENTS.md) · [論文資料包](report/REPORT_DATA.md)

<!-- dashboard -->

## 固定訓練條件

CARGO 使用完整官方 train，B256、4 instances/ID、預期 200 steps/epoch、prompt 16。LAGPeR B128、8 instances/ID、prompt 8，實際步數待合法完整資料核對。兩資料集均為 120 epochs、seed0、SGD LR 0.008、momentum 0.9、warmup 2000、cosine、weight decay 0.0001、Expert Top-2、Graph Top-64、AMP、AC。PV pretrained LR 乘 0.2，Frozen encoder 排出 optimizer。正式訓練每 2 epochs 儲存，僅保留最新 checkpoint，完訓保留 E120。模型 E6/E7 開關與全部固定參數見 [實驗計畫](EXPERIMENT_PLAN.md)。

## 重現 Quickstart

取得新工作區和合法資料，依 [環境](ENVIRONMENT.md) 配置 Python／PyTorch。權重公開後檢查 Model Zoo。

LAGPeR 由使用者從課程 Moodle 手動下載及解壓，工作區讀取設定的本機路徑。

```text
python scripts/download_weights.py --dataset CARGO --model M06
python scripts/workspace.py reproduce --id C-F-FULL --dataset-root <CARGO> --output <output>
```

重現輸出為 Plain、αQE、RR 每協議 Rank-1、mAP、樣本數與成本。Published 的口徑差異見 [來源](docs/SOURCES.md)。引用請使用 [文獻資料](report/references.bib)。
