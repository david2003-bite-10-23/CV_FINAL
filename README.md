# ViSA Aerial–Ground Person Re-Identification

Group 2 · CV Final Project

## Submission Quick Start

1. 解壓 `Group2_Code.zip`，在專案根目錄依[環境說明](ENVIRONMENT.md)設定既有 requirements 與 [local.example.yaml](local.example.yaml)。CARGO 依官方來源取得，LAGPeR 由課程 Moodle 手動下載。
2. 依[初始化清單](registry/research_lock.json)取得固定 JX／PersonViT Teacher E240，使用[既有轉換程式](tools/convert_personvit.py)。正式 E120 從[實驗索引](registry/paper_experiments.json)或[權重清單](weights/manifest.json)選擇。
3. [重現指令](report/REPRODUCIBILITY.md)列出 E120 評估、舊版 evaluator 來源、E0 訓練、效能與檢索圖。 [正式結果與 Frozen 摘要](report/tables/) · [驗收紀錄](SUBMISSION_QA.md)

## Project overview

以 CVPR 2026 ViSA 為基礎，檢驗逐層視角去偏、對抗式視角監督與跨域對齊。保留官方復現、控制組、消融、凍結對照、共同效能及成功／失敗檢索圖。 [論文與來源](docs/SOURCES.md)

## 正式訓練 Checklist

M14 為正式方法，M15–M17 為消融，M18–M19 為凍結對照。Frozen 組採用[正規化 Triplet](docs/specs/FROZEN_NORMALIZED_TRIPLET.md)。

「驗收」只在 registry 跑完 finalize（COMPLETED）時打勾。本專案各模型都只做到訓練、Plain 與發布，沒有執行 finalize（v3 的操作入口也沒有這個階段），所以目前全部是 ☐，不代表結果有問題。各模型的 Plain 成績、權重與效能見下方表格。

### CARGO

| 模型／任務 | 是否可以認領 | 負責人 | 狀態 | Epoch | 完訓 |
| --- | --- | --- | --- | --- | --- |
| M01 JX8 (`C-R0`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M02 PV8 (`C-F-PV8`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M03 PV4 (`C-F-PV4`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M14 Proposed (`C-F-AFM-GRL-ALIGN`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M15 w/o AFM (fixed subtraction) (`C-F-NOAFM`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M16 w/o GRL (`C-F-NOGRL`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M17 w/o Alignment (`C-F-NOALIGN`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M18 Frozen ViSA PV8 (`C-Z-VISA-E240`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M19 Frozen Proposed (`C-Z-AFM-GRL-ALIGN`) | 否 | wyw211 | 完訓 | 120 | ☑ |

### LAGPeR

| 模型／任務 | 是否可以認領 | 負責人 | 狀態 | Epoch | 完訓 |
| --- | --- | --- | --- | --- | --- |
| M00 Official JX8 Top-3 (`L-R0-OFFICIAL`) | 否 | david2003-bite-10-23 | 完訓 | 120 | ☑ |
| M01 JX8 (`L-R0`) | 否 | david2003-bite-10-23 | 完訓 | 120 | ☑ |
| M02 PV8 (`L-F-PV8`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M03 PV4 (`L-F-PV4`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M14 Proposed (`L-F-AFM-GRL-ALIGN`) | 否 | david2003-bite-10-23 | 完訓 | 120 | ☑ |
| M15 w/o AFM (fixed subtraction) (`L-F-NOAFM`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M16 w/o GRL (`L-F-NOGRL`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M17 w/o Alignment (`L-F-NOALIGN`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M18 Frozen ViSA PV8 (`L-Z-VISA-E240`) | 否 | wyw211 | 完訓 | 120 | ☑ |
| M19 Frozen Proposed (`L-Z-AFM-GRL-ALIGN`) | 否 | wyw211 | 完訓 | 120 | ☑ |

## 原始 ViSA

VAB 產生 G 與 V，ETGM 路由 Shared／Aerial／Ground Experts，DLFM 聚合局部資訊。原生特徵串接後以 cosine 排名。CARGO 論文 A↔G 與原始程式單向 A→G 分列。 [官方版本與差異](docs/SOURCES.md)

## 資料集與受控 Baseline

CARGO 官方 ALL／AG／GG／AA，LAGPeR 官方 AG／GA／GAG。LAGPeR 的官方 JX8 Top-3 與團隊 Top-2 使用各自的既有 run。兩組 PersonViT 控制沿用 E240 和各資料集原生網格。

**研究動機與佐證：** 本研究由 PersonViT 預訓練與 ETGM 容量分析出發，經局部特徵與 Patch 選取診斷，轉向 VAB 全域特徵精煉。相關原始數據、分析程式、來源及限制見 [Research Evidence](report/RESEARCH_MOTIVATION.md)。

[Validation and model-selection provenance](docs/VALIDATION_PROVENANCE.md)

## Proposed 方法

```mermaid
flowchart LR
 I[影像] --> E[PersonViT 與 VAB]
 E --> A["12 次共享 V-only AFM"]
 A --> H["H：最後 AFM 後的 G′"]
 H --> M[跨域 Mapper]
 M --> F["F：pre-BN 768d"]
 H --> D[Intra Loss]
 H --> R[GRL 與 View CE]
 F --> C[跨域 GCPA]
 F --> P[Plain cosine]
```

最終 V 保留一般 View CE。移除 AFM 的組別恢復原版固定減法，移除 Alignment 的組別以 H 檢索。

## 固定訓練條件

120 epochs，SGD，cosine，warmup 2,000，seed 0，AC 與 AMP 強制開啟。CARGO B256／200 steps，LAGPeR B128／318 steps。可訓練的 PersonViT encoder 與 View Tokens 用 0.0016，AFM、GRL、Mapper 與 ReID heads 用 0.008。固定 E120 後評估完整官方測試集。新方法輸出 pre-BN 768d，原 ViSA 沿用 native readout。

## Main results

每格為 Rank-1 / mAP（%）。

### 歷史 Plain

| 資料集 | 模型 | ALL | AG | GG | AA | GA | GAG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CARGO | [ViSA published（Table 1）](https://arxiv.org/html/2605.18192v1) | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 | — | — |
| CARGO | M01 JX8 | 68.91 / 64.59 | 69.15 / 68.16 | 85.71 / 82.02 | 77.50 / 66.99 | — | — |
| CARGO | M02 PV8 | 74.36 / 69.31 | 76.60 / 72.38 | 88.39 / 84.95 | 85.00 / 71.22 | — | — |
| CARGO | M03 PV4 | 74.04 / 69.90 | 73.40 / 72.24 | 86.61 / 84.13 | 80.00 / 69.70 | — | — |
| LAGPeR | [ViSA published（Table 4）](https://arxiv.org/html/2605.18192v1) | — | 41.37 / 30.42 | — | — | 35.06 / 33.59 | 25.61 / 20.31 |
| LAGPeR | M00 Official JX8 Top-3 | — | 40.64 / 29.49 | — | — | 33.95 / 32.52 | 22.52 / 18.19 |
| LAGPeR | M01 JX8 | — | 39.63 / 29.05 | — | — | 34.01 / 32.42 | 22.72 / 18.30 |
| LAGPeR | M02 PV8 | — | 68.78 / 54.13 | — | — | 57.09 / 55.99 | 47.21 / 40.04 |
| LAGPeR | M03 PV4 | — | 69.30 / 54.10 | — | — | 57.94 / 56.40 | 47.01 / 40.06 |

### 新版正式 Plain

固定 E120 後填入官方測試結果。— 代表尚無結果或該資料集無此協議。

| 資料集 | 模型 | ALL | AG | GG | AA | GA | GAG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CARGO | M14 Proposed | 80.77 / 75.06 | 78.72 / 75.68 | 91.07 / 88.08 | 80.00 / 76.02 | — | — |
| CARGO | M15 w/o AFM (fixed subtraction) | 78.53 / 73.63 | 77.66 / 74.06 | 90.18 / 87.49 | 80.00 / 74.65 | — | — |
| CARGO | M16 w/o GRL | 79.81 / 74.73 | 78.72 / 75.63 | 90.18 / 88.10 | 80.00 / 76.42 | — | — |
| CARGO | M17 w/o Alignment | 80.13 / 75.42 | 76.60 / 75.01 | 90.18 / 88.61 | 80.00 / 76.35 | — | — |
| CARGO | M18 Frozen ViSA PV8 | 0.00 / 0.37 | 0.00 / 0.32 | 0.00 / 0.68 | 0.00 / 0.95 | — | — |
| CARGO | M19 Frozen Proposed | 2.88 / 3.00 | 4.26 / 4.19 | 4.46 / 5.64 | 10.00 / 6.07 | — | — |
| LAGPeR | M14 Proposed | — | 68.75 / 53.42 | — | — | 57.94 / 55.22 | 46.29 / 39.12 |
| LAGPeR | M15 w/o AFM (fixed subtraction) | — | 69.24 / 53.72 | — | — | 56.60 / 55.13 | 46.03 / 38.66 |
| LAGPeR | M16 w/o GRL | — | 68.15 / 53.01 | — | — | 55.84 / 54.69 | 44.85 / 38.32 |
| LAGPeR | M17 w/o Alignment | — | 68.98 / 54.19 | — | — | 57.68 / 55.61 | 48.03 / 40.50 |
| LAGPeR | M18 Frozen ViSA PV8 | — | 21.08 / 14.08 | — | — | 17.76 / 18.19 | 5.71 / 5.12 |
| LAGPeR | M19 Frozen Proposed | — | 26.40 / 17.15 | — | — | 20.62 / 19.41 | 7.78 / 6.53 |

## 三模組消融

| 資料集 | 實驗 | 變體 |
| --- | --- | --- |
| CARGO | C-F-AFM-GRL-ALIGN | Proposed |
| CARGO | C-F-NOAFM | w/o AFM (fixed subtraction) |
| CARGO | C-F-NOGRL | w/o GRL |
| CARGO | C-F-NOALIGN | w/o Alignment |
| LAGPeR | L-F-AFM-GRL-ALIGN | Proposed |
| LAGPeR | L-F-NOAFM | w/o AFM (fixed subtraction) |
| LAGPeR | L-F-NOGRL | w/o GRL |
| LAGPeR | L-F-NOALIGN | w/o Alignment |

## Frozen 比較

| 資料集 | 實驗 | 變體 |
| --- | --- | --- |
| CARGO | C-Z-VISA-E240 | Frozen ViSA PV8 |
| CARGO | C-Z-AFM-GRL-ALIGN | Frozen Proposed |
| LAGPeR | L-Z-VISA-E240 | Frozen ViSA PV8 |
| LAGPeR | L-Z-AFM-GRL-ALIGN | Frozen Proposed |

## 獨立 Efficiency Table

`EFFICIENCY-CANONICAL`，NVIDIA GeForce RTX 5070 Ti 單機集中量測，FP32、256×128。參數單位為百萬，推論參數只計前向實際用到的部分。GFLOPs 為單張影像，MAC×2。延遲為單張中位數，吞吐與峰值顯存為 batch 64。A／G 為 Aerial／Ground。

單張延遲波動較大，速度比較以 batch 64 吞吐為準。 [量測數據](results/efficiency_v3.json)

### CARGO 效能

| 模型 | 總參數 | 可訓練 | 推論參數 | GFLOPs | 延遲 ms（A / G） | 吞吐 img/s（A / G） | 峰值顯存 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M01 JX8 | 275.62 | 275.62 | 143.22 | 42.06 | 14.87 / 19.05 | 151.4 / 153.0 | 2486 |
| M02 PV8 | 275.62 | 275.62 | 157.42 | 42.06 | 13.83 / 13.77 | 155.3 / 155.0 | 2486 |
| M03 PV4 | 190.40 | 190.40 | 136.11 | 42.06 | 21.51 / 13.94 | 150.4 / 153.4 | 2161 |
| M14 Proposed | 97.49 | 97.48 | 86.36 | 37.92 | 8.20 / 8.41 | 201.8 / 201.8 | 996 |
| M15 w/o AFM (fixed subtraction) | 97.34 | 97.34 | 86.21 | 37.92 | 6.26 / 6.35 | 203.5 / 203.5 | 995 |
| M16 w/o GRL | 97.29 | 97.29 | 86.36 | 37.92 | 8.38 / 8.35 | 201.9 / 201.9 | 995 |
| M17 w/o Alignment | 95.17 | 95.17 | 85.96 | 37.92 | 8.10 / 8.07 | 202.6 / 202.3 | 987 |
| M18 Frozen ViSA PV8 | 275.62 | 182.72 | 136.12 | 42.06 | 14.72 / 15.09 | 152.2 / 150.2 | 2486 |
| M19 Frozen Proposed | 97.49 | 4.59 | 86.36 | 37.92 | 9.01 / 8.48 | 202.3 / 202.4 | 996 |

### LAGPeR 效能

| 模型 | 總參數 | 可訓練 | 推論參數 | GFLOPs | 延遲 ms（A / G） | 吞吐 img/s（A / G） | 峰值顯存 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M00 Official JX8 Top-3 | 275.85 | 275.85 | 171.59 | 48.10 | 16.75 / 16.67 | 144.5 / 142.8 | 1894 |
| M01 JX8 | 275.85 | 275.85 | 136.11 | 47.90 | 13.47 / 14.42 | 147.3 / 144.3 | 1894 |
| M02 PV8 | 275.85 | 275.85 | 150.30 | 47.90 | 13.51 / 14.01 | 144.8 / 145.2 | 1894 |
| M03 PV4 | 190.71 | 190.71 | 143.20 | 47.90 | 20.33 / 12.78 | 144.0 / 142.6 | 1569 |
| M14 Proposed | 97.84 | 97.84 | 86.39 | 45.83 | 13.34 / 8.28 | 166.2 / 166.2 | 1169 |
| M15 w/o AFM (fixed subtraction) | 97.69 | 97.69 | 86.24 | 45.82 | 5.92 / 5.96 | 168.0 / 167.8 | 1169 |
| M16 w/o GRL | 97.64 | 97.64 | 86.39 | 45.83 | 8.22 / 8.10 | 166.7 / 166.4 | 1169 |
| M17 w/o Alignment | 95.36 | 95.36 | 85.99 | 45.83 | 7.41 / 7.90 | 166.9 / 166.7 | 1160 |
| M18 Frozen ViSA PV8 | 275.85 | 182.92 | 143.21 | 47.90 | 13.56 / 14.10 | 144.8 / 142.8 | 1894 |
| M19 Frozen Proposed | 97.84 | 4.90 | 86.39 | 45.83 | 8.21 / 8.02 | 166.7 / 166.5 | 1169 |

## Retrieval Visualization

ViSA (Reproduced) vs. Ours (M14) · E120 · Aerial-to-Ground Plain Top-5 · qualitative examples only.
Five queries per dataset were randomly sampled without replacement (seed 0), independent of retrieval outcomes.
Green and red indicate correct and incorrect identity matches.

### CARGO

Sampled gallery (1,024 images); 5 selected queries.

![CARGO anonymous paired ranking](report/figures/retrieval/cargo.svg)

### LAGPeR

Full official gallery (15,533 images); 5 selected queries.

![LAGPeR anonymous paired ranking](report/figures/retrieval/lagper.svg)

Photo figures are available for authorized course use only.
[Run summary](report/retrieval_examples.json) · [Local generator](scripts/generate_retrieval_examples_lite.py) · [Matched-query comparison](scripts/compare_retrieval_examples.py) · [Render-only photo layout](scripts/render_retrieval_examples.py)

    python scripts/generate_retrieval_examples_lite.py --settings local.yaml --dataset both --random-five
    python scripts/render_retrieval_examples.py --settings local.yaml --dataset both --output .local/retrieval_examples/random5

## 可重現性與限制

單一 seed。基準組與新方法可能有 readout 與來源差異。新版一般組啟動時仍會檢查資料、初始化權重與 CUDA。

從公開權重重測任一 v3 模型的 Plain 成績並和記錄比對：`python -m visa_workspace.final_v3.reproduce --id <實驗 ID> --settings local.yaml`。 [重現說明](report/REPRODUCIBILITY.md)
[v3 規格](docs/specs/ViSA_Final_Locked_Implementation_Spec_v3.md) · [環境](ENVIRONMENT.md) · [操作入口](docs/FINAL_V3_MIGRATION.md) · [正式報告索引](report/FINAL_V3.md)

### 權重

| 實驗 | E120 |
| --- | --- |
| C-R0 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/030d9302434ea9aab1dad4126102c780331e6e57/CARGO/M01/242b146640844582b79d845f8c9f98cd/model.safetensors) |
| C-F-PV8 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/68865206ecadc85349d8bdb22b56d9f01c0fc5e7/CARGO/M02/759a84b70f844310a6ca03af6dc79f74/model.safetensors) |
| C-F-PV4 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/8d0aaf8a95d6fcb450449444c64ed5b4b67ddb94/CARGO/M03/af3e142ecd1341419f38f4af3498354f/model.safetensors) |
| C-F-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/59dc83fec6054051835d3e78c390cb5195ed39f3/CARGO/M14/5640da95b919460383ccde7a384cee48/model.safetensors) |
| C-F-NOAFM | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/c71af88eece6ebf8def23d8e9f6e2e7186efd526/CARGO/M15/e0f27bbd5d104cf28b3733f92be082cf/model.safetensors) |
| C-F-NOGRL | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/f407a9103557b73c930bac9f87d7e862acbba91d/CARGO/M16/cedaf5b0543e4cbe88d4d053c8a642a8/model.safetensors) |
| C-F-NOALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/c1e607b52f394542551c555e14c8a51fdf6daac1/CARGO/M17/d48dddebc9754fadbf514b2a67103bdb/model.safetensors) |
| C-Z-VISA-E240 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/2445c1bd15c5de9512bcc00427846c1836bb8506/CARGO/M18/3c2bccafc5d04929bf2e31029983375e/model.safetensors) |
| C-Z-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/ba54aa485ee5bdc90f506a2d293226c3f655ae0c/CARGO/M19/42b9ec03de994034b8257022294aa42f/model.safetensors) |
| L-R0-OFFICIAL | [固定版本](https://huggingface.co/david012555/visa-agreid/resolve/283bb43168639f145d18baccdbd085e8c000070b/LAGPeR/M00/0a3872dd32a54ac78743f45b9bed361b/model.safetensors) |
| L-R0 | [固定版本](https://huggingface.co/david012555/visa-agreid/resolve/a9151d591d065f13535a3d6964a49abd8d7bd47f/LAGPeR/M01/0bb3efb8470e4f3893131ef146e3a339/model.safetensors) |
| L-F-PV8 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/4c56d03761bca4461d1e430f8cd7181b7c103740/LAGPeR/M02/30ea51d75cb342c7ba65d8dbd4e849d9/model.safetensors) |
| L-F-PV4 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/54a1aafc61771c645b5fd9dc6a5658ad70a7e2ac/LAGPeR/M03/eb29fefa82bf4f7192f76c4fcbcc9570/model.safetensors) |
| L-F-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/david012555/visa-agreid/resolve/d9558897397918d0dcfb4547477b869b2ec70962/LAGPeR/M14/033082c1f10c4e4aba64c31c05ed69bb/model.safetensors) |
| L-F-NOAFM | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/4ae93c8424b807cf26b9a7ce8eaa4f19df2b591e/LAGPeR/M15/2d1e6220744e4a91a6076bfc3edea594/model.safetensors) |
| L-F-NOGRL | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/b96bd874a89f07219aa62ea1f691b8bae070487f/LAGPeR/M16/d387f3a8f072487c8ae524f939c5da1c/model.safetensors) |
| L-F-NOALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/b21ed941a07ec15875fe50d487b024ee464e1f1a/LAGPeR/M17/cb30f7affb5e4dcd8a0c9e6663241950/model.safetensors) |
| L-Z-VISA-E240 | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/5283b52d757efa1f3307a2fed146b226e842f138/LAGPeR/M18/cb86e62a0347413c8f73134482bd8075/model.safetensors) |
| L-Z-AFM-GRL-ALIGN | [固定版本](https://huggingface.co/WYW211/visa-agreid/resolve/9e8d8c90111e0cd3deb8ecceea6653aa68b50e72/LAGPeR/M19/0bcf0dc9ab4045ad89e4e8e0f86d12b1/model.safetensors) |

## Course result tables

Rank-1 / mAP (%). Team results use the original official evaluator.
Published comparisons are from [ViSA Tables 1 and 4](https://arxiv.org/html/2605.18192v1). CARGO published AG uses the paper protocol, while team AG uses aerial query → ground gallery.

### CARGO paper comparison

| Method | ALL | AG | GG | AA |
| --- | --- | --- | --- | --- |
| VDT | 64.10 / 55.20 | 48.12 / 42.76 | 82.14 / 71.59 | 82.50 / 66.83 |
| DTST | 64.42 / 55.73 | 50.63 / 43.39 | 78.57 / 72.40 | 80.00 / 63.31 |
| SeCap | 68.59 / 60.19 | 69.43 / 58.94 | 86.61 / 75.42 | 80.00 / 68.08 |
| ViSA published | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | 82.50 / 67.78 |
| ViSA reproduce | 68.91 / 64.59 | 69.15 / 68.16 | 85.71 / 82.02 | 77.50 / 66.99 |
| Proposed 768D (Group 2) | 80.77 / 75.06 | 78.72 / 75.68 | 91.07 / 88.08 | 80.00 / 76.02 |

### LAGPeR paper comparison

| Method | AG | GA | GAG | Average |
| --- | --- | --- | --- | --- |
| Explain (without attribute branch) | 40.48 / 28.89 | 32.96 / 31.91 | 22.03 / 17.89 | 31.82 / 26.23 |
| VDT | 40.15 / 28.97 | 33.55 / 31.98 | 19.50 / 16.45 | 31.07 / 25.80 |
| SeCap | 41.79 / 30.37 | 35.26 / 33.42 | 24.39 / 19.24 | 33.81 / 27.68 |
| ViSA published | 41.37 / 30.42 | 35.06 / 33.59 | 25.61 / 20.31 | 34.01 / 28.11 |
| ViSA reproduce | 40.64 / 29.49 | 33.95 / 32.52 | 22.52 / 18.19 | 32.37 / 26.73 |
| Proposed 768D (Group 2) | 68.75 / 53.42 | 57.94 / 55.22 | 46.29 / 39.12 | 57.66 / 49.25 |

### CARGO paper efficiency

[ViSA Table 5](https://arxiv.org/html/2605.18192v1) device and counting conventions differ from our measurements. Published mAP follows the paper AG convention. Team FPS is measured batch-64 Aerial / Ground throughput.

| Method | AG mAP (%) | Params (M) | GFLOPs | FPS | Median latency (ms) |
| --- | --- | --- | --- | --- | --- |
| SeCap (published) | 58.94 | 130.88 | 38.81 | 276.66 | — |
| ViSA (published) | 69.00 | 271.77 | 37.53 | 429.05 | — |
| ViSA reproduce | 68.16 | 275.62 | 42.06 | 151.4 / 153.0 | 14.87 / 19.05 |
| Proposed 768D (Group 2) | 75.68 | 97.49 | 37.92 | 201.8 / 201.8 | 8.20 / 8.41 |

## Quick Start

[Environment and dataset setup](ENVIRONMENT.md) · [Reproduction commands](report/REPRODUCIBILITY.md) · [Experiment manifest](docs/PAPER_EXPERIMENTS.md) · [Submission QA](SUBMISSION_QA.md)
