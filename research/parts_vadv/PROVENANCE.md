# 來源

| 項目 | 位置 |
|---|---|
| 程式碼 | `wyw211/cv-final-project`，分支 `exp/part-local-branch`，commit `e50bb23ac7d59dbfd29925e732fb53486f66e3ac`（含 D1b 與分析腳本 `tools/analysis/`） |
| E120 訓練時的程式 | commit `768b863d0cbc96cc549d3a395083fea8bf78299e` 加未提交 patch（SHA256 `2f16e976b11bbeee1547bb7e7689bcacf74837ee4a0c5e1404ac2181b0b030ec`）。已核對：patch 套用後與 commit `ff1be32` 的 meta_arch、sampler、data build、solver 完全相同；backbone 與 defaults 只差之後新增、預設關閉的 `GRAPH_EDGE` 選項 |
| 初始化權重 | `personvit_vitb_lup_teacher_e240_s12.pth`，SHA256 `4f562d20a555d61e4677d940b8b49785c952226646a1a25d72595b4ddcd87a12`（與 PV4 相同） |
| 驗證集切分 | `CARGO_VAL*`：CARGO train 中 250 個身分（seed 0），每個身分各取一張空拍與一張地面 query；不含 test |

## 檔案

* `configs/pilots/`：E20 驗證 pilot 設定；`configs/e120/`：E120 設定（含直接 base `visa_personvit_experts4.yml`）。更上層的 `_BASE_` 檔在來源倉庫的 `configs/CARGO/`；實際生效的完整設定以 `runs/final_parts_vadv01_120ep/config.yaml` 為準。
* `runs/final_parts_vadv01_120ep/`：E120 的 resolved config、metrics、test 結果、初始化權重雜湊與來源 commit。
* `data/val/bootstrap_pairs.json`：所有配對比較（`val_bootstrap.py`，5,000 次身分 bootstrap）。
* `data/val/featsplit_concat_inv_local.json`：INV、local、concat 單獨檢索（`val_featsplit.py`）。
* `data/val/edge_stats.json`：D1／D1b 的邊權重統計（`edge_stats.py`）。
* `data/val/e120_weight_decision.txt`：事先固定的 vadv 權重選擇規則與結果。
* `data/test/dlfm_probe_*.json`：DLFM 推論診斷（`dlfm_probe.py`）。

分析腳本寫死了原作者本機的相對路徑，重用前需調整。訓練權重、特徵快取與日誌留在本機，未上傳。
