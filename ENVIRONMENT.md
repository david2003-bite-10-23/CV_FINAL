# 環境

目前本機有 `visa-v75-local`、CUDA 與 RTX 3080 Ti Laptop GPU。核心依 `requirements-lock.txt` 和 `requirements-windows.txt`，工作區工具另依 `requirements-workspace.txt`。依 GPU 驅動選可用的相容 PyTorch／TorchVision 版本，保留每個 run 的 resolved 環境。從 `local.example.yaml` 配置合法資料與初始化檔的路徑和 SHA256。Windows 採同步資料讀取的精確 resume profile。LAGPeR PersonViT 需由原 Teacher E240 用 `--stride 12 10` 轉換並鎖定 hash。

```powershell
python -m pip install -r requirements-windows.txt
python -m pip install -r requirements-workspace.txt
python -m unittest discover -s tests -v
```

## LAGPeR 資料集

請自行登入課程 Moodle，下載 LAGPeR 並在本機解壓縮。在 `local.yaml` 的 `datasets.LAGPeR.root` 填入解壓後的 `LAGPeR` 資料夾路徑。該資料夾下應有 `bounding_box_train`，並保留 Moodle 壓縮檔提供的目錄結構和 `exp3_A2G+.txt`、`exp4_G2A+.txt`、`exp5_G2A+G.txt`。工作區從該本機路徑讀取資料，正式訓練前仍需核對 baseline 的實際步數。

## Initialization and quick start

Use Python 3.12 with a CUDA-enabled PyTorch/TorchVision pair for training or evaluation. See the dependency files and install the matching wheel for your GPU before the remaining requirements. Copy local.example.yaml to local.yaml in the extracted directory. This local file must stay out of the submission.

- CARGO uses the official dataset tree described by the [official ViSA repository](https://github.com/Cat-Zero/ViSA/tree/22ff906c28c63144d382c160d097b0de6f4f0510). Set datasets.CARGO.root to the extracted CARGO directory.
- Fetch authorized initialization only from the source and revision in [research_lock.json](registry/research_lock.json). Set the JX path, Teacher E240 original path and both converted paths in local.yaml. The lock records original file SHA256 and converted tensor SHA256.
- Convert Teacher E240 with python tools/convert_personvit.py teacher.pth personvit_cargo.pth --stride 12 12 for CARGO and python tools/convert_personvit.py teacher.pth personvit_lagper.pth --stride 12 10 for LAGPeR. The local preflight validates the converted tensor digest before training.

See [reproduction commands](report/REPRODUCIBILITY.md) for the read-only weight replay, examples, benchmark and local training.
