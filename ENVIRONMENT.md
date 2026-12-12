# 執行環境與資料

既有 Windows 環境紀錄為 Python 3.12.16、PyTorch 2.11.0+cu126、TorchVision 0.26.0+cu126、NumPy 1.26.4、OpenCV Headless 4.11.0.86。以下整理供有需要時使用，依 GPU 驅動選用相容的 PyTorch CUDA wheel。

- `requirements-workspace.txt` 要求 NumPy >=1.26、<2。`requirements-lock.txt` 固定 NumPy 2.5.4，是另一份環境紀錄，請勿與 submission 環境混裝。
- `requirements-windows.txt` 列出原始訓練與評估依賴。若要比照上列 Windows 環境，使用 OpenCV Headless 4.11.0.86，避免同時安裝檔案內列的 `opencv-python`。

在專案根目錄準備好 Python 3.12 環境後，可依下列指令安裝適用的依賴：

```powershell
python -m pip install "torch==2.11.0+cu126" "torchvision==0.26.0+cu126" --index-url https://download.pytorch.org/whl/cu126
$packages = Get-Content .\requirements-windows.txt | Where-Object { $_ -notmatch '^\s*(#|$|opencv-python\s*$)' }
python -m pip install -r .\requirements-workspace.txt "numpy==1.26.4" "opencv-python-headless==4.11.0.86" $packages
Copy-Item .\local.example.yaml .\local.yaml
```

- **CARGO**：依 [ViSA 官方程式與來源](https://github.com/Cat-Zero/ViSA/tree/22ff906c28c63144d382c160d097b0de6f4f0510) 取得資料。將 `datasets.CARGO.root` 指向含 `train`、`query`、`gallery` 的 CARGO 根目錄。
- **LAGPeR**：自行從課程 Moodle 下載並解壓縮。將 `datasets.LAGPeR.root` 指向含 `bounding_box_train` 的 LAGPeR 根目錄，保留原始目錄與 `exp3_A2G+.txt`、`exp4_G2A+.txt`、`exp5_G2A+G.txt`。
- **初始化**： [research_lock.json](registry/research_lock.json) 列出 JX、PersonViT Teacher E240 的固定來源與 SHA256。在私有 `local.yaml` 填寫對應的路徑與 hash。每個資料集使用對應 stride 轉換：

```powershell
python tools/convert_personvit.py teacher.pth personvit_cargo.pth --stride 12 12
python tools/convert_personvit.py teacher.pth personvit_lagper.pth --stride 12 10
```

正式 E120 權重與唯讀操作見 [權重清單](weights/manifest.json)及[重現說明](report/REPRODUCIBILITY.md)。正式效能表記載原量測硬體條件。
