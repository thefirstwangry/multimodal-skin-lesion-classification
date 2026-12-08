# Multimodal Skin Lesion Classification

用 **皮膚鏡影像 + 病患 metadata（性別、年齡、病灶部位…）** 做黑色素瘤（melanoma）二元分類的多模態實驗專案。
影像分支以 **EfficientNet**（`efficientnet_pytorch`）為骨幹，metadata 分支則比較多種特徵擷取方法與融合方式，另外也比較不同的不平衡資料損失函數。

資料集：ISIC 2020（256×256 resized 版本，請見下方「資料準備」）

---

## 目錄

1. [專案結構](#1-專案結構)
2. [實驗對照表](#2-實驗對照表)
3. [環境安裝](#3-環境安裝)
4. [資料準備](#4-資料準備)
5. [訓練與輸出](#5-訓練與輸出)
6. [版本控制流程](#6-版本控制流程)
7. [待整理事項](#7-待整理事項)

---

## 1. 專案結構

### 必要檔案（核心）

```
multimodal-skin-lesion-classification/
├── dataset.py                      # 共用：MelanomaDataset、get_df()、get_transforms()、metadata 前處理
├── models.py                       # Baseline：EfficientNet + MLP(meta) concat；也放共用的 GradualWarmupSchedulerV2
│
├── train.py                        # Stage 1  Baseline（CrossEntropy）
├── cnn_train.py / cnn_models.py    # Stage 1  CNN 對照組
├── efn_1dcnn_train.py / efn_1dcnn_models.py       # Stage 2  meta 用 1D-CNN 擷取特徵
├── efn_tabnet_train.py / efn_tabnet_models.py     # Stage 2  meta 用 TabNet 風格（GLU gating）
├── efn_mlp_atten_train.py / efn_mlp_atten_models.py     # Stage 3  meta 產生 attention mask（Sigmoid）乘上影像特徵
├── efn_mlp_product_train.py / efn_mlp_product_models.py # Stage 3  影像特徵 × meta 特徵（element-wise product）
├── efn_mlp_orig_focal_train.py     # Stage 4  Baseline 架構 + Focal Loss
├── efn_mlp_orig_lwce_train.py      # Stage 4  Baseline 架構 + 加權 CrossEntropy（--loss-type lwce）
├── optuna_train.py                 # Focal Loss 版本的超參數搜尋（Optuna + Early Stopping）
├── multi_classification.py         # 多類別分類器（EfficientNet-b2，可選 wandb）
│
├── melanoma_external_256/
│   ├── train.csv                   # 訓練標籤 + metadata（image_name, sex, age_approx, anatom_site..., target）
│   ├── test.csv                    # 測試集 metadata
│   ├── train-metadata.csv
│   ├── train/train/*.jpg           # ← 影像需自行下載（不進 git）
│   └── test/test/*.jpg             # ← 影像需自行下載（不進 git）
│
├── pytorch_conda.yml               # Conda 環境
├── requirements_version.txt        # 主要套件版本紀錄
└── .gitignore
```

### 執行時產生（不進 git）

| 資料夾 | 內容 |
| --- | --- |
| `weights/` | `{save-name}_best.pth`、`{save-name}_final.pth` |
| `logs/` | 每 epoch 紀錄 `{save-name}.txt`、最佳 epoch 明細 `*_best_detail.csv`、`*_metrics.xlsx`、分析圖 `analysis_*.png` |
| `__pycache__/` | Python 快取 |

### 非必要／建議移出的檔案

以下檔案目前在 repo 中，但**不屬於主要實驗流程**，建議刪除或搬到 `backup_code/`（見 [7. 待整理事項](#7-待整理事項)）：

| 檔案 | 原因 |
| --- | --- |
| `efn_mlp_atten_multi_classification.py` | 與 `multi_classification.py` 內容完全相同 |
| `test.csv`（根目錄） | 與 `melanoma_external_256/test.csv` 完全相同 |
| `.py` | 舊的 `atten_dataset.py` 被改名殘留，已無程式引用 |
| `dnn_models.py` | 已無任何訓練腳本 import |
| `train_efn.py` | 早期 BasicCNN baseline，已由 `cnn_train.py` 取代 |
| `chrue_ver_train.py`、`new_train.py` | Focal Loss 訓練的變體（`new_train.py` 改用 AdamW + CosineAnnealingLR），可視需要合併回 `efn_mlp_orig_focal_train.py` |
| `mlb_wpa.db`、`wpa_db.py`、`web_wpa.py`、`wpa_re288_calculator.py`、`re288_wpa.csv`、`re288_wpa.csv:Zone.Identifier`、`baseline_wpa_matrix.csv` | 棒球 WPA 專案，與本專案無關 |
| `note.txt` | 個人指令筆記 |
| `relience.md` | 實驗對照表，已整合進本 README |
| `dnn_analysis_results2/`、`2logs/` | 舊的實驗輸出，建議加進 `.gitignore` |

---

## 2. 實驗對照表

所有訓練腳本都使用 `dataset.py` 讀資料，最後以 `multi_classification.py` 做多類別分類（Attention 版本原本使用 `efn_mlp_atten_multi_classification.py`，兩者內容相同）。

| Stage | 實驗 | 訓練腳本 | 模型檔 | Meta 特徵擷取 | 融合方式 | Loss |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Baseline | `train.py` | `models.py` | MLP (512→128) | Concat | CE |
| 1 | CNN | `cnn_train.py` | `cnn_models.py` | MLP | Concat | CE |
| 2 | 1D-CNN | `efn_1dcnn_train.py` | `efn_1dcnn_models.py` | MLP (512→128) → 1D-CNN | Concat | CE |
| 2 | TabNet | `efn_tabnet_train.py` | `efn_tabnet_models.py` | TabNet 風格 GLU | Concat | CE |
| 2 | XGBoost | （尚未實作） | – | – | – | – |
| 3 | Attention | `efn_mlp_atten_train.py` | `efn_mlp_atten_models.py` | MLP → Sigmoid mask | 影像特徵 × mask | CE |
| 3 | Product | `efn_mlp_product_train.py` | `efn_mlp_product_models.py` | MLP → 影像特徵維度 | Element-wise product | CE |
| 4 | Focal Loss | `efn_mlp_orig_focal_train.py` | `models.py` | MLP | Concat | Focal (γ=2) |
| 4 | LWCE | `efn_mlp_orig_lwce_train.py` | `models.py` | MLP | Concat | 加權 CE（預設權重 1.0,9.0） |
| – | 超參數搜尋 | `optuna_train.py` | `models.py` | MLP | Concat | Focal（γ、pos weight 由 Optuna 搜尋） |

**使用的 metadata 特徵**（`dataset.py` → `get_meta_data()`）：
`sex`、`age_approx`（/90）、`n_images`（每位病患影像數，log1p）、`image_size`（檔案大小，log）、`anatom_site_general_challenge`（one-hot，`site_*`）

---

## 3. 環境安裝

需要 NVIDIA 顯卡（請先更新顯卡驅動）。

```bash
git clone https://github.com/thefirstwangry/multimodal-skin-lesion-classification.git
cd multimodal-skin-lesion-classification

conda env create -f pytorch_conda.yml
conda activate melanoma_pytorch_env

# pytorch_conda.yml 沒有列到、但程式有用到的套件
pip install warmup-scheduler focal_loss_torch optuna wandb
```

確認 CUDA 可用：

```bash
python -c "import torch; print(f'CUDA 可用: {torch.cuda.is_available()}'); print(f'顯卡型號: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"無\"}')"
```

主要版本：Python 3.10、PyTorch 2.5.1 + CUDA 12.1、`efficientnet-pytorch==0.7.1`、numpy < 2.0。

---

## 4. 資料準備

GitHub 上**沒有影像檔**，請自行下載：
[ISIC 2020 JPG 224x224 resized（Kaggle）](https://www.kaggle.com/datasets/nischaydnk/isic-2020-jpg-224x224-resized)

`dataset.py` 讀取的路徑是 `{data-dir}/train/train/{image_name}.jpg` 與 `{data-dir}/test/test/{image_name}.jpg`，所以請整理成：

```
melanoma_external_256/
├── train.csv
├── test.csv
├── train/
│   └── train/
│       ├── ISIC_0015719.jpg
│       └── ...
└── test/
    └── test/
        └── ...
```

再建立輸出資料夾：

```bash
mkdir -p weights logs
```

---

## 5. 訓練與輸出

各訓練腳本共用以下參數：

| 參數 | 說明 | 預設 |
| --- | --- | --- |
| `--save-name` | 輸出檔名前綴（必填） | – |
| `--data-dir` | 資料夾 | `.` |
| `--image-size` | 輸入影像大小（必填） | – |
| `--enet-type` | EfficientNet 版本，例如 `efficientnet-b2`（必填） | – |
| `--use-meta` | 啟用 metadata 分支（多模態） | 關閉 |
| `--n-epochs` | epoch 數 | 多數為 20（`optuna_train.py` 為 15） |
| `--batch-size` | batch size | 64 |
| `--init-lr` | 初始學習率 | 3e-5 |
| `--n-meta-dim` | meta MLP 隱藏層維度 | `512,128` |
| `--model-dir` / `--log-dir` | 權重／log 輸出資料夾 | `./weights` / `./logs` |
| `--CUDA_VISIBLE_DEVICES` | 使用的 GPU | `0` |

範例：

```bash
# Baseline（多模態）
python train.py --save-name efficientnetb2_256_20ep --data-dir ./melanoma_external_256/ \
    --image-size 256 --enet-type efficientnet-b2 --n-epochs 20 --use-meta

# Focal Loss
python efn_mlp_orig_focal_train.py --save-name efficientnetb2_256_20ep_focal --data-dir ./melanoma_external_256/ \
    --image-size 256 --enet-type efficientnet-b2 --n-epochs 20 --use-meta

# 加權 CE
python efn_mlp_orig_lwce_train.py --save-name efficientnetb2_256_20ep_lwce --data-dir ./melanoma_external_256/ \
    --image-size 256 --enet-type efficientnet-b2 --use-meta --loss-type lwce --lwce-weights 1.0,9.0

# Optuna 超參數搜尋
python optuna_train.py --save-name optuna_focal --data-dir ./melanoma_external_256/ \
    --image-size 256 --enet-type efficientnet-b2 --use-meta --n-trials 20 --patience 4
```

其他腳本專屬參數：
- `efn_1dcnn_train.py`、`efn_tabnet_train.py`：`--cnn-out-channels`（預設 32）
- `efn_tabnet_train.py`：`--patience`（Early Stopping，預設 10）

訓練過程使用 Adam + 1 epoch warmup（`GradualWarmupSchedulerV2`）+ Cosine 學習率排程，評估指標包含 AUC、PR-AUC、accuracy、precision、recall、F1。

---

## 6. 版本控制流程

### 第一次設定

1. 申辦 GitHub 帳號，把 GitHub ID 或 email 給專案負責人加入團隊
2. 安裝 git（Windows 請安裝 git for windows），然後：
   ```bash
   git config --global user.name "name"
   git config --global user.email "Email"
   ```
3. 設定個人 token：GitHub Settings → Developer settings → Personal access tokens (classic) → Generate new token (classic)
   - Note 填 `my_project`，期限選 No expiration
   - **勾選 repo（所有權限）**
   - 產生的 token 請複製下來存好（push 時當作密碼使用）

### 開發前

```bash
git checkout main
git pull origin main
git checkout -b describe_ur_request   # 用分支名簡述這次要改的東西
```

### 開發完成後

```bash
git add filename
git commit -m "一句話敘述本次修改的主要工作"
git push origin describe_ur_request
```

然後到 GitHub 開 Pull Request 合併回 `main`。

### 注意

- **不要**把影像、`weights/`、`logs/`、`*.pth` 推上 GitHub（已寫在 `.gitignore`）
- 新增實驗時請依照命名規則：`efn_<meta擷取方式>_<融合方式>_train.py` / `..._models.py`，並更新本 README 的實驗對照表

---

## 7. 待整理事項

- [ ] 移除或封存「非必要檔案」表中的檔案
- [ ] 把 `warmup-scheduler`、`focal_loss_torch`、`optuna`、`wandb` 補進 `pytorch_conda.yml`
- [ ] `Swish` / `GradualWarmupSchedulerV2` 在多個檔案重複定義，可統一從 `models.py` import
- [ ] `.gitignore` 補上 `dnn_analysis_results2/`、`*.db`、`*:Zone.Identifier`
- [ ] Stage 2 XGBoost 實驗尚未實作
