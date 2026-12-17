# TengTengDiff

基於 [DualAnoDiff](https://arxiv.org/abs/2408.13509) 方法的工業異常檢測與生成系統。利用 Stable Diffusion 搭配 LoRA 微調，同時生成高品質的合成異常影像與對應遮罩，用於訓練下游分割模型以進行工業缺陷檢測。

> 狀態：目前 repo 只有 2026-02-23 的初始提交，之後沒有更新。

## 專案結構

| 路徑 | 說明 |
|------|------|
| `train/stage2-dual/` | DreamBooth + LoRA 雙提示詞（blend / fg）訓練程式，參數定義在 `config/args.py`，DINOv2 / DINOv3 感知損失在 `losses/` |
| `inference/inference_dual.py` | 一次產生異常影像與對應遮罩（共用初始雜訊） |
| `inference/inference.py` | 單一提示詞推理，`script/inference/inference_stage2-dual.sh` 用它分兩次產生影像與遮罩 |
| `eval/compute-ic-lpips.py`、`eval/compute-is.py` | 生成品質指標：IC-LPIPS、Inception Score |
| `eval/train-localization.py`、`eval/test-localization.py` | 以合成資料訓練 / 測試 U-Net 異常定位模型 |
| `eval/generate_mask.py`、`eval/generate_mask_u2net.py` | 產生遮罩的輔助工具 |
| `summarize_results.py` | 彙整各 checkpoint 的評估結果 |
| `merge_images.py` | 合併影像的輔助工具 |
| `batch_scripts/generate_train_scripts.py` | 依資料集類別產生訓練腳本 |
| `script/` | 訓練、推理、評估用的 shell 腳本 |

`datasets/`、`models/`、`extra_repository/`、`all_generate*/`、`generate_data*/` 都在 `.gitignore` 中，需要自行準備。

## 環境設定

### 系統需求

- Python 3.8+
- CUDA 相容 GPU（建議 12GB+ 顯存）
- CUDA Toolkit

### 安裝

```bash
# 建立虛擬環境（script/ 內的腳本固定使用 .env/bin/python）
python -m venv .env
source .env/bin/activate

# 安裝依賴
pip install -r requirements.txt
```

`requirements.txt` 主要套件：`accelerate`、`diffusers`、`transformers`、`peft`、`xformers`、`bitsandbytes`、`lpips`、`torch-fidelity`、`torchmetrics`、`scikit-learn` 等（多數未鎖版本）。

## 資料集準備

本專案使用 [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) 資料集，包含 15 個工業產品類別。

將資料集放置於 `datasets/mvtec_ad/`，結構如下：

```
datasets/mvtec_ad/
├── bottle/
│   ├── train/good/           # 正常訓練影像
│   ├── test/
│   │   ├── good/             # 正常測試影像
│   │   └── {defect_type}/    # 異常影像（如 broken_large, contamination）
│   └── ground_truth/
│       └── {defect_type}/    # 二值遮罩
├── hazelnut/
│   ├── ...（crack, cut, hole, print）
├── cable/
│   ├── ...
└── ...（共 15 個類別）
```

**支援的 15 個類別：** bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper

## 模型準備

將以下預訓練模型放置於 `models/` 目錄：

```
models/
├── stable-diffusion-v1-5/    # Stable Diffusion v1.5 基礎模型
```

外部依賴倉庫放置於 `extra_repository/`：

```
extra_repository/
├── dinov2/                   # DINOv2 倉庫（使用 --use_dinov2_loss 時需要）
├── dinov3/                   # DINOv3 倉庫（選用；沒有時改用 torch.hub 載入 facebookresearch/dinov3）
```

## 使用方式

### 訓練

使用 DreamBooth + LoRA 對 Stable Diffusion 進行雙提示詞微調：

```bash
accelerate launch train/stage2-dual/train.py \
    --pretrained_model_name_or_path=models/stable-diffusion-v1-5 \
    --instance_data_dir=datasets/mvtec_ad \
    --mvtec_name=hazelnut \
    --mvtec_anamaly_name=hole \
    --output_dir=all_generate/hazelnut/stage2-hole-dual \
    --instance_prompt_blend="a vfx with sks" \
    --instance_prompt_fg="sks" \
    --resolution=512 \
    --train_batch_size=1 \
    --learning_rate=2e-5 \
    --lr_scheduler=constant \
    --max_train_steps=5000 \
    --rank=32 \
    --seed=32 \
    --gradient_checkpointing \
    --report_to=tensorboard
```

> 注意：參數名稱是 `--mvtec_anamaly_name`（程式中的拼法），不是 `anomaly`。

**啟用 DINOv2 感知損失：**

```bash
# 在上述命令後追加
    --use_dinov2_loss \
    --dinov2_loss_weight=1.0 \
    --dinov2_model_name=vitb14
```

**啟用 DINOv3 感知損失：**

```bash
    --use_dinov3_loss \
    --dinov3_loss_weight=0.1 \
    --dinov3_model_name=vitb16
```

**使用腳本訓練：**

```bash
bash script/train/train_stage2-dual.sh
```

腳本目前設定為 `hazelnut` / `hole`、輸出到 `test/`、`--resume_from_checkpoint="latest"`，並開啟 DINOv2 損失（權重 1）；要換類別或輸出位置請直接修改腳本開頭的變數。

**批次訓練所有類別：**

```bash
# 依資料集類別產生 batch_scripts/train_<類別>.sh 與 batch_scripts/batch_train_all.sh
python batch_scripts/generate_train_scripts.py
bash batch_scripts/batch_train_all.sh
```

> `generate_train_scripts.py` 讀取資料集的路徑（`dataset_path`）寫死成作者機器上的絕對路徑，使用前請改成自己的 `datasets/mvtec_ad`。

### 推理

生成合成異常影像與遮罩配對：

```bash
python inference/inference_dual.py \
    --model_name=models/stable-diffusion-v1-5 \
    --lora_weights=all_generate/hazelnut/stage2-hole-dual/checkpoint-5000 \
    --prompt_blend="a vfx with sks" \
    --prompt_fg="sks" \
    --num_images=100 \
    --num_inference_steps=100 \
    --guidance_scale=1.0 \
    --seed=42 \
    --output_dir=generate_data/hazelnut/stage2-hole-dual/checkpoint-5000
```

`inference_dual.py` 的結果保存在：
- `{output_dir}/image/` — 完整異常影像
- `{output_dir}/fg/` — 異常區域遮罩

若 `image/` 已有影像，會從現有數量接著生成。預設 blend 與 fg 共用初始雜訊（`--share_latents`，可用 `--no_share_latents` 關閉）；另有 `--use_fp16`、`--enable_xformers`、`--enable_vae_slicing`、`--enable_model_cpu_offload` 等節省顯存的選項。

**使用腳本推理：**

```bash
bash script/inference/inference_stage2-dual.sh
```

此腳本改用 `inference/inference.py`，以相同 seed 分兩次推理，結果分別存到 `{輸出目錄}/blend/`（異常影像）與 `{輸出目錄}/fg/`（遮罩）。

### 評估

#### 執行所有評估指標

```bash
# 方式 1：指定類別名稱
bash script/eval/eval_all.sh hazelnut generate_data datasets/mvtec_ad 0

# 方式 2：直接指定影像路徑（路徑需以 /image 結尾）
bash script/eval/eval_all.sh generate_data/hazelnut/stage2-hole-dual/checkpoint-5000/image datasets/mvtec_ad 0
```

#### 個別指標

**IC-LPIPS（Intra-Cluster LPIPS）— 衡量生成多樣性：**

```bash
python eval/compute-ic-lpips.py \
    --sample_name hazelnut \
    --generate_data_path generate_data \
    --mvtec_path datasets/mvtec_ad \
    --output ic_lpips_results.csv
```

**Inception Score — 衡量生成品質與多樣性：**

```bash
python eval/compute-is.py \
    --sample_name hazelnut \
    --generate_data_path generate_data \
    --output IS_results.csv
```

> 這兩支程式的 `--generate_data_path`、`--mvtec_path` 預設值是作者機器上的絕對路徑，請務必明確傳入。

#### 彙整結果

```bash
python summarize_results.py \
    --generate-dir generate_data/hazelnut \
    --anomalies crack hole print cut
```

另可用 `--checkpoints`（預設 `1000 2000 3000 4000 5000`）與 `--output-name` 指定要彙整的 checkpoint 與輸出檔名。

### 定位模型

使用合成資料訓練異常分割模型（U-Net）：

**訓練分割模型：**

```bash
bash script/eval/train_localization.sh hazelnut
```

**測試分割模型：**

```bash
bash script/eval/test_localization.sh hazelnut
```

兩支腳本可用環境變數覆寫設定，例如 `MVTEC_PATH`、`GENERATED_PATH`、`OUTPUT_DIR`（預設 `checkpoints/localization`）、`CHECKPOINT_STEP`、`EPOCHS`、`BATCH_SIZE`、`LR`、`IMAGE_SIZE`、`GPU_ID`。

**定位評估指標：** 影像級 AUROC、AP、F1（最佳閾值），像素級 AUROC、AP，以及 AU-PRO

## 主要參數說明

### 訓練參數（`train/stage2-dual/config/args.py`）

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--resolution` | 512 | 影像解析度 |
| `--train_batch_size` | 4 | 批次大小 |
| `--learning_rate` | 5e-4 | 學習率 |
| `--max_train_steps` | - | 最大訓練步數 |
| `--rank` | 4 | LoRA 秩（建議 32） |
| `--seed` | - | 隨機種子 |
| `--checkpointing_steps` | 500 | 檢查點儲存間隔 |
| `--gradient_checkpointing` | false | 梯度檢查點（節省顯存） |
| `--output_dir` | lora-dreambooth-model | 輸出目錄 |
| `--report_to` | tensorboard | 訓練紀錄 |

### 感知損失參數

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--use_dinov2_loss` | false | 啟用 DINOv2 感知損失 |
| `--dinov2_loss_weight` | 0.1 | DINOv2 損失權重 |
| `--dinov2_model_name` | vitb14 | DINOv2 模型變體 (vits14/vitb14/vitl14/vitg14) |
| `--use_dinov3_loss` | false | 啟用 DINOv3 感知損失 |
| `--dinov3_loss_weight` | 0.1 | DINOv3 損失權重 |
| `--dinov3_model_name` | vitb16 | DINOv3 模型變體 (vits16/vitb16/vitl16/vith16) |
| `--use_alignment_loss` | false | 啟用 blend/fg 空間對齊損失 |
| `--alignment_loss_weight` | 0.1 | 對齊損失權重 |

### 推理參數（`inference/inference_dual.py`）

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--num_images` | 100 | 生成影像數量 |
| `--num_inference_steps` | 50 | 去噪步數（上方範例用 100） |
| `--guidance_scale` | 2.5 | CFG 引導尺度（上方範例用 1.0） |
| `--negative_prompt` | - | 負向提示詞 |
| `--seed` | - | 隨機種子（確保 blend/fg 對齊） |
