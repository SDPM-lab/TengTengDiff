#!/bin/bash
# Train U-Net localization model using synthetic anomaly data
#
# Usage:
#   bash script/eval/train_localization.sh hazelnut
#   bash script/eval/train_localization.sh all

set -e

# Configuration
MVTEC_PATH="${MVTEC_PATH:-datasets/mvtec_ad}"
GENERATED_PATH="${GENERATED_PATH:-generate_data_ohwx_zwx_mse_dino}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/localization}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-5000}"

# Training parameters
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-0.0001}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
EVAL_INTERVAL="${EVAL_INTERVAL:-10}"

GPU_ID="${GPU_ID:-0}"
SAMPLE_NAME="${1:-hazelnut}"

echo "=========================================="
echo "Training Localization Model"
echo "=========================================="
echo "Sample: ${SAMPLE_NAME}"
echo "MVTec path: ${MVTEC_PATH}"
echo "Generated path: ${GENERATED_PATH}"
echo "Checkpoint step: ${CHECKPOINT_STEP}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Epochs: ${EPOCHS}"
echo "Batch size: ${BATCH_SIZE}"
echo "Learning rate: ${LR}"
echo "GPU: ${GPU_ID}"
echo "=========================================="

.env/bin/python eval/train-localization.py \
    --mvtec_path "$MVTEC_PATH" \
    --generated_path "$GENERATED_PATH" \
    --sample_name "$SAMPLE_NAME" \
    --checkpoint_step "$CHECKPOINT_STEP" \
    --output_dir "$OUTPUT_DIR" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --image_size "$IMAGE_SIZE" \
    --eval_interval "$EVAL_INTERVAL" \
    --gpu_id "$GPU_ID"

echo ""
echo "Training complete!"
echo "Checkpoints saved to: ${OUTPUT_DIR}/${SAMPLE_NAME}"
