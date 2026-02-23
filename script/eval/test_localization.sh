#!/bin/bash
# Test U-Net localization model on MVTec test set
#
# Usage:
#   bash script/eval/test_localization.sh hazelnut
#   bash script/eval/test_localization.sh all

set -e

# Configuration
MVTEC_PATH="${MVTEC_PATH:-datasets/mvtec_ad}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/localization}"
OUTPUT_DIR="${OUTPUT_DIR:-results/localization}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-16}"

GPU_ID="${GPU_ID:-0}"
SAMPLE_NAME="${1:-hazelnut}"
SAVE_VIS="${SAVE_VIS:-false}"

echo "=========================================="
echo "Testing Localization Model"
echo "=========================================="
echo "Sample: ${SAMPLE_NAME}"
echo "MVTec path: ${MVTEC_PATH}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "GPU: ${GPU_ID}"
echo "=========================================="

VIS_FLAG=""
if [ "$SAVE_VIS" == "true" ]; then
    VIS_FLAG="--save_visualizations"
fi

.env/bin/python eval/test-localization.py \
    --mvtec_path "$MVTEC_PATH" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --sample_name "$SAMPLE_NAME" \
    --output_dir "$OUTPUT_DIR" \
    --image_size "$IMAGE_SIZE" \
    --batch_size "$BATCH_SIZE" \
    --gpu_id "$GPU_ID" \
    $VIS_FLAG

echo ""
echo "Testing complete!"
echo "Results saved to: ${OUTPUT_DIR}/localization_results.csv"
