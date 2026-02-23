#!/bin/bash
# Generate binary masks using U-2-Net for localization evaluation
#
# Usage:
#   bash script/eval/generate_mask_u2net.sh hazelnut
#   bash script/eval/generate_mask_u2net.sh all

set -e

# Configuration
GENERATED_PATH="${GENERATED_PATH:-generate_data_ohwx_zwx_mse_dino}"
MVTEC_PATH="${MVTEC_PATH:-datasets/mvtec_ad}"
U2NET_WEIGHTS="${U2NET_WEIGHTS:-models/u2net.pth}"
METHOD="${METHOD:-u2net}"  # u2net or subtraction
CHECKPOINT_STEP="${CHECKPOINT_STEP:-}"
GPU_ID="${GPU_ID:-0}"

SAMPLE_NAME="${1:-hazelnut}"

echo "=========================================="
echo "Generating masks using ${METHOD}"
echo "=========================================="
echo "Sample: ${SAMPLE_NAME}"
echo "Generated path: ${GENERATED_PATH}"
echo "U2Net weights: ${U2NET_WEIGHTS}"
echo "GPU: ${GPU_ID}"
echo "=========================================="

if [ "$SAMPLE_NAME" == "all" ]; then
    SAMPLES="capsule bottle carpet leather pill transistor tile cable zipper toothbrush metal_nut hazelnut screw grid wood"
else
    SAMPLES="$SAMPLE_NAME"
fi

CKPT_ARG=""
if [ -n "$CHECKPOINT_STEP" ]; then
    CKPT_ARG="--checkpoint_step $CHECKPOINT_STEP"
fi

for sample in $SAMPLES; do
    echo ""
    echo "Processing: $sample"

    .env/bin/python eval/generate_mask_u2net.py \
        --generated_path "$GENERATED_PATH" \
        --sample_name "$sample" \
        --method "$METHOD" \
        --mvtec_path "$MVTEC_PATH" \
        --u2net_weights "$U2NET_WEIGHTS" \
        --gpu_id "$GPU_ID" \
        $CKPT_ARG
done

echo ""
echo "Mask generation complete!"
