#!/bin/bash
# Generate binary masks for localization evaluation
#
# Methods:
#   - subtraction: Compare anomaly with normal images (recommended for full anomaly images)
#   - threshold: Simple threshold on fg images (for dual inference output)
#   - otsu: Otsu's automatic thresholding
#
# Usage:
#   bash script/eval/generate_mask.sh hazelnut
#   bash script/eval/generate_mask.sh all
#   METHOD=subtraction bash script/eval/generate_mask.sh hazelnut

set -e

# Configuration
GENERATED_PATH="${GENERATED_PATH:-generate_data_ohwx_zwx_mse_dino}"
MVTEC_PATH="${MVTEC_PATH:-datasets/mvtec_ad}"
METHOD="${METHOD:-subtraction}"  # subtraction, threshold, adaptive, otsu
THRESHOLD="${THRESHOLD:-30}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-}"

SAMPLE_NAME="${1:-hazelnut}"

echo "=========================================="
echo "Generating masks for: ${SAMPLE_NAME}"
echo "Generated path: ${GENERATED_PATH}"
echo "MVTec path: ${MVTEC_PATH}"
echo "Method: ${METHOD}"
echo "Threshold: ${THRESHOLD}"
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

    .env/bin/python eval/generate_mask.py \
        --generated_path "$GENERATED_PATH" \
        --sample_name "$sample" \
        --mvtec_path "$MVTEC_PATH" \
        --batch \
        --method "$METHOD" \
        --threshold "$THRESHOLD" \
        $CKPT_ARG
done

echo ""
echo "Mask generation complete!"
