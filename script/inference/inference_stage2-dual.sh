export MVTEC_NAME="hazelnut"

export MODEL_NAME="models/stable-diffusion-v1-5"

# export ANOMALIES=("crack" "cut" "hole" "print")
export ANOMALIES=("hole")

# export CHECKPOINT_STEPS=(1000 2000 3000 4000 5000)
export CHECKPOINT_STEPS=(5000)

# 固定 seed 確保異常影像和遮罩對齊
export SEED=42
export NUM_IMAGES=5
export NUM_INFERENCE_STEPS=100
export GUIDANCE_SCALE=1.0

for ANOMALIE in "${ANOMALIES[@]}"; do
    export INSTANCE_PROMPT_BLEND="a vfx with sks"
    export INSTANCE_PROMPT_FG="sks"

    for CHECKPOINT_STEP in "${CHECKPOINT_STEPS[@]}"; do

        export LORA_WEIGHTS="all_generate/$MVTEC_NAME/stage2-$ANOMALIE-dual/checkpoint-$CHECKPOINT_STEP"
        export OUTPUT_DIR_BASE="generate_data/$MVTEC_NAME/stage2-$ANOMALIE-dual/checkpoint-$CHECKPOINT_STEP"

        # ==================== 生成異常影像 ====================
        export OUTPUT_DIR_IMAGE="${OUTPUT_DIR_BASE}/blend"

        echo "=================================================="
        echo "Stage 2 推理 - 步驟 1/2：生成異常影像"
        echo "類別: $MVTEC_NAME"
        echo "異常: $ANOMALIE"
        echo "Prompt: $INSTANCE_PROMPT_BLEND"
        echo "檢查點: checkpoint-$CHECKPOINT_STEP"
        echo "LORA_WEIGHTS: $LORA_WEIGHTS"
        echo "OUTPUT_DIR: $OUTPUT_DIR_IMAGE"
        echo "SEED: $SEED"
        echo "=================================================="

        CUDA_VISIBLE_DEVICES=0 python inference/inference.py \
            --model_name=$MODEL_NAME \
            --lora_weights=$LORA_WEIGHTS \
            --num_images=$NUM_IMAGES \
            --prompt="$INSTANCE_PROMPT_BLEND" \
            --num_inference_steps=$NUM_INFERENCE_STEPS \
            --guidance_scale=$GUIDANCE_SCALE \
            --seed=$SEED \
            --output_dir=$OUTPUT_DIR_IMAGE \
            --enable_xformers \
            --enable_vae_slicing

        # ==================== 生成異常遮罩 ====================
        export OUTPUT_DIR_MASK="${OUTPUT_DIR_BASE}/fg"

        echo "=================================================="
        echo "Stage 2 推理 - 步驟 2/2：生成異常遮罩"
        echo "類別: $MVTEC_NAME"
        echo "異常: $ANOMALIE"
        echo "Prompt: $INSTANCE_PROMPT_FG"
        echo "檢查點: checkpoint-$CHECKPOINT_STEP"
        echo "LORA_WEIGHTS: $LORA_WEIGHTS"
        echo "OUTPUT_DIR: $OUTPUT_DIR_MASK"
        echo "SEED: $SEED (與異常影像相同，確保對齊)"
        echo "=================================================="

        CUDA_VISIBLE_DEVICES=0 python inference/inference.py \
            --model_name=$MODEL_NAME \
            --lora_weights=$LORA_WEIGHTS \
            --num_images=$NUM_IMAGES \
            --prompt="$INSTANCE_PROMPT_FG" \
            --num_inference_steps=$NUM_INFERENCE_STEPS \
            --guidance_scale=$GUIDANCE_SCALE \
            --seed=$SEED \
            --output_dir=$OUTPUT_DIR_MASK \
            --enable_xformers \
            --enable_vae_slicing

        echo "=================================================="
        echo "完成！異常影像和遮罩已使用相同 seed ($SEED) 生成"
        echo "異常影像: $OUTPUT_DIR_IMAGE"
        echo "異常遮罩: $OUTPUT_DIR_MASK"
        echo "=================================================="
    done
done