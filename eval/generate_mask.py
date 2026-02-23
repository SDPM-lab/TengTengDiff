"""
Generate binary masks from foreground (fg) images.

The fg images contain the anomaly region on a neutral background.
This script converts them to binary masks using thresholding or background subtraction.

Usage:
    python generate_mask.py \
        --input_dir generate_data/hazelnut/stage2-hole-dual/checkpoint-5000/fg \
        --output_dir generate_data/hazelnut/stage2-hole-dual/checkpoint-5000/mask \
        --method threshold

    # Or batch process all anomalies:
    python generate_mask.py \
        --generated_path generate_data \
        --sample_name hazelnut \
        --batch
"""

import argparse
import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


def generate_mask_threshold(fg_image, threshold=30, morph_kernel=5):
    """
    Generate mask using threshold on difference from background.

    Args:
        fg_image: Foreground image (PIL Image or numpy array)
        threshold: Threshold value for binary mask
        morph_kernel: Kernel size for morphological operations

    Returns:
        Binary mask (numpy array, 0-255)
    """
    if isinstance(fg_image, Image.Image):
        fg_image = np.array(fg_image)

    # Convert to grayscale
    if len(fg_image.shape) == 3:
        gray = cv2.cvtColor(fg_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = fg_image

    # Estimate background color (using corners or median)
    h, w = gray.shape
    corners = [
        gray[:10, :10].mean(),
        gray[:10, -10:].mean(),
        gray[-10:, :10].mean(),
        gray[-10:, -10:].mean()
    ]
    bg_color = np.median(corners)

    # Calculate difference from background
    diff = np.abs(gray.astype(float) - bg_color)

    # Also check for color differences in RGB
    if len(fg_image.shape) == 3:
        # Calculate color difference
        bg_colors = []
        for c in range(3):
            channel = fg_image[:, :, c]
            corner_vals = [
                channel[:10, :10].mean(),
                channel[:10, -10:].mean(),
                channel[-10:, :10].mean(),
                channel[-10:, -10:].mean()
            ]
            bg_colors.append(np.median(corner_vals))

        color_diff = np.zeros_like(gray, dtype=float)
        for c in range(3):
            color_diff += np.abs(fg_image[:, :, c].astype(float) - bg_colors[c])
        color_diff = color_diff / 3

        # Combine grayscale and color differences
        diff = np.maximum(diff, color_diff)

    # Apply threshold
    mask = (diff > threshold).astype(np.uint8) * 255

    # Morphological operations to clean up
    if morph_kernel > 0:
        kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def generate_mask_adaptive(fg_image, block_size=11, c=2, morph_kernel=5):
    """
    Generate mask using adaptive thresholding.

    Args:
        fg_image: Foreground image
        block_size: Block size for adaptive threshold
        c: Constant subtracted from mean
        morph_kernel: Kernel size for morphological operations

    Returns:
        Binary mask
    """
    if isinstance(fg_image, Image.Image):
        fg_image = np.array(fg_image)

    # Convert to grayscale
    if len(fg_image.shape) == 3:
        gray = cv2.cvtColor(fg_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = fg_image

    # Estimate background
    h, w = gray.shape
    corners = [
        gray[:10, :10].mean(),
        gray[:10, -10:].mean(),
        gray[-10:, :10].mean(),
        gray[-10:, -10:].mean()
    ]
    bg_color = int(np.median(corners))

    # Create difference image
    diff = np.abs(gray.astype(float) - bg_color).astype(np.uint8)

    # Adaptive threshold on difference
    mask = cv2.adaptiveThreshold(
        diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, -c
    )

    # Morphological operations
    if morph_kernel > 0:
        kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def generate_mask_otsu(fg_image, morph_kernel=5):
    """
    Generate mask using Otsu's thresholding.

    Args:
        fg_image: Foreground image
        morph_kernel: Kernel size for morphological operations

    Returns:
        Binary mask
    """
    if isinstance(fg_image, Image.Image):
        fg_image = np.array(fg_image)

    # Convert to grayscale
    if len(fg_image.shape) == 3:
        gray = cv2.cvtColor(fg_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = fg_image

    # Estimate background
    h, w = gray.shape
    corners = [
        gray[:10, :10].mean(),
        gray[:10, -10:].mean(),
        gray[-10:, :10].mean(),
        gray[-10:, -10:].mean()
    ]
    bg_color = int(np.median(corners))

    # Create difference image
    diff = np.abs(gray.astype(float) - bg_color).astype(np.uint8)

    # Otsu's threshold
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological operations
    if morph_kernel > 0:
        kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def generate_mask_subtraction(anomaly_image, normal_images, threshold=30, morph_kernel=5):
    """
    Generate mask by comparing anomaly image with normal reference images.

    This method finds the best matching normal image and computes the difference
    to locate anomaly regions.

    Args:
        anomaly_image: Anomaly image (PIL Image or numpy array)
        normal_images: List of normal reference images
        threshold: Threshold for binary mask
        morph_kernel: Kernel size for morphological operations

    Returns:
        Binary mask (numpy array, 0-255)
    """
    if isinstance(anomaly_image, Image.Image):
        anomaly_np = np.array(anomaly_image.convert('RGB')).astype(float)
    else:
        anomaly_np = anomaly_image.astype(float)

    h, w = anomaly_np.shape[:2]

    # Find best matching normal image
    best_diff = None
    min_bg_diff = float('inf')

    for normal_image in normal_images:
        if isinstance(normal_image, Image.Image):
            normal_np = np.array(normal_image.convert('RGB').resize((w, h))).astype(float)
        else:
            normal_np = cv2.resize(normal_image, (w, h)).astype(float)

        # Calculate per-pixel RGB difference
        diff = np.sqrt(np.sum((anomaly_np - normal_np) ** 2, axis=2))

        # Estimate background difference using corners
        corner_size = min(20, h // 10, w // 10)
        corners = [
            diff[:corner_size, :corner_size].mean(),
            diff[:corner_size, -corner_size:].mean(),
            diff[-corner_size:, :corner_size].mean(),
            diff[-corner_size:, -corner_size:].mean()
        ]
        bg_diff = np.median(corners)

        if bg_diff < min_bg_diff:
            min_bg_diff = bg_diff
            best_diff = diff

    if best_diff is None:
        # Fallback if no normal images
        return generate_mask_otsu(anomaly_image, morph_kernel)

    # Normalize difference
    best_diff = best_diff - best_diff.min()
    if best_diff.max() > 0:
        best_diff = best_diff / best_diff.max() * 255

    # Apply threshold
    mask = (best_diff > threshold).astype(np.uint8) * 255

    # Morphological operations
    if morph_kernel > 0:
        kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def load_normal_images(mvtec_path, sample_name, max_images=10):
    """Load normal images from MVTec dataset."""
    normal_dir = os.path.join(mvtec_path, sample_name, 'train', 'good')
    if not os.path.exists(normal_dir):
        return []

    images = []
    for img_name in sorted(os.listdir(normal_dir))[:max_images]:
        if img_name.endswith(('.png', '.jpg')):
            img_path = os.path.join(normal_dir, img_name)
            images.append(Image.open(img_path))

    return images


def process_directory(input_dir, output_dir, method='threshold', normal_images=None, **kwargs):
    """
    Process all images in a directory.

    Args:
        input_dir: Input directory containing fg/anomaly images
        output_dir: Output directory for masks
        method: Mask generation method ('threshold', 'adaptive', 'otsu', 'subtraction')
        normal_images: Normal reference images (for subtraction method)
        **kwargs: Additional arguments for the method
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get method function
    methods = {
        'threshold': generate_mask_threshold,
        'adaptive': generate_mask_adaptive,
        'otsu': generate_mask_otsu
    }

    # Process images
    image_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

    for img_name in tqdm(image_files, desc=f"Generating masks ({method})"):
        img_path = os.path.join(input_dir, img_name)
        out_path = os.path.join(output_dir, img_name)

        # Skip if already exists
        if os.path.exists(out_path):
            continue

        try:
            image = Image.open(img_path).convert('RGB')

            if method == 'subtraction' and normal_images:
                mask = generate_mask_subtraction(image, normal_images, **kwargs)
            else:
                mask_func = methods.get(method, generate_mask_threshold)
                mask = mask_func(image, **kwargs)

            # Save mask
            cv2.imwrite(out_path, mask)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")


def batch_process(generated_path, sample_name, method='threshold', checkpoint_step=None,
                 mvtec_path=None, **kwargs):
    """
    Batch process all anomaly types for a sample.

    Args:
        generated_path: Path to generated data root
        sample_name: Sample name
        method: Mask generation method
        checkpoint_step: Specific checkpoint (None = all)
        mvtec_path: Path to MVTec dataset (for subtraction method)
        **kwargs: Additional arguments for the method
    """
    sample_dir = os.path.join(generated_path, sample_name)
    if not os.path.exists(sample_dir):
        print(f"Sample directory not found: {sample_dir}")
        return

    # Load normal images if using subtraction method
    normal_images = None
    if method == 'subtraction' and mvtec_path:
        normal_images = load_normal_images(mvtec_path, sample_name)
        if not normal_images:
            print(f"Warning: No normal images found for {sample_name}, falling back to otsu method")
            method = 'otsu'

    for anomaly_dir in os.listdir(sample_dir):
        anomaly_path = os.path.join(sample_dir, anomaly_dir)
        if not os.path.isdir(anomaly_path):
            continue

        # Find checkpoints
        if checkpoint_step:
            checkpoints = [f'checkpoint-{checkpoint_step}']
        else:
            checkpoints = [d for d in os.listdir(anomaly_path) if d.startswith('checkpoint-')]

        for ckpt in checkpoints:
            ckpt_path = os.path.join(anomaly_path, ckpt)
            if not os.path.isdir(ckpt_path):
                continue

            output_dir = os.path.join(ckpt_path, 'mask')

            # Check for fg directory (from dual inference)
            fg_dir = os.path.join(ckpt_path, 'fg')
            if os.path.exists(fg_dir) and os.listdir(fg_dir):
                input_dir = fg_dir
                # For fg images, use threshold-based methods (not subtraction)
                actual_method = method if method != 'subtraction' else 'threshold'
                print(f"\nProcessing: {anomaly_dir}/{ckpt} (from fg)")
                process_directory(input_dir, output_dir, actual_method, None, **kwargs)
            else:
                # Use image directory - subtraction method is appropriate here
                input_dir = os.path.join(ckpt_path, 'image')
                if not os.path.exists(input_dir):
                    continue
                print(f"\nProcessing: {anomaly_dir}/{ckpt} (from image)")
                process_directory(input_dir, output_dir, method, normal_images, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="Generate binary masks from fg/anomaly images")
    parser.add_argument('--input_dir', type=str, help='Input directory for single directory mode')
    parser.add_argument('--output_dir', type=str, help='Output directory for single directory mode')
    parser.add_argument('--generated_path', type=str, help='Generated data root for batch mode')
    parser.add_argument('--sample_name', type=str, help='Sample name for batch mode')
    parser.add_argument('--mvtec_path', type=str, default='datasets/mvtec_ad',
                        help='Path to MVTec dataset (for subtraction method)')
    parser.add_argument('--batch', action='store_true', help='Enable batch processing')
    parser.add_argument('--method', type=str, default='subtraction',
                        choices=['threshold', 'adaptive', 'otsu', 'subtraction'],
                        help='Mask generation method (default: subtraction)')
    parser.add_argument('--threshold', type=int, default=30,
                        help='Threshold value for mask generation')
    parser.add_argument('--morph_kernel', type=int, default=5,
                        help='Morphological kernel size')
    parser.add_argument('--checkpoint_step', type=int, default=None,
                        help='Specific checkpoint step (batch mode)')
    args = parser.parse_args()

    kwargs = {
        'threshold': args.threshold,
        'morph_kernel': args.morph_kernel
    }

    if args.batch:
        if not args.generated_path or not args.sample_name:
            print("Batch mode requires --generated_path and --sample_name")
            return
        batch_process(args.generated_path, args.sample_name, args.method,
                     args.checkpoint_step, args.mvtec_path, **kwargs)
    else:
        if not args.input_dir or not args.output_dir:
            print("Single mode requires --input_dir and --output_dir")
            return

        # Load normal images if using subtraction method
        normal_images = None
        if args.method == 'subtraction' and args.sample_name:
            normal_images = load_normal_images(args.mvtec_path, args.sample_name)

        process_directory(args.input_dir, args.output_dir, args.method, normal_images, **kwargs)


if __name__ == '__main__':
    main()
