"""
Generate anomaly masks using U-2-Net for salient object detection.

This script uses a pretrained U-2-Net model to detect salient regions
in generated anomaly images. It can optionally use normal reference images
to improve anomaly localization through image subtraction.

Usage:
    # Using U-2-Net salient object detection
    python generate_mask_u2net.py \
        --generated_path generate_data_ohwx_zwx_mse_dino \
        --sample_name hazelnut \
        --u2net_weights models/u2net.pth

    # Using image subtraction with normal references
    python generate_mask_u2net.py \
        --generated_path generate_data_ohwx_zwx_mse_dino \
        --sample_name hazelnut \
        --mvtec_path datasets/mvtec_ad \
        --method subtraction
"""

import argparse
import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from unet_utils.u2net import U2NET


def load_u2net(weights_path, device='cuda'):
    """Load pretrained U-2-Net model."""
    model = U2NET(in_ch=3, out_ch=1)

    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"Loaded U-2-Net weights from {weights_path}")
    else:
        print(f"Warning: U-2-Net weights not found at {weights_path}")
        print("Using randomly initialized model (results will be poor)")

    model = model.to(device)
    model.eval()
    return model


def predict_mask_u2net(model, image, device='cuda'):
    """
    Predict salient object mask using U-2-Net.

    Args:
        model: U-2-Net model
        image: PIL Image or numpy array
        device: Device to use

    Returns:
        Binary mask (numpy array, 0-255)
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    original_size = image.size  # (W, H)
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        pred = outputs[0]  # Main output

    # Resize to original size
    pred = F.interpolate(pred, size=(original_size[1], original_size[0]),
                        mode='bilinear', align_corners=False)
    pred = pred.squeeze().cpu().numpy()

    # Normalize and convert to binary
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    mask = (pred * 255).astype(np.uint8)

    return mask


def predict_mask_subtraction(anomaly_image, normal_images, threshold=30, morph_kernel=5):
    """
    Generate mask by subtracting normal image from anomaly image.

    Args:
        anomaly_image: Anomaly image (PIL Image)
        normal_images: List of normal images (PIL Images)
        threshold: Threshold for binary mask
        morph_kernel: Kernel size for morphological operations

    Returns:
        Binary mask (numpy array, 0-255)
    """
    anomaly_np = np.array(anomaly_image.convert('RGB')).astype(float)

    # Find best matching normal image
    best_diff = None
    min_bg_diff = float('inf')

    for normal_image in normal_images:
        normal_np = np.array(normal_image.convert('RGB').resize(anomaly_image.size)).astype(float)

        # Calculate difference
        diff = np.abs(anomaly_np - normal_np).mean(axis=2)

        # Use corners to estimate background difference
        h, w = diff.shape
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
        # Fallback to simple thresholding
        gray = cv2.cvtColor(np.array(anomaly_image), cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask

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


def process_directory(input_dir, output_dir, model=None, normal_images=None,
                     method='u2net', device='cuda', threshold=30, morph_kernel=5):
    """
    Process all images in a directory.

    Args:
        input_dir: Input directory containing anomaly images
        output_dir: Output directory for masks
        model: U-2-Net model (for u2net method)
        normal_images: Normal reference images (for subtraction method)
        method: 'u2net' or 'subtraction'
        device: Device for U-2-Net
        threshold: Threshold for subtraction method
        morph_kernel: Morphological kernel size
    """
    os.makedirs(output_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

    for img_name in tqdm(image_files, desc=f"Generating masks ({method})"):
        img_path = os.path.join(input_dir, img_name)
        out_path = os.path.join(output_dir, img_name)

        # Skip if already exists
        if os.path.exists(out_path):
            continue

        try:
            image = Image.open(img_path).convert('RGB')

            if method == 'u2net' and model is not None:
                mask = predict_mask_u2net(model, image, device)
            elif method == 'subtraction' and normal_images:
                mask = predict_mask_subtraction(image, normal_images, threshold, morph_kernel)
            else:
                # Fallback to simple thresholding
                from generate_mask import generate_mask_otsu
                mask = generate_mask_otsu(image, morph_kernel)

            cv2.imwrite(out_path, mask)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")


def batch_process(generated_path, sample_name, method='u2net', mvtec_path=None,
                 u2net_weights='models/u2net.pth', checkpoint_step=None,
                 device='cuda', threshold=30, morph_kernel=5):
    """
    Batch process all anomaly types for a sample.

    Args:
        generated_path: Path to generated data root
        sample_name: Sample name
        method: 'u2net' or 'subtraction'
        mvtec_path: Path to MVTec dataset (for subtraction method)
        u2net_weights: Path to U-2-Net weights
        checkpoint_step: Specific checkpoint (None = all)
        device: Device for U-2-Net
        threshold: Threshold for subtraction method
        morph_kernel: Morphological kernel size
    """
    sample_dir = os.path.join(generated_path, sample_name)
    if not os.path.exists(sample_dir):
        print(f"Sample directory not found: {sample_dir}")
        return

    # Load model or normal images
    model = None
    normal_images = None

    if method == 'u2net':
        model = load_u2net(u2net_weights, device)
    elif method == 'subtraction' and mvtec_path:
        normal_images = load_normal_images(mvtec_path, sample_name)
        if not normal_images:
            print(f"Warning: No normal images found, falling back to u2net method")
            method = 'u2net'
            model = load_u2net(u2net_weights, device)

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

            input_dir = os.path.join(ckpt_path, 'image')
            output_dir = os.path.join(ckpt_path, 'mask')

            if not os.path.exists(input_dir):
                continue

            print(f"\nProcessing: {anomaly_dir}/{ckpt}")
            process_directory(input_dir, output_dir, model, normal_images,
                            method, device, threshold, morph_kernel)


def main():
    parser = argparse.ArgumentParser(description="Generate masks using U-2-Net or subtraction")
    parser.add_argument('--generated_path', type=str, required=True,
                        help='Path to generated data root')
    parser.add_argument('--sample_name', type=str, required=True,
                        help='Sample name to process')
    parser.add_argument('--method', type=str, default='u2net',
                        choices=['u2net', 'subtraction'],
                        help='Mask generation method')
    parser.add_argument('--mvtec_path', type=str, default=None,
                        help='Path to MVTec dataset (for subtraction method)')
    parser.add_argument('--u2net_weights', type=str, default='models/u2net.pth',
                        help='Path to U-2-Net weights')
    parser.add_argument('--checkpoint_step', type=int, default=None,
                        help='Specific checkpoint step (None = all)')
    parser.add_argument('--threshold', type=int, default=30,
                        help='Threshold for subtraction method')
    parser.add_argument('--morph_kernel', type=int, default=5,
                        help='Morphological kernel size')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID')
    args = parser.parse_args()

    device = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'

    batch_process(
        generated_path=args.generated_path,
        sample_name=args.sample_name,
        method=args.method,
        mvtec_path=args.mvtec_path,
        u2net_weights=args.u2net_weights,
        checkpoint_step=args.checkpoint_step,
        device=device,
        threshold=args.threshold,
        morph_kernel=args.morph_kernel
    )


if __name__ == '__main__':
    main()
