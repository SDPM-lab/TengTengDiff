"""
Test U-Net segmentation model for anomaly localization.

Evaluates trained model on MVTec test set and outputs detailed metrics.

Reference: https://github.com/yinyjin/DualAnoDiff

Usage:
    python test-localization.py \
        --mvtec_path datasets/mvtec_ad \
        --checkpoint_path checkpoints/localization/hazelnut/best_model.pth \
        --sample_name hazelnut \
        --output_dir results/localization

    # Or test all samples:
    python test-localization.py \
        --mvtec_path datasets/mvtec_ad \
        --checkpoint_dir checkpoints/localization \
        --sample_name all \
        --output_dir results/localization
"""

import argparse
import os
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from unet_utils.model_unet import DiscriminativeSubNetwork
from unet_utils.data_loader import MVTecDRAEMTestDataset
from unet_utils.au_pro_util import calculate_au_pro


# All MVTec sample names
SAMPLE_NAMES = [
    'capsule', 'bottle', 'carpet', 'leather', 'pill',
    'transistor', 'tile', 'cable', 'zipper', 'toothbrush',
    'metal_nut', 'hazelnut', 'screw', 'grid', 'wood'
]


def test_sample(model, test_loader, device, save_dir=None):
    """
    Test model on a single sample and optionally save visualizations.

    Returns:
        Dictionary with all metrics
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_pixel_preds = []
    all_pixel_labels = []
    all_gt_masks = []
    all_pred_masks = []
    all_paths = []

    with torch.no_grad():
        for images, masks, labels, paths in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            masks = masks.to(device)

            # Forward pass
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # Anomaly probability

            # Image-level: max anomaly probability
            image_scores = probs.view(probs.size(0), -1).max(dim=1)[0]
            all_preds.extend(image_scores.cpu().numpy())
            all_labels.extend(labels.numpy())

            # Pixel-level
            for i in range(probs.size(0)):
                pred_mask = probs[i].cpu().numpy()
                gt_mask = masks[i].cpu().numpy()

                all_pixel_preds.extend(pred_mask.flatten())
                all_pixel_labels.extend(gt_mask.flatten())

                # For PRO calculation
                all_pred_masks.append(pred_mask)
                all_gt_masks.append(gt_mask)
                all_paths.append(paths[i])

    # Calculate metrics
    metrics = {}

    # Image-level AUROC and AP
    if len(set(all_labels)) > 1:
        metrics['image_auroc'] = roc_auc_score(all_labels, all_preds)
        metrics['image_ap'] = average_precision_score(all_labels, all_preds)

        # F1 score at optimal threshold
        thresholds = np.linspace(0, 1, 100)
        best_f1 = 0
        for thresh in thresholds:
            preds_binary = (np.array(all_preds) > thresh).astype(int)
            f1 = f1_score(all_labels, preds_binary)
            if f1 > best_f1:
                best_f1 = f1
        metrics['image_f1'] = best_f1
    else:
        metrics['image_auroc'] = 0.0
        metrics['image_ap'] = 0.0
        metrics['image_f1'] = 0.0

    # Pixel-level AUROC and AP
    if len(set(all_pixel_labels)) > 1:
        metrics['pixel_auroc'] = roc_auc_score(all_pixel_labels, all_pixel_preds)
        metrics['pixel_ap'] = average_precision_score(all_pixel_labels, all_pixel_preds)
    else:
        metrics['pixel_auroc'] = 0.0
        metrics['pixel_ap'] = 0.0

    # PRO (Per-Region Overlap)
    try:
        metrics['pro'] = calculate_au_pro(all_gt_masks, all_pred_masks)
    except Exception as e:
        print(f"Warning: PRO calculation failed: {e}")
        metrics['pro'] = 0.0

    # Save visualizations if requested
    if save_dir:
        vis_dir = os.path.join(save_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)

        for i, (pred_mask, gt_mask, path) in enumerate(zip(all_pred_masks, all_gt_masks, all_paths)):
            if i >= 50:  # Limit visualizations
                break

            # Normalize prediction for visualization
            pred_vis = (pred_mask * 255).astype(np.uint8)
            gt_vis = (gt_mask * 255).astype(np.uint8)

            # Create side-by-side visualization
            pred_img = Image.fromarray(pred_vis)
            gt_img = Image.fromarray(gt_vis)

            # Save
            base_name = os.path.basename(path).replace('.png', '').replace('.jpg', '')
            pred_img.save(os.path.join(vis_dir, f'{i:03d}_{base_name}_pred.png'))
            gt_img.save(os.path.join(vis_dir, f'{i:03d}_{base_name}_gt.png'))

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Test anomaly localization model")

    # Data paths
    parser.add_argument('--mvtec_path', type=str, required=True,
                        help='Path to MVTec dataset')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to single model checkpoint')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Directory containing checkpoints for all samples')
    parser.add_argument('--sample_name', type=str, default='all',
                        help='Sample name to test (or "all" for all samples)')
    parser.add_argument('--output_dir', type=str, default='results/localization',
                        help='Output directory for results')

    # Evaluation settings
    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--save_visualizations', action='store_true',
                        help='Save prediction visualizations')

    # System
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine samples to test
    if args.sample_name == 'all':
        samples = SAMPLE_NAMES
    else:
        samples = [args.sample_name]

    # Results storage
    all_results = []

    for sample_name in samples:
        print(f"\n{'='*60}")
        print(f"Testing: {sample_name}")
        print(f"{'='*60}")

        # Find checkpoint
        if args.checkpoint_path:
            ckpt_path = args.checkpoint_path
        elif args.checkpoint_dir:
            ckpt_path = os.path.join(args.checkpoint_dir, sample_name, 'best_model.pth')
        else:
            print(f"Error: No checkpoint specified for {sample_name}")
            continue

        if not os.path.exists(ckpt_path):
            print(f"Warning: Checkpoint not found: {ckpt_path}")
            continue

        # Load model
        model = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_width=64)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        print(f"Loaded checkpoint: {ckpt_path}")

        # Create test dataset
        test_dataset = MVTecDRAEMTestDataset(
            mvtec_path=args.mvtec_path,
            sample_name=sample_name,
            resize_shape=(args.image_size, args.image_size)
        )

        if len(test_dataset) == 0:
            print(f"Warning: No test data for {sample_name}")
            continue

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )

        print(f"Test samples: {len(test_dataset)}")

        # Test
        save_dir = os.path.join(args.output_dir, sample_name) if args.save_visualizations else None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        metrics = test_sample(model, test_loader, device, save_dir)

        print(f"\nResults for {sample_name}:")
        print(f"  Image AUROC: {metrics['image_auroc']:.4f}")
        print(f"  Image AP:    {metrics['image_ap']:.4f}")
        print(f"  Image F1:    {metrics['image_f1']:.4f}")
        print(f"  Pixel AUROC: {metrics['pixel_auroc']:.4f}")
        print(f"  Pixel AP:    {metrics['pixel_ap']:.4f}")
        print(f"  PRO:         {metrics['pro']:.4f}")

        # Store results
        all_results.append({
            'sample': sample_name,
            'image_auroc': metrics['image_auroc'],
            'image_ap': metrics['image_ap'],
            'image_f1': metrics['image_f1'],
            'pixel_auroc': metrics['pixel_auroc'],
            'pixel_ap': metrics['pixel_ap'],
            'pro': metrics['pro']
        })

    # Save results to CSV
    csv_path = os.path.join(args.output_dir, 'localization_results.csv')
    with open(csv_path, 'w', newline='') as f:
        if all_results:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)

            # Add average row
            avg_row = {'sample': 'AVERAGE'}
            for key in ['image_auroc', 'image_ap', 'image_f1', 'pixel_auroc', 'pixel_ap', 'pro']:
                avg_row[key] = np.mean([r[key] for r in all_results])
            writer.writerow(avg_row)

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")

    if all_results:
        print(f"\nAverage across all samples:")
        for key in ['image_auroc', 'image_ap', 'image_f1', 'pixel_auroc', 'pixel_ap', 'pro']:
            avg = np.mean([r[key] for r in all_results])
            print(f"  {key}: {avg:.4f}")

    print(f"\nResults saved to: {csv_path}")


if __name__ == '__main__':
    main()
