"""
Data loaders for anomaly localization training and testing.
Reference: https://github.com/yinyjin/DualAnoDiff

Adapted for TengTengDiff data structure:
- Generated data: generate_data/{sample}/{anomaly}/checkpoint-{step}/image/
- Generated masks: generate_data/{sample}/{anomaly}/checkpoint-{step}/mask/
- MVTec data: datasets/mvtec_ad/{sample}/train/good/, test/{anomaly}/, ground_truth/{anomaly}/
"""

import os
import glob
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class MVTec_Anomaly_Detection(Dataset):
    """
    Training dataset combining good samples and generated anomalous images with masks.

    This dataset is used to train the segmentation model on synthetic anomalies.
    """

    def __init__(
        self,
        mvtec_path,
        generated_path,
        sample_name,
        checkpoint_step=5000,
        resize_shape=(256, 256),
        anomaly_multiplier=5,
    ):
        """
        Args:
            mvtec_path: Path to MVTec dataset
            generated_path: Path to generated data
            sample_name: Sample name (e.g., 'hazelnut')
            checkpoint_step: Which checkpoint to use (e.g., 5000)
            resize_shape: Image resize shape
            anomaly_multiplier: How many times to repeat anomaly samples per epoch
        """
        self.mvtec_path = mvtec_path
        self.generated_path = generated_path
        self.sample_name = sample_name
        self.checkpoint_step = checkpoint_step
        self.resize_shape = resize_shape
        self.anomaly_multiplier = anomaly_multiplier

        # Load good samples
        self.good_images = self._load_good_images()

        # Load generated anomaly samples
        self.anomaly_images, self.anomaly_masks = self._load_generated_anomalies()

        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize(resize_shape),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize(resize_shape, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def _load_good_images(self):
        """Load good (normal) images from MVTec."""
        good_dir = os.path.join(self.mvtec_path, self.sample_name, 'train', 'good')
        if not os.path.exists(good_dir):
            return []
        images = glob.glob(os.path.join(good_dir, '*.png'))
        images.extend(glob.glob(os.path.join(good_dir, '*.jpg')))
        return sorted(images)

    def _load_generated_anomalies(self):
        """Load generated anomaly images and masks."""
        anomaly_images = []
        anomaly_masks = []

        sample_dir = os.path.join(self.generated_path, self.sample_name)
        if not os.path.exists(sample_dir):
            return anomaly_images, anomaly_masks

        # Find all anomaly types
        for anomaly_dir in os.listdir(sample_dir):
            anomaly_path = os.path.join(sample_dir, anomaly_dir)
            if not os.path.isdir(anomaly_path):
                continue

            # Look for checkpoint directory
            checkpoint_dir = os.path.join(anomaly_path, f'checkpoint-{self.checkpoint_step}')
            if not os.path.exists(checkpoint_dir):
                # Try to find any checkpoint
                checkpoints = [d for d in os.listdir(anomaly_path) if d.startswith('checkpoint-')]
                if checkpoints:
                    checkpoint_dir = os.path.join(anomaly_path, sorted(checkpoints)[-1])
                else:
                    continue

            image_dir = os.path.join(checkpoint_dir, 'image')
            mask_dir = os.path.join(checkpoint_dir, 'mask')

            if not os.path.exists(image_dir):
                continue

            # Load images
            for img_name in os.listdir(image_dir):
                if not img_name.endswith(('.png', '.jpg')):
                    continue

                img_path = os.path.join(image_dir, img_name)
                mask_path = os.path.join(mask_dir, img_name)

                # Check if mask exists
                if os.path.exists(mask_path):
                    anomaly_images.append(img_path)
                    anomaly_masks.append(mask_path)

        return anomaly_images, anomaly_masks

    def __len__(self):
        # Good samples + anomaly samples (multiplied for balance)
        return len(self.good_images) + len(self.anomaly_images) * self.anomaly_multiplier

    def __getitem__(self, idx):
        if idx < len(self.good_images):
            # Good sample
            img_path = self.good_images[idx]
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)

            # Create zero mask for good samples
            mask = torch.zeros((1, self.resize_shape[0], self.resize_shape[1]))
            has_anomaly = 0

        else:
            # Anomaly sample
            anomaly_idx = (idx - len(self.good_images)) % len(self.anomaly_images)
            img_path = self.anomaly_images[anomaly_idx]
            mask_path = self.anomaly_masks[anomaly_idx]

            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)

            mask = Image.open(mask_path).convert('L')
            mask = self.mask_transform(mask)
            mask = (mask > 0.5).float()  # Binarize
            has_anomaly = 1

        return image, mask.squeeze(0).long(), has_anomaly


class MVTecDRAEMTestDataset(Dataset):
    """
    Test dataset using real MVTec test images with ground truth masks.
    """

    def __init__(
        self,
        mvtec_path,
        sample_name,
        resize_shape=(256, 256),
        split_ratio=None,
        split='test',
    ):
        """
        Args:
            mvtec_path: Path to MVTec dataset
            sample_name: Sample name (e.g., 'hazelnut')
            resize_shape: Image resize shape
            split_ratio: If not None, split test set (None=all, 'first_third', 'last_two_thirds')
            split: Which split to use
        """
        self.mvtec_path = mvtec_path
        self.sample_name = sample_name
        self.resize_shape = resize_shape

        # Load test samples
        self.images, self.masks, self.labels = self._load_test_samples(split_ratio, split)

        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize(resize_shape),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize(resize_shape, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def _load_test_samples(self, split_ratio, split):
        """Load test images and ground truth masks."""
        images = []
        masks = []
        labels = []

        test_dir = os.path.join(self.mvtec_path, self.sample_name, 'test')
        gt_dir = os.path.join(self.mvtec_path, self.sample_name, 'ground_truth')

        if not os.path.exists(test_dir):
            return images, masks, labels

        for anomaly_type in sorted(os.listdir(test_dir)):
            anomaly_path = os.path.join(test_dir, anomaly_type)
            if not os.path.isdir(anomaly_path):
                continue

            # Get all images
            img_files = sorted([f for f in os.listdir(anomaly_path) if f.endswith(('.png', '.jpg'))])

            # Apply split if specified
            if split_ratio == 'first_third':
                n = len(img_files) // 3
                img_files = img_files[:n]
            elif split_ratio == 'last_two_thirds':
                n = len(img_files) // 3
                img_files = img_files[n:]

            for img_name in img_files:
                img_path = os.path.join(anomaly_path, img_name)

                if anomaly_type == 'good':
                    # No anomaly
                    images.append(img_path)
                    masks.append(None)
                    labels.append(0)
                else:
                    # Has anomaly - load ground truth mask
                    # Mask filename format may vary
                    base_name = os.path.splitext(img_name)[0]
                    mask_name = f"{base_name}_mask.png"
                    mask_path = os.path.join(gt_dir, anomaly_type, mask_name)

                    if not os.path.exists(mask_path):
                        # Try without _mask suffix
                        mask_path = os.path.join(gt_dir, anomaly_type, img_name)

                    if os.path.exists(mask_path):
                        images.append(img_path)
                        masks.append(mask_path)
                        labels.append(1)

        return images, masks, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        if mask_path is not None:
            mask = Image.open(mask_path).convert('L')
            mask = self.mask_transform(mask)
            mask = (mask > 0.5).float()
        else:
            mask = torch.zeros((1, self.resize_shape[0], self.resize_shape[1]))

        return image, mask.squeeze(0).long(), label, img_path


class GeneratedAnomalyDataset(Dataset):
    """
    Dataset for loading only generated anomaly images with masks.
    Useful for evaluating generation quality.
    """

    def __init__(
        self,
        generated_path,
        sample_name,
        anomaly_name=None,
        checkpoint_step=5000,
        resize_shape=(256, 256),
    ):
        """
        Args:
            generated_path: Path to generated data
            sample_name: Sample name (e.g., 'hazelnut')
            anomaly_name: Specific anomaly type (None=all)
            checkpoint_step: Which checkpoint to use
            resize_shape: Image resize shape
        """
        self.generated_path = generated_path
        self.sample_name = sample_name
        self.resize_shape = resize_shape

        self.images, self.masks = self._load_data(anomaly_name, checkpoint_step)

        self.transform = transforms.Compose([
            transforms.Resize(resize_shape),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize(resize_shape, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def _load_data(self, anomaly_name, checkpoint_step):
        images = []
        masks = []

        sample_dir = os.path.join(self.generated_path, self.sample_name)
        if not os.path.exists(sample_dir):
            return images, masks

        anomaly_dirs = [anomaly_name] if anomaly_name else os.listdir(sample_dir)

        for anomaly_dir in anomaly_dirs:
            anomaly_path = os.path.join(sample_dir, anomaly_dir)
            if not os.path.isdir(anomaly_path):
                continue

            checkpoint_dir = os.path.join(anomaly_path, f'checkpoint-{checkpoint_step}')
            if not os.path.exists(checkpoint_dir):
                checkpoints = [d for d in os.listdir(anomaly_path) if d.startswith('checkpoint-')]
                if checkpoints:
                    checkpoint_dir = os.path.join(anomaly_path, sorted(checkpoints)[-1])
                else:
                    continue

            image_dir = os.path.join(checkpoint_dir, 'image')
            mask_dir = os.path.join(checkpoint_dir, 'mask')

            if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
                continue

            for img_name in os.listdir(image_dir):
                if not img_name.endswith(('.png', '.jpg')):
                    continue

                img_path = os.path.join(image_dir, img_name)
                mask_path = os.path.join(mask_dir, img_name)

                if os.path.exists(mask_path):
                    images.append(img_path)
                    masks.append(mask_path)

        return images, masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]

        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        mask = Image.open(mask_path).convert('L')
        mask = self.mask_transform(mask)
        mask = (mask > 0.5).float()

        return image, mask.squeeze(0).long(), 1, img_path
