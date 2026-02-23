"""
Loss functions for anomaly localization training.
Reference: https://github.com/yinyjin/DualAnoDiff
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for dense object detection.
    Paper: https://arxiv.org/abs/1708.02002

    Focal_Loss = -alpha * (1-pt)^gamma * log(pt)

    Args:
        alpha: Balancing factor for class weights
        gamma: Focusing parameter (default: 2)
        num_classes: Number of classes
        size_average: Average the loss (default: True)
    """

    def __init__(self, alpha=None, gamma=2, num_classes=2, size_average=True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.size_average = size_average

        if alpha is None:
            self.alpha = torch.ones(num_classes)
        elif isinstance(alpha, (list, tuple)):
            self.alpha = torch.tensor(alpha)
        else:
            self.alpha = torch.ones(num_classes) * alpha

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C, H, W) logits
            targets: (N, H, W) ground truth labels

        Returns:
            Focal loss value
        """
        N, C, H, W = inputs.size()
        inputs = inputs.permute(0, 2, 3, 1).contiguous().view(-1, C)  # (N*H*W, C)
        targets = targets.view(-1)  # (N*H*W)

        # Calculate softmax probabilities
        P = F.softmax(inputs, dim=1)

        # Create one-hot encoding
        class_mask = inputs.new_zeros(inputs.size())
        ids = targets.view(-1, 1)
        class_mask.scatter_(1, ids, 1.)

        # Move alpha to the same device
        alpha = self.alpha.to(inputs.device)
        alpha = alpha[targets.view(-1)]

        # Calculate focal loss
        probs = (P * class_mask).sum(1).view(-1, 1)
        probs = probs.clamp(min=1e-8, max=1.0)  # Numerical stability

        log_p = probs.log()

        batch_loss = -alpha * (1 - probs).pow(self.gamma) * log_p

        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()

        return loss


def gaussian(window_size, sigma):
    """Create 1D Gaussian kernel."""
    gauss = torch.tensor([
        -(x - window_size // 2) ** 2 / float(2 * sigma ** 2)
        for x in range(window_size)
    ])
    return torch.exp(gauss) / gauss.exp().sum()


def create_window(window_size, channel):
    """Create 2D Gaussian window for SSIM calculation."""
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    """Calculate SSIM between two images."""
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class SSIM(nn.Module):
    """
    Structural Similarity Index Measure loss.

    Returns 1 - SSIM so it can be minimized.
    """

    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        """
        Args:
            img1: First image (N, C, H, W)
            img2: Second image (N, C, H, W)

        Returns:
            1 - SSIM value
        """
        channel = img1.size(1)

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            window = window.to(img1.device).type(img1.dtype)
            self.window = window
            self.channel = channel

        return 1 - _ssim(img1, img2, window, self.window_size, channel, self.size_average)


def ssim(img1, img2, window_size=11, size_average=True):
    """
    Calculate SSIM between two images.

    Args:
        img1: First image (N, C, H, W)
        img2: Second image (N, C, H, W)
        window_size: Size of Gaussian window
        size_average: Average over batch

    Returns:
        SSIM value
    """
    channel = img1.size(1)
    window = create_window(window_size, channel).to(img1.device).type(img1.dtype)
    return _ssim(img1, img2, window, window_size, channel, size_average)


class DiceLoss(nn.Module):
    """
    Dice loss for segmentation.
    """

    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C, H, W) logits or softmax probabilities
            targets: (N, H, W) ground truth labels

        Returns:
            Dice loss value
        """
        # Apply softmax if needed
        if inputs.dim() == 4 and inputs.size(1) > 1:
            inputs = F.softmax(inputs, dim=1)[:, 1]  # Take anomaly channel
        else:
            inputs = inputs.squeeze(1)

        # Flatten
        inputs = inputs.view(-1)
        targets = targets.view(-1).float()

        intersection = (inputs * targets).sum()
        dice = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

        return 1 - dice


class CombinedLoss(nn.Module):
    """
    Combined loss: Focal + Dice.
    """

    def __init__(self, focal_weight=1.0, dice_weight=1.0, gamma=2):
        super(CombinedLoss, self).__init__()
        self.focal = FocalLoss(gamma=gamma)
        self.dice = DiceLoss()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, inputs, targets):
        focal_loss = self.focal(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        return self.focal_weight * focal_loss + self.dice_weight * dice_loss
