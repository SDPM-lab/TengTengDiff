"""Loss functions for DreamBooth LoRA training"""

from .dinov2_perceptual_loss import DINOv2PerceptualLoss
from .dinov3_perceptual_loss import DINOv3PerceptualLoss

__all__ = ['DINOv2PerceptualLoss', 'DINOv3PerceptualLoss']
