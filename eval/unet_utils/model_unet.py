"""
U-Net based segmentation networks for anomaly localization.
Reference: https://github.com/yinyjin/DualAnoDiff
"""

import torch
import torch.nn as nn


def weights_init(m):
    """Initialize network weights."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class EncoderBlock(nn.Module):
    """Encoder block with convolution, batch norm, and ReLU."""

    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        skip = x
        x = self.pool(x)
        return x, skip


class DecoderBlock(nn.Module):
    """Decoder block with upsampling and skip connection."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class EncoderDiscriminative(nn.Module):
    """Encoder for discriminative (segmentation) network."""

    def __init__(self, in_channels=3, base_width=64):
        super(EncoderDiscriminative, self).__init__()

        self.block1 = EncoderBlock(in_channels, base_width)       # 256 -> 128
        self.block2 = EncoderBlock(base_width, base_width * 2)    # 128 -> 64
        self.block3 = EncoderBlock(base_width * 2, base_width * 4)  # 64 -> 32
        self.block4 = EncoderBlock(base_width * 4, base_width * 8)  # 32 -> 16
        self.block5 = EncoderBlock(base_width * 8, base_width * 8)  # 16 -> 8

    def forward(self, x):
        skips = []
        x, skip1 = self.block1(x)
        skips.append(skip1)
        x, skip2 = self.block2(x)
        skips.append(skip2)
        x, skip3 = self.block3(x)
        skips.append(skip3)
        x, skip4 = self.block4(x)
        skips.append(skip4)
        x, skip5 = self.block5(x)
        skips.append(skip5)
        return x, skips


class DecoderDiscriminative(nn.Module):
    """Decoder for discriminative (segmentation) network."""

    def __init__(self, base_width=64, out_channels=2):
        super(DecoderDiscriminative, self).__init__()

        # Encoder skip channels: [64, 128, 256, 512, 512]
        # Decoder: upsamples and concatenates with skip connections
        self.block1 = DecoderBlock(base_width * 8, base_width * 8, base_width * 8)   # 512 + 512 -> 512
        self.block2 = DecoderBlock(base_width * 8, base_width * 8, base_width * 4)   # 512 + 512 -> 256
        self.block3 = DecoderBlock(base_width * 4, base_width * 4, base_width * 2)   # 256 + 256 -> 128
        self.block4 = DecoderBlock(base_width * 2, base_width * 2, base_width)       # 128 + 128 -> 64
        self.block5 = DecoderBlock(base_width, base_width, base_width)               # 64 + 64 -> 64

        self.final = nn.Conv2d(base_width, out_channels, kernel_size=1)

    def forward(self, x, skips):
        x = self.block1(x, skips[4])
        x = self.block2(x, skips[3])
        x = self.block3(x, skips[2])
        x = self.block4(x, skips[1])
        x = self.block5(x, skips[0])
        x = self.final(x)
        return x


class DiscriminativeSubNetwork(nn.Module):
    """
    U-Net style segmentation network for anomaly localization.

    Input: RGB image (3 channels) or concatenated normal+anomaly images (6 channels)
    Output: Anomaly mask (2 channels: background, anomaly)
    """

    def __init__(self, in_channels=3, out_channels=2, base_width=64, return_features=False):
        super(DiscriminativeSubNetwork, self).__init__()

        self.return_features = return_features
        self.encoder = EncoderDiscriminative(in_channels, base_width)
        self.decoder = DecoderDiscriminative(base_width, out_channels)

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        output = self.decoder(bottleneck, skips)

        if self.return_features:
            return output, bottleneck
        return output


class EncoderReconstructive(nn.Module):
    """Encoder for reconstructive network."""

    def __init__(self, in_channels=3, base_width=128):
        super(EncoderReconstructive, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, base_width, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(base_width)

        self.conv2 = nn.Conv2d(base_width, base_width * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(base_width * 2)

        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(base_width * 4)

        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(base_width * 8)

        self.conv5 = nn.Conv2d(base_width * 8, base_width * 8, kernel_size=4, stride=2, padding=1)
        self.bn5 = nn.BatchNorm2d(base_width * 8)

        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.relu(self.bn5(self.conv5(x)))
        return x


class DecoderReconstructive(nn.Module):
    """Decoder for reconstructive network."""

    def __init__(self, base_width=128, out_channels=3):
        super(DecoderReconstructive, self).__init__()

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv1 = nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(base_width * 8)

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv2 = nn.Conv2d(base_width * 8, base_width * 4, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(base_width * 4)

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv3 = nn.Conv2d(base_width * 4, base_width * 2, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(base_width * 2)

        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv4 = nn.Conv2d(base_width * 2, base_width, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(base_width)

        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv5 = nn.Conv2d(base_width, out_channels, kernel_size=3, padding=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(self.up1(x))))
        x = self.relu(self.bn2(self.conv2(self.up2(x))))
        x = self.relu(self.bn3(self.conv3(self.up3(x))))
        x = self.relu(self.bn4(self.conv4(self.up4(x))))
        x = self.conv5(self.up5(x))
        return x


class ReconstructiveSubNetwork(nn.Module):
    """
    Autoencoder for image reconstruction.

    Input: RGB image (3 channels)
    Output: Reconstructed RGB image (3 channels)
    """

    def __init__(self, in_channels=3, out_channels=3, base_width=128):
        super(ReconstructiveSubNetwork, self).__init__()

        self.encoder = EncoderReconstructive(in_channels, base_width)
        self.decoder = DecoderReconstructive(base_width, out_channels)

    def forward(self, x):
        bottleneck = self.encoder(x)
        output = self.decoder(bottleneck)
        return output
