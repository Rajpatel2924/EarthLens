
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SiameseUNet(nn.Module):

    def __init__(self, in_channels=19, base_channels=16):
        super().__init__()

        # Shared encoder: the same weights process both dates.
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)

        self.pool = nn.MaxPool2d(kernel_size=2)

        # Bottleneck.
        self.bottleneck = ConvBlock(
            base_channels * 8,
            base_channels * 16
        )

        # Decoder.
        self.up4 = nn.ConvTranspose2d(
            base_channels * 16,
            base_channels * 8,
            kernel_size=2,
            stride=2
        )
        self.dec4 = ConvBlock(
            base_channels * 16,
            base_channels * 8
        )

        self.up3 = nn.ConvTranspose2d(
            base_channels * 8,
            base_channels * 4,
            kernel_size=2,
            stride=2
        )
        self.dec3 = ConvBlock(
            base_channels * 8,
            base_channels * 4
        )

        self.up2 = nn.ConvTranspose2d(
            base_channels * 4,
            base_channels * 2,
            kernel_size=2,
            stride=2
        )
        self.dec2 = ConvBlock(
            base_channels * 4,
            base_channels * 2
        )

        self.up1 = nn.ConvTranspose2d(
            base_channels * 2,
            base_channels,
            kernel_size=2,
            stride=2
        )
        self.dec1 = ConvBlock(
            base_channels * 2,
            base_channels
        )

        # One output channel: change logit per pixel.
        self.output = nn.Conv2d(
            base_channels, 1, kernel_size=1
        )

    def encode(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        bottleneck = self.bottleneck(self.pool(e4))

        return e1, e2, e3, e4, bottleneck

    def forward(self, date1, date2):

        # Extract features from both dates using shared weights.
        features1 = self.encode(date1)
        features2 = self.encode(date2)

        # Absolute feature differences.
        differences = [
            torch.abs(a - b)
            for a, b in zip(features1, features2)
        ]

        d1, d2, d3, d4, db = differences

        # Decode from deepest difference features.
        x = self.up4(db)
        x = torch.cat([x, d4], dim=1)
        x = self.dec4(x)

        x = self.up3(x)
        x = torch.cat([x, d3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, d2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, d1], dim=1)
        x = self.dec1(x)

        # Return raw logits. Apply sigmoid only for inference.
        return self.output(x)
