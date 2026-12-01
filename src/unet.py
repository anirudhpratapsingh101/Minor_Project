"""Medical Image Segmentation Models: Attention U-Net, Standard U-Net, and Buda LGG U-Net.

References:
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" (MICCAI 2015)
- Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas / Tumors" (MIDL 2018)
- Buda et al., "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm" (Computers in Biology and Medicine 2019)
"""

from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2D -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionBlock(nn.Module):
    """Additive Attention Gate for Medical U-Net (Oktay et al., 2018).
    Suppresses irrelevant background gradients and accentuates salient tumor boundaries.
    """
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=True)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class AttentionUNet(nn.Module):
    """Attention U-Net for High-Precision Brain MRI Lesion & Tumor Segmentation."""
    def __init__(self, in_channels: int = 1, out_classes: int = 1,
                 features: list[int] = [32, 64, 128, 256]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_ch = in_channels
        for feat in features:
            self.downs.append(DoubleConv(in_ch, feat))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = feat

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.up_trans = nn.ModuleList()
        self.attentions = nn.ModuleList()
        self.up_convs = nn.ModuleList()

        for feat in reversed(features):
            self.up_trans.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.attentions.append(AttentionBlock(F_g=feat, F_l=feat, F_int=feat // 2))
            self.up_convs.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(features[0], out_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down, pool in zip(self.downs, self.pools):
            x = down(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for i in range(len(self.up_trans)):
            x = self.up_trans[i](x)
            skip = self.attentions[i](g=x, x=skips[i])
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
            x = torch.cat([skip, x], dim=1)
            x = self.up_convs[i](x)

        return self.final_conv(x)


class BudaUNet(nn.Module):
    """Buda et al. U-Net matching official TCGA-LGG pretrained weights."""
    def __init__(self, in_channels: int = 3, out_channels: int = 1, init_features: int = 32):
        super(BudaUNet, self).__init__()
        f = init_features
        self.encoder1 = self._block(in_channels, f, "enc1")
        self.pool1 = nn.MaxPool2d(2, 2)
        self.encoder2 = self._block(f, f * 2, "enc2")
        self.pool2 = nn.MaxPool2d(2, 2)
        self.encoder3 = self._block(f * 2, f * 4, "enc3")
        self.pool3 = nn.MaxPool2d(2, 2)
        self.encoder4 = self._block(f * 4, f * 8, "enc4")
        self.pool4 = nn.MaxPool2d(2, 2)

        self.bottleneck = self._block(f * 8, f * 16, "bottleneck")

        self.upconv4 = nn.ConvTranspose2d(f * 16, f * 8, 2, 2)
        self.decoder4 = self._block(f * 16, f * 8, "dec4")
        self.upconv3 = nn.ConvTranspose2d(f * 8, f * 4, 2, 2)
        self.decoder3 = self._block(f * 8, f * 4, "dec3")
        self.upconv2 = nn.ConvTranspose2d(f * 4, f * 2, 2, 2)
        self.decoder2 = self._block(f * 4, f * 2, "dec2")
        self.upconv1 = nn.ConvTranspose2d(f * 2, f, 2, 2)
        self.decoder1 = self._block(f * 2, f, "dec1")

        self.conv = nn.Conv2d(f, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        b = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(b)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return torch.sigmoid(self.conv(dec1))

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            OrderedDict([
                (name + "conv1", nn.Conv2d(in_channels, features, 3, padding=1, bias=False)),
                (name + "norm1", nn.BatchNorm2d(features)),
                (name + "relu1", nn.ReLU(inplace=True)),
                (name + "conv2", nn.Conv2d(features, features, 3, padding=1, bias=False)),
                (name + "norm2", nn.BatchNorm2d(features)),
                (name + "relu2", nn.ReLU(inplace=True)),
            ])
        )


class UNet(nn.Module):
    """Standard Medical U-Net architecture."""
    def __init__(self, in_channels: int = 1, out_classes: int = 2,
                 features: list[int] = [32, 64, 128, 256]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        in_ch = in_channels
        for feat in features:
            self.downs.append(DoubleConv(in_ch, feat))
            in_ch = feat

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feat in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(features[0], out_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skips[idx // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = self.ups[idx + 1](torch.cat((skip, x), dim=1))

        return self.final_conv(x)
