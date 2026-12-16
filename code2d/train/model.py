"""A11: DBNet-style quad detector for shm_code2d.

Tiny U-Net (about 165k parameters) producing a symbol probability map that
matches the C++ OnnxQuadDetector tensor contract (code2d/code_pipeline.h):

    input  : float32 1x3x320x320, pixel = (u8/255 - mean)/std, BGR order
    output : float32 1x1xHxW probability map ("probmap", sigmoid in [0,1])

Deliberately dependency-light (torch only, no ultralytics — AGPL excluded).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(ci, co, stride=1):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=True),
    )


class QuadNet(nn.Module):
    """Encoder stride 16, decoder back to stride 4 (320 -> 80x80 probmap)."""

    def __init__(self):
        super().__init__()
        self.stem = cbr(3, 16)
        self.e1 = cbr(16, 32, stride=2)   # 160
        self.e2 = cbr(32, 48, stride=2)   # 80
        self.e3 = cbr(48, 64, stride=2)   # 40
        self.b = cbr(64, 64, stride=2)    # 20
        self.d2 = cbr(64 + 64, 48)
        self.d1 = cbr(48 + 48, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s = self.stem(x)
        e1 = self.e1(s)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        b = self.b(e3)
        u = F.interpolate(b, scale_factor=2, mode="nearest")
        u = self.d2(torch.cat([u, e3], dim=1))
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        u = self.d1(torch.cat([u, e2], dim=1))
        return torch.sigmoid(self.head(u))


def bce_dice_loss(pred, target, bce_w=1.0, dice_w=1.0):
    bce = F.binary_cross_entropy(pred, target)
    p = pred.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    denom = p.sum(1) + t.sum(1)
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return bce_w * bce + dice_w * dice
