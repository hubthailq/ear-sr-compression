"""EDSR-baseline (Lim et al., 2017): 16 residual blocks, 64 channels, no batch normalisation.
Parameter names follow the authors' official weights ``edsr_baseline_x4-6b446fab.pt``
(EDSR-PyTorch repository). The network works on the 0..255 range."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

RGB_MEAN = (0.4488, 0.4371, 0.4040)


class MeanShift(nn.Module):
    """Subtract (sign = -1) or add (sign = +1) the DIV2K RGB mean.

    The original is a frozen 1×1 ``nn.Conv2d``. Here ``weight`` and ``bias`` are
    buffers: the state_dict keys are as in the original, so strict loading works, but they are
    not parameters, so no training objective can unfreeze them by mistake."""

    def __init__(self, rgb_range: float, sign: int):
        super().__init__()
        self.register_buffer("weight", torch.eye(3).view(3, 3, 1, 1))
        self.register_buffer("bias", sign * rgb_range * torch.tensor(RGB_MEAN))

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias)


class ResBlock(nn.Module):
    def __init__(self, nf: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=False), nn.Conv2d(nf, nf, 3, 1, 1))

    def forward(self, x):
        return x + self.body(x)


class EDSR(nn.Module):
    def __init__(self, nf: int = 64, nb: int = 16, upscale: int = 4, rgb_range: float = 255.0):
        super().__init__()
        if upscale != 4:
            raise ValueError("the registry has EDSR-baseline weights for ×4 only")
        self.sub_mean = MeanShift(rgb_range, -1)
        self.add_mean = MeanShift(rgb_range, +1)
        self.head = nn.Sequential(nn.Conv2d(3, nf, 3, 1, 1))
        self.body = nn.Sequential(*[ResBlock(nf) for _ in range(nb)], nn.Conv2d(nf, nf, 3, 1, 1))
        up = nn.Sequential(nn.Conv2d(nf, nf * 4, 3, 1, 1), nn.PixelShuffle(2),
                           nn.Conv2d(nf, nf * 4, 3, 1, 1), nn.PixelShuffle(2))
        self.tail = nn.Sequential(up, nn.Conv2d(nf, 3, 3, 1, 1))

    def forward(self, x):
        x = self.head(self.sub_mean(x))
        return self.add_mean(self.tail(x + self.body(x)))
