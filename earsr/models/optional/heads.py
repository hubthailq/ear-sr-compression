"""N3: two output heads and a pixel-wise gate; N1: auxiliary structure head (training only).

    backbone -> features F
            |- fidelity head  f_S = up_S(F)
            |- texture head   f_T = up_T(F)
            `- gate           G = sigmoid(g([F_up, |f_T - f_S|]) + bias)
    x_hat = G * f_S + (1 - G) * f_T

``gate_bias`` shifts the gate at inference: large values favour fidelity (F),
small values favour sharpness (P), with one set of weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..span import SPAN


class PixelGate(nn.Module):
    """Pixel-wise gate at output resolution. Takes the LR features and |f_T - f_S|."""

    def __init__(self, feat_ch: int, scale: int, hidden: int = 16):
        super().__init__()
        self.scale = scale
        self.reduce = nn.Conv2d(feat_ch, hidden, 1)
        self.body = nn.Sequential(nn.Conv2d(hidden + 1, hidden, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(hidden, 1, 3, padding=1))

    def forward(self, feat: torch.Tensor, f_s: torch.Tensor, f_t: torch.Tensor, bias: float = 0.0) -> torch.Tensor:
        up = F.interpolate(self.reduce(feat), scale_factor=self.scale, mode="nearest")
        diff = (f_t - f_s).abs().mean(1, keepdim=True)
        return torch.sigmoid(self.body(torch.cat([up, diff], 1)) + bias)


class TwoHeadGated(nn.Module):
    """SPAN backbone with two output heads and a gate.

    ``forward(x, gate=None)``:
        gate=None      : use the learned gate, shifted by ``gate_bias``.
        gate=1.0 / 0.0 : force the gate; 1 gives exactly f_S, 0 gives exactly f_T (the tests rely on this).
    """

    def __init__(self, backbone: SPAN, hidden: int = 16):
        super().__init__()
        self.backbone = backbone
        fc, s = backbone.feature_channels, backbone.upscale
        self.head_t = nn.Sequential(nn.Conv2d(fc, 3 * s * s, 3, padding=1, padding_mode=backbone.padding_mode),
                                    nn.PixelShuffle(s))
        self.gate = PixelGate(fc, s, hidden)
        self.gate_bias = 0.0

    def forward(self, x: torch.Tensor, gate: float | None = None, return_all: bool = False):
        feat = self.backbone.forward_features(x)
        f_s = self.backbone.upsampler(feat)
        f_t = self.head_t(feat)
        if gate is None:
            g = self.gate(feat, f_s, f_t, self.gate_bias)
        else:
            g = torch.full_like(f_s[:, :1], float(gate))
        out = g * f_s + (1 - g) * f_t
        return (out, f_s, f_t, g) if return_all else out


def gate_label(f_s: torch.Tensor, f_t: torch.Tensor, hr: torch.Tensor, tau: float) -> torch.Tensor:
    """Gate label with margin τ: 1 (keep the fidelity head) where the texture head is worse than the
    fidelity head by more than τ, else 0 (more detail allowed). The error is the channel-mean L1."""
    e_s = (f_s - hr).abs().mean(1, keepdim=True)
    e_t = (f_t - hr).abs().mean(1, keepdim=True)
    return (e_t > e_s + tau).float()


class AuxStructureHead(nn.Module):
    """N1: predict landmark heatmaps (or contours) from the backbone features.
    Used in training only; removing it does not change the SR output."""

    def __init__(self, feat_ch: int, n_maps: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(feat_ch, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, n_maps, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)
