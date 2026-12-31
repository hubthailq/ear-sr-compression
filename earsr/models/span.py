"""SPAN (Swift Parameter-free Attention Network) with two configurable properties that the
original does not have: the border padding mode and the number of blocks.

Original: Wan et al., CVPRW 2024, https://github.com/hongyuanyu/SPAN.
Parameter names are the same as in the original, so the published weights load (both the
training form with ``sk``/``conv`` branches and the deploy form with ``eval_conv`` only).

Formula of one SPAB block, as in the original paper:
    H = c3(SiLU(c2(SiLU(c1(x)))))
    out = (H + x) * (sigmoid(H) - 0.5)
that is, the residual is added before multiplying by the attention. The reverse order does not
raise an error but gives wrong results (tests/test_span.py checks this formula).

Border padding (``padding_mode``):
    'zeros'     as in the original
    'replicate' repeat the border pixels
    'reflect'   reflection
The padding applies to every 3×3 convolution of the network, in the training branch and in the merged
branch, so both branches always give the same result (tests/test_span.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PADDING_MODES = ("zeros", "replicate", "reflect")
_FPAD = {"zeros": "constant", "replicate": "replicate", "reflect": "reflect"}


class Conv3XC(nn.Module):
    """Reparameterisable 3×3 convolution.

    During training: 1×1 -> 3×3 -> 1×1 (``gain`` times wider) plus a 1×1 skip
    branch. At inference: merged into one 3×3 convolution (``eval_conv``).
    ``deploy=True`` creates ``eval_conv`` only (for merged weights).
    """

    def __init__(self, c_in: int, c_out: int, gain: int = 2, bias: bool = True,
                 padding_mode: str = "zeros", deploy: bool = False):
        super().__init__()
        if padding_mode not in PADDING_MODES:
            raise ValueError(f"padding_mode must be one of {PADDING_MODES}")
        self.padding_mode = padding_mode
        self.deploy = deploy
        if not deploy:
            self.sk = nn.Conv2d(c_in, c_out, 1, bias=bias)
            self.conv = nn.Sequential(
                nn.Conv2d(c_in, c_in * gain, 1, bias=bias),
                nn.Conv2d(c_in * gain, c_out * gain, 3, padding=0, bias=bias),
                nn.Conv2d(c_out * gain, c_out, 1, bias=bias),
            )
        self.eval_conv = nn.Conv2d(c_in, c_out, 3, padding=1, bias=bias, padding_mode=padding_mode)
        self.eval_conv.weight.requires_grad = False
        if bias:
            self.eval_conv.bias.requires_grad = False
        if not deploy:
            self.update_params()

    @torch.no_grad()
    def update_params(self) -> None:
        """Merge the three convolutions and the skip branch into ``eval_conv``."""
        if self.deploy:
            return
        w1, b1 = self.conv[0].weight, self.conv[0].bias
        w2, b2 = self.conv[1].weight, self.conv[1].bias
        w3, b3 = self.conv[2].weight, self.conv[2].bias
        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2).flip(2, 3).permute(1, 0, 2, 3)
        b = (w2 * b1.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b2
        wc = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0).flip(2, 3).permute(1, 0, 2, 3)
        bc = (w3 * b.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3
        wc = wc + F.pad(self.sk.weight, [1, 1, 1, 1])
        bc = bc + self.sk.bias
        self.eval_conv.weight.copy_(wc)
        self.eval_conv.bias.copy_(bc)

    def train(self, mode: bool = True):
        super().train(mode)
        if not mode:
            self.update_params()  # on switching to eval mode, merge again from the latest weights
        return self

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        self.update_params()
        del self.sk
        del self.conv
        self.deploy = True

    def unfreeze_deploy(self) -> None:
        """Allow fine-tuning a network in merged form (the published weights have only
        ``eval_conv``): enable gradients for ``eval_conv``. Meaningful only when deploy=True."""
        if not self.deploy:
            raise RuntimeError("unfreeze_deploy is only for the merged form")
        for q in self.eval_conv.parameters():
            q.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and not self.deploy:
            xp = F.pad(x, (1, 1, 1, 1), mode=_FPAD[self.padding_mode])
            return self.conv(xp) + self.sk(x)
        return self.eval_conv(x)


class SPAB(nn.Module):
    def __init__(self, ch: int, padding_mode: str = "zeros", deploy: bool = False):
        super().__init__()
        self.c1_r = Conv3XC(ch, ch, padding_mode=padding_mode, deploy=deploy)
        self.c2_r = Conv3XC(ch, ch, padding_mode=padding_mode, deploy=deploy)
        self.c3_r = Conv3XC(ch, ch, padding_mode=padding_mode, deploy=deploy)
        self.act1 = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor):
        # The original applies SiLU(inplace=True) to out1 itself, so the second returned value
        # is out1 AFTER activation. Written explicitly here to avoid relying on inplace.
        a1 = self.act1(self.c1_r(x))
        a2 = self.act1(self.c2_r(a1))
        out3 = self.c3_r(a2)
        sim_att = torch.sigmoid(out3) - 0.5
        out = (out3 + x) * sim_att  # add the residual first, then apply the attention
        return out, a1


class SPAN(nn.Module):
    """SPAN with ``feature_channels`` channels and ``n_blocks`` blocks (original: 48 and 6).

    Input and output: RGB tensors in [0, 1].
    """

    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, feature_channels: int = 48,
                 upscale: int = 4, n_blocks: int = 6, padding_mode: str = "zeros",
                 img_range: float = 1.0, rgb_mean=(0.4488, 0.4371, 0.4040), deploy: bool = False):
        super().__init__()
        if n_blocks < 2:
            raise ValueError("n_blocks must be at least 2")
        self.n_blocks = n_blocks
        self.upscale = upscale
        self.padding_mode = padding_mode
        self.feature_channels = feature_channels
        # The value range is part of the weights (the network is trained on input multiplied by img_range), so it is kept in the
        # state_dict: every checkpoint carries it, and on loading the checkpoint value overrides the construction value.
        self.register_buffer("img_range", torch.tensor(float(img_range)))
        self.register_buffer("mean", torch.tensor(rgb_mean).view(1, 3, 1, 1), persistent=False)
        fc = feature_channels
        self.conv_1 = Conv3XC(num_in_ch, fc, padding_mode=padding_mode, deploy=deploy)
        for i in range(1, n_blocks + 1):
            setattr(self, f"block_{i}", SPAB(fc, padding_mode=padding_mode, deploy=deploy))
        self.conv_cat = nn.Conv2d(fc * 4, fc, 1, bias=True)
        self.conv_2 = Conv3XC(fc, fc, padding_mode=padding_mode, deploy=deploy)
        self.upsampler = nn.Sequential(
            nn.Conv2d(fc, num_out_ch * upscale * upscale, 3, padding=1, padding_mode=padding_mode),
            nn.PixelShuffle(upscale),
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # The published weights have no img_range key: keep the construction value and still load strictly
        # (the way PyTorch treats num_batches_tracked of BatchNorm).
        key = prefix + "img_range"
        if key not in state_dict:
            state_dict[key] = self.img_range.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Features just before the upsampling layer (for the optional heads)."""
        x = (x - self.mean) * self.img_range
        feat = self.conv_1(x)
        out = feat
        out_b1 = None
        last_inner = None
        for i in range(1, self.n_blocks + 1):
            out, inner = getattr(self, f"block_{i}")(out)
            if i == 1:
                out_b1 = out
            last_inner = inner
        out_final = self.conv_2(out)
        return self.conv_cat(torch.cat([feat, out_final, out_b1, last_inner], 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsampler(self.forward_features(x))

    def switch_to_deploy(self) -> "SPAN":
        for m in self.modules():
            if isinstance(m, Conv3XC):
                m.switch_to_deploy()
        return self


def is_deploy_state_dict(sd: dict) -> bool:
    """True if the weights have ``eval_conv`` only (branches merged)."""
    return not any(".sk." in k or ".conv.0." in k for k in sd)


def switch_all_to_deploy(model: nn.Module) -> nn.Module:
    """Merge every ``Conv3XC`` in ``model`` (also when SPAN sits inside a wrapper)."""
    for m in model.modules():
        if isinstance(m, Conv3XC):
            m.switch_to_deploy()
    return model
