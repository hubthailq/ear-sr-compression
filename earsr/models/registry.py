"""Model registry: name -> architecture, weights, input and output conventions.

Every model is wrapped in ``SRModel`` to give the same interface: it takes an RGB tensor
in [0, 1] of any size and returns an RGB tensor in [0, 1] (not clipped) ``scale``
times larger.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .span import SPAN, is_deploy_state_dict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    scale: int
    build: Callable[[], nn.Module]
    weights: str | None = None          # file name in the weights folder
    ckpt_key: str | None = None         # 'params', 'params_ema' ... or None if the file is a state_dict
    convert: Callable[[dict], dict] | None = None
    data_range: float = 1.0             # 255 if the network was trained on 0..255
    window: int = 1                     # size multiple the network requires (SwinIR: 8)
    group: str = "light"                # light | mid | perceptual | upper
    objective: str = "psnr"             # psnr | gan
    pretrain: str = "?"                 # pre-training data, as published
    local_only: bool = True             # True if the backbone has local operations only (the padding test applies)
    source: str = ""
    note: str = ""


class SRModel(nn.Module):
    """Wraps an SR network to unify the value range and size requirements."""

    def __init__(self, net: nn.Module, spec: ModelSpec):
        super().__init__()
        self.net = net
        self.spec = spec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, win = self.spec.scale, self.spec.window
        h, w = x.shape[-2:]
        if win > 1:
            ph, pw = (win - h % win) % win, (win - w % win) % win
            if ph or pw:
                # as in the SwinIR test code: concatenate the flipped image and crop
                x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, : h + ph, :]
                x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, : w + pw]
        y = self.net(x * self.spec.data_range) / self.spec.data_range
        return y[..., : h * s, : w * s]


# Value range the official 48-channel SPAN weights were trained on (input multiplied by 255). Every place that loads those
# weights into a self-built SPAN backbone must use this constant (with the wrong range, Set5 PSNR drops from 32.20 to 12.70 dB
# without any error).
SPAN_PUB_IMG_RANGE = 255.0


def _span(ch: int, deploy: bool, scale: int = 4, **kw):
    return lambda: SPAN(feature_channels=ch, upscale=scale, deploy=deploy, **kw)


def _rlfn():
    from .zoo.rlfn import RLFN_Prune
    return RLFN_Prune()


def _efdn():
    from .zoo.efdn import EFDN
    return EFDN()


def _safmnpp():
    from .zoo.safmnpp import SAFMNPP
    return SAFMNPP(dim=36, n_blocks=6, ffn_scale=1.5, upscaling_factor=4)


def _smfan():
    from .zoo.smfan import SMFAN
    return SMFAN()


def _msrresnet():
    from .zoo.msrresnet import MSRResNet
    return MSRResNet()


def _edsr_baseline():
    from .zoo.edsr import EDSR
    return EDSR()


def _swinir_light(scale: int):
    def f():
        from .zoo.swinir import SwinIR
        return SwinIR(upscale=scale, in_chans=3, img_size=64, window_size=8, img_range=1.0,
                      depths=[6, 6, 6, 6], embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2,
                      upsampler="pixelshuffledirect", resi_connection="1conv")
    return f


def _rrdb(scale: int = 4):
    def f():
        from .zoo.rrdbnet import RRDBNet
        return RRDBNet(scale=scale)
    return f


def _kair(sd: dict) -> dict:
    from .zoo.rrdbnet import convert_kair_keys
    return convert_kair_keys(sd)


def _srvgg():
    from .zoo.srvgg import SRVGGNetCompact
    return SRVGGNetCompact(num_feat=64, num_conv=32, upscale=4)


_NT24 = "https://github.com/Amazingren/NTIRE2024_ESR"
_NT25 = "https://github.com/Amazingren/NTIRE2025_ESR"
_KAIR = "https://github.com/cszn/KAIR/releases/tag/v1.0"
_RESR = "https://github.com/xinntao/Real-ESRGAN/releases"
_SWIN = "https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0"
_EDSR = "https://github.com/sanghyun-son/EDSR-PyTorch"
_SPAN = "https://github.com/hongyuanyu/SPAN"

SPECS: dict[str, ModelSpec] = {s.name: s for s in [
    # --- lightweight, PSNR-oriented ---
    ModelSpec("span_ch48", 4, _span(48, False, img_range=SPAN_PUB_IMG_RANGE), "span_ch48_x4_official.pth", "params_ema",
              group="light", pretrain="DF2K", source=_SPAN,
              note="SPAN with 48 channels, the authors' official weights (spanx4_ch48.pth in span.zip; training form, "
                   "merged at load time; img_range=255). In the SPAN paper the 48-channel version (426k parameters) is called SPAN-S; "
                   "the 52-channel version is called SPAN."),
    ModelSpec("span_ch48_t44", 4, _span(48, False), "team44_SPANx4.pth", "params", group="light",
              pretrain="as used by NTIRE 2025 team 44 (not verified)", source=_NT25,
              note="SPAN with 48 channels, weights of NTIRE 2025 team 44 (img_range=1). Not used in the paper."),
    ModelSpec("span_ch28", 4, _span(28, True, img_range=255.0), "team38_span_ch28_slim.pth", None, group="light",
              pretrain="as used by NTIRE 2024 team 38", source=_NT24, note="SPAN with 28 channels, winner of NTIRE 2024 ESR; img_range=255 as in the NTIRE test code"),
    ModelSpec("span_ch26", 4, _span(26, True, img_range=255.0), "team39_spantiny_ch26_slim.pth", None, group="light",
              pretrain="as used by NTIRE 2024 team 39", source=_NT24, note="SPAN-tiny, 26 channels"),
    ModelSpec("rlfn", 4, _rlfn, "team00_rlfn.pth", None, data_range=255.0, group="light", local_only=False,
              pretrain="DIV2K+Flickr2K (per the RLFN paper)", source=_NT24, note="baseline of NTIRE 2024 ESR; has ESA (large-stride max-pool)"),
    ModelSpec("efdn", 4, _efdn, "team00_EFDN.pth", None, group="light", local_only=False,
              pretrain="as used in NTIRE 2023", source=_NT25, note="baseline of NTIRE 2025 ESR; the output is clipped inside the network"),
    ModelSpec("safmnpp", 4, _safmnpp, "team23_safmnpp.pth", "params_ema", group="light", local_only=False,
              pretrain="as used by NTIRE 2024 team 23", source=_NT24, note="SAFMN++; has multi-scale adaptive pooling"),
    ModelSpec("smfan", 4, _smfan, "team24_smfan.pth", "params_ema", group="light", local_only=False,
              pretrain="as used by NTIRE 2024 team 24", source=_NT24, note="NTIRE version of SMFANet"),
    # --- medium size ---
    ModelSpec("msrresnet", 4, _msrresnet, "msrresnet_x4_psnr.pth", None, group="mid",
              pretrain="unknown (not stated by KAIR; the KAIR README lists DIV2K and Flickr2K)", source=_KAIR,
              note="1.5 million parameters, the size of EDSR-baseline"),
    ModelSpec("edsr_baseline", 4, _edsr_baseline, "edsr_baseline_x4.pth", None, data_range=255.0, group="mid",
              pretrain="DIV2K", source=_EDSR, note="EDSR-baseline, the authors' official weights; 1.5 million parameters"),
    ModelSpec("swinir_light", 4, _swinir_light(4), "swinir_light_x4.pth", "params", window=8, group="mid",
              local_only=False, pretrain="DIV2K", source=_SWIN, note="SwinIR-light; transformer"),
    # --- upper bound, PSNR-oriented ---
    ModelSpec("rrdb_psnr", 4, _rrdb(4), "kair_RRDB_psnr_x4.pth", None, convert=_kair, group="upper",
              pretrain="DF2K (PSNR version of ESRGAN)", source=_KAIR, note="RRDB with 16.7 million parameters, PSNR-oriented"),
    # --- RRDB trained with real-world degradation, fidelity-oriented versions:
    #     same architecture as rrdb_psnr, different training data; not among the 16 bicubic-trained models of the paper ---
    ModelSpec("bsrnet", 4, _rrdb(4), "BSRNet.pth", None, convert=_kair, group="upper",
              pretrain="BSRGAN synthetic degradation (blur, noise, JPEG)", source=_KAIR,
              note="BSRNet: the PSNR-oriented version of BSRGAN, same training degradation"),
    ModelSpec("realesrnet", 4, _rrdb(4), "RealESRNet_x4plus.pth", "params_ema", group="upper",
              pretrain="Real-ESRGAN high-order degradation (blur, noise, JPEG)", source=_RESR,
              note="Real-ESRNet: the L1-oriented version of Real-ESRGAN, same training degradation"),
    # --- perceptual ---
    ModelSpec("esrgan", 4, _rrdb(4), "kair_ESRGAN_x4.pth", None, convert=_kair, group="perceptual",
              objective="gan", pretrain="DF2K, bicubic degradation", source=_KAIR, note="GAN version of ESRGAN"),
    ModelSpec("bsrgan", 4, _rrdb(4), "BSRGAN.pth", None, convert=_kair, group="perceptual", objective="gan",
              pretrain="BSRGAN synthetic degradation", source=_KAIR),
    ModelSpec("realesrgan", 4, _rrdb(4), "RealESRGAN_x4plus.pth", "params_ema", group="perceptual",
              objective="gan", pretrain="Real-ESRGAN high-order degradation", source=_RESR),
    ModelSpec("realesr_compact", 4, _srvgg, "realesr-general-x4v3.pth", "params", group="perceptual",
              objective="gan", pretrain="Real-ESRGAN degradation", source=_RESR, note="SRVGGNetCompact, 1.2 million parameters"),
    # --- ×2 ---
    ModelSpec("swinir_light_x2", 2, _swinir_light(2), "swinir_light_x2.pth", "params", window=8, group="mid",
              local_only=False, pretrain="DIV2K", source=_SWIN),
    ModelSpec("realesrgan_x2", 2, _rrdb(2), "RealESRGAN_x2plus.pth", "params_ema", group="perceptual",
              objective="gan", pretrain="Real-ESRGAN high-order degradation", source=_RESR),
]}


# --- NTIRE 2026 Efficient SR (weights in merged form; https://github.com/Amazingren/NTIRE2026_ESR) ---
_NT26 = "https://github.com/Amazingren/NTIRE2026_ESR"


def _nt26(module: str, cls: str, **kw):
    def build():
        import importlib
        return getattr(importlib.import_module(f"{__package__}.zoo.{module}"), cls)(**kw)
    return build


for _s in [
    ModelSpec("span26", 4, _span(28, True, img_range=255.0), "nt26_team00_SPAN.pth", None, group="light",
              pretrain="DIV2K+LSDIR (official NTIRE 2026 baseline)", source=_NT26,
              note="SPAN with 28 channels, official baseline of NTIRE 2026 ESR. The weight file is byte-identical to "
                   "span_ch28 (winner of NTIRE 2024), so both names give the same results; the paper's tables count it once"),
    ModelSpec("pds26", 4, _nt26("nt26_pds", "PDS"), "nt26_team01_PDS.pth", None, group="light",
              pretrain="as used by NTIRE 2026 team 01", source=_NT26, note="2nd place in NTIRE 2026; SPANF with channel pruning and distillation"),
    ModelSpec("pkdsr26", 4, _nt26("nt26_pkdsr", "SPANFPrunedKD", num_in_ch=3, num_out_ch=3, upscale=4,
                                  tail_channels=24, feature_channels=32), "nt26_team16_PKDSR.pth", "params_ema",
              group="light", pretrain="as used by NTIRE 2026 team 16", source=_NT26, note="3rd place in NTIRE 2026; SPANF with two-stage pruning"),
    ModelSpec("dscf26", 4, _nt26("nt26_dscf", "DSCF_Fused", num_in_ch=3, num_out_ch=3, feature_channels=26, upscale=4),
              "nt26_team15_DSCF_Fused.pth", None, group="light", pretrain="as used by NTIRE 2026 team 15", source=_NT26,
              note="merged DSCF"),
    ModelSpec("disp26", 4, _nt26("nt26_disp", "DISP"), "nt26_team18_DISP.pth", None, group="light",
              pretrain="as used by NTIRE 2026 team 18", source=_NT26, note="4th place in NTIRE 2026; TSSR family, reparameterised blocks"),
    ModelSpec("errn26", 4, _nt26("nt26_errn2", "ERRN2", in_channels=3, out_channels=3, feature_channels=32, upscale=4),
              "nt26_team20_ERRN2.pth", None, group="light", pretrain="as used by NTIRE 2026 team 20", source=_NT26,
              note="6th place in NTIRE 2026; ERRN, not of the SPAN family"),
]:
    SPECS[_s.name] = _s


# --- Restoration before upscaling ---
# Restoration networks take and return RGB images in [0, 1] of the same size, so they are not in SPECS (which holds upscaling networks only).
@dataclass(frozen=True)
class RestorerSpec:
    name: str
    build: Callable[[], nn.Module]
    weights: str
    ckpt_key: str | None = None
    prefix: str = ""                    # prefix added to parameter names at load time (the network is wrapped in an outer class)
    source: str = ""
    note: str = ""


def _fbcnn():
    from .zoo.fbcnn import FBCNNBlind
    return FBCNNBlind()


RESTORERS: dict[str, RestorerSpec] = {
    "fbcnn": RestorerSpec("fbcnn", _fbcnn, "fbcnn_color.pth", prefix="net.", source="https://github.com/jiaxi-jiang/FBCNN",
                          note="colour FBCNN, blind mode (predicts the JPEG level itself); the authors' official weights"),
}

# Chain name -> (restoration network, upscaling step). The upscaling step is 'bicubic' or a name in SPECS.
CHAINS: dict[str, tuple[str, str]] = {
    "fbcnn_bicubic": ("fbcnn", "bicubic"),
    "fbcnn_span_ch48": ("fbcnn", "span_ch48"),
}


def weights_dir() -> Path:
    """Weights folder: environment variable EARSR_WEIGHTS, default ``./weights``."""
    return Path(os.environ.get("EARSR_WEIGHTS", "weights"))


def list_models(scale: int | None = None, available_only: bool = False) -> list[str]:
    out = []
    for n, s in SPECS.items():
        if scale is not None and s.scale != scale:
            continue
        if available_only and not (weights_dir() / (s.weights or "")).is_file():
            continue
        out.append(n)
    return out


def load_state(spec: ModelSpec, wdir: Path | None = None) -> dict:
    path = (wdir or weights_dir()) / spec.weights
    if not path.is_file():
        raise FileNotFoundError(f"weights of '{spec.name}' are missing: {path}. See scripts/get_weights.sh")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if spec.ckpt_key is not None:
        sd = sd[spec.ckpt_key]
    if spec.convert is not None:
        sd = spec.convert(sd)
    return sd


def build_model(name: str, pretrained: bool = True, wdir: Path | None = None, deploy: bool = True) -> SRModel:
    """Build a model by name. ``pretrained``: load the published weights (strict loading,
    missing or extra keys raise an error). ``deploy``: merge the reparameterisation branches."""
    if name not in SPECS:
        raise KeyError(f"no model '{name}'. Available: {sorted(SPECS)}")
    spec = SPECS[name]
    net = spec.build()
    if pretrained:
        sd = load_state(spec, wdir)
        if isinstance(net, SPAN) and is_deploy_state_dict(sd) != net.conv_1.deploy:
            raise RuntimeError(f"{name}: the weight form (deploy or training) does not match the configuration")
        net.load_state_dict(sd, strict=True)
    net.eval()
    if deploy and hasattr(net, "switch_to_deploy"):
        net.switch_to_deploy()
    return SRModel(net, spec).eval()


class Bicubic(nn.Module):
    """Lower baseline: torch bicubic interpolation (for latency only; quality tables use
    the MATLAB-style ``imresize``)."""

    def __init__(self, scale: int):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)


def build_restorer(name: str, wdir: Path | None = None) -> nn.Module:
    """A restoration network by name, with the published weights loaded strictly: RGB [0, 1] -> RGB [0, 1], same size."""
    if name not in RESTORERS:
        raise KeyError(f"no restoration network '{name}'. Available: {sorted(RESTORERS)}")
    spec = RESTORERS[name]
    path = (wdir or weights_dir()) / spec.weights
    if not path.is_file():
        raise FileNotFoundError(f"weights of '{name}' are missing: {path}. See scripts/get_weights.sh")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if spec.ckpt_key is not None:
        sd = sd[spec.ckpt_key]
    net = spec.build()
    net.load_state_dict({spec.prefix + k: v for k, v in sd.items()}, strict=True)
    return net.eval()


class Chain(nn.Module):
    """Restoration then upscaling in one call, without quantisation in between. Used only to measure latency and count parameters;
    quality scoring goes through ``earsr.eval.infer.make_predictor`` (the intermediate image is 8-bit)."""

    def __init__(self, pre: nn.Module, post: nn.Module):
        super().__init__()
        self.pre, self.post = pre, post

    def forward(self, x):
        return self.post(self.pre(x).clamp(0, 1))


def build_chain(name: str, wdir: Path | None = None) -> Chain:
    if name not in CHAINS:
        raise KeyError(f"no chain '{name}'. Available: {sorted(CHAINS)}")
    pre, post = CHAINS[name]
    up = Bicubic(4) if post == "bicubic" else build_model(post, wdir=wdir)
    return Chain(build_restorer(pre, wdir), up).eval()
