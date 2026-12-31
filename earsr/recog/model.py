"""Recognition networks: one trained on ear images and a general-purpose feature network as a control."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# DINOv2 backbone (ViT, patch 14) through timm. The 160x112 input is interpolated to 168x112 (a multiple of 14) inside the network,
# so image preparation and evaluation stay as for ResNet.
DINOV2 = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m", "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m"}
VIT_HW = (168, 112)


class _ViTBackbone(nn.Module):
    def __init__(self, name: str, pretrained: bool):
        super().__init__()
        import timm

        self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=VIT_HW)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape[-2:]) != VIT_HW:
            x = F.interpolate(x, size=VIT_HW, mode="bilinear", align_corners=False)
        return self.vit(x)   # class-token (CLS) features


def _backbone(arch: str, init: str) -> tuple[nn.Module, int]:
    import torchvision

    if arch in DINOV2:
        net = _ViTBackbone(DINOV2[arch], pretrained=init != "none")
        return net, net.vit.num_features
    if arch not in ("resnet18", "resnet34", "resnet50"):
        raise ValueError(f"unsupported architecture: {arch}")
    net = getattr(torchvision.models, arch)(weights="IMAGENET1K_V1" if init == "imagenet" else None)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, dim


class EarEmbedder(nn.Module):
    """ResNet or DINOv2 -> normalised ``emb``-dimensional features; the cosine margin classifier head (CosFace) is used in training only."""

    def __init__(self, n_classes: int, arch: str = "resnet18", emb: int = 256, init: str = "none",
                 scale: float = 30.0, margin: float = 0.2):
        super().__init__()
        self.cfg = {"kind": "ear", "n_classes": n_classes, "arch": arch, "emb": emb, "scale": scale, "margin": margin}
        self.net, dim = _backbone(arch, init)
        self.head = nn.Sequential(nn.Linear(dim, emb), nn.BatchNorm1d(emb))
        self.weight = nn.Parameter(torch.randn(n_classes, emb) * 0.01)
        self.scale, self.margin = scale, margin

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.net(x)), dim=1)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        cos = self.embed(x) @ F.normalize(self.weight, dim=1).t()
        if y is not None:
            cos = cos - self.margin * F.one_hot(y, cos.shape[1]).to(cos.dtype)
        return self.scale * cos


class ImageNetFeatures(nn.Module):
    """Frozen ImageNet features that have never seen ear images. Used to check that conclusions do not depend on the recogniser."""

    def __init__(self, arch: str = "resnet50", init: str = "imagenet"):
        super().__init__()
        self.cfg = {"kind": "imagenet", "arch": arch}
        self.net, _ = _backbone(arch, init)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


def save_embedder(model: EarEmbedder, path: str | Path, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "extra": extra or {}}, path)


def load_recognizer(spec: str, device: str = "cpu", init: str = "imagenet") -> tuple[nn.Module, dict]:
    """``spec``: path to a train_recognizer.py checkpoint, or ``imagenet-<arch>`` for the control network."""
    if spec.startswith("imagenet-"):
        m = ImageNetFeatures(spec.split("-", 1)[1], init=init)
        return m.eval().to(device), {"cfg": m.cfg, "extra": {}}
    ck = torch.load(spec, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    m = EarEmbedder(c["n_classes"], c["arch"], c["emb"], "none", c["scale"], c["margin"])
    m.load_state_dict(ck["state"], strict=True)
    return m.eval().to(device), ck
