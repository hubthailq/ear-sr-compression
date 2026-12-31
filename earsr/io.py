"""Image reading and writing; conversion between uint8 H×W×3 (RGB) and 1×3×H×W tensors in [0, 1]."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch


def imread_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 H×W×3 in RGB order. Grey images are repeated to 3 channels."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if img.dtype != np.uint8:
        raise ValueError(f"only 8-bit images are supported: {path} ({img.dtype})")
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] == 4:
        img = img[:, :, :3][:, :, ::-1]
    else:
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def imwrite_rgb(path: str | Path, img: np.ndarray) -> None:
    """Write a uint8 RGB image as PNG (lossless)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        raise ValueError("imwrite_rgb accepts uint8 only")
    ok = cv2.imwrite(str(path), img[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"cannot write image: {path}")


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 H×W×3 -> float32 1×3×H×W in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)


def to_uint8(t: torch.Tensor) -> np.ndarray:
    """float 1×3×H×W (or 3×H×W) in [0, 1] -> uint8 H×W×3, rounded and clipped."""
    if t.dim() == 4:
        t = t[0]
    x = t.detach().float().clamp_(0, 1).mul(255.0).round().permute(1, 2, 0).cpu().numpy()
    return x.astype(np.uint8)


def sha1_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_array(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()
