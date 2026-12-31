"""The only resizing function of the project: antialiased bicubic, compatible with
MATLAB ``imresize`` (the way NTIRE creates LR images).

Every place in the project that resizes an image must call ``imresize`` here.
Other libraries (PIL, OpenCV, torch) give results that differ by 0.1 to 1 dB.

Checked against the MATLAB-made LR images of Set5 (tests/test_resize.py).
"""
from __future__ import annotations

import numpy as np

__all__ = ["imresize", "modcrop", "center_crop_to_multiple"]


def _cubic(x: np.ndarray) -> np.ndarray:
    """Keys bicubic kernel with a = -0.5 (as in MATLAB)."""
    ax = np.abs(x)
    ax2 = ax * ax
    ax3 = ax2 * ax
    return ((1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def _weights_indices(in_len: int, out_len: int, scale: float, antialias: bool):
    """Interpolation weights and indices along one dimension (MATLAB's algorithm)."""
    kernel_width = 4.0
    if scale < 1 and antialias:
        kernel_width = kernel_width / scale
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - kernel_width / 2)
    p = int(np.ceil(kernel_width)) + 2
    ind = left[:, None] + np.arange(p, dtype=np.float64)[None, :]
    dist = u[:, None] - ind
    if scale < 1 and antialias:
        w = scale * _cubic(dist * scale)
    else:
        w = _cubic(dist)
    w = w / w.sum(axis=1, keepdims=True)
    # reflect at the borders, as MATLAB does
    aux = np.concatenate([np.arange(in_len), np.arange(in_len - 1, -1, -1)])
    ind = aux[np.mod(ind.astype(np.int64) - 1, aux.size)]
    keep = np.any(w != 0, axis=0)
    return w[:, keep], ind[:, keep]


def _resize_axis(img: np.ndarray, w: np.ndarray, ind: np.ndarray, axis: int) -> np.ndarray:
    img = np.moveaxis(img, axis, 0)
    out = np.einsum("op,op...->o...", w, img[ind])
    return np.moveaxis(out, 0, axis)


def imresize(img: np.ndarray, scale: float | None = None,
             out_size: tuple[int, int] | None = None, antialias: bool = True) -> np.ndarray:
    """Resize an image with MATLAB-style bicubic.

    img: H×W or H×W×C array; uint8 (0..255) or float (0..1).
    scale: factor (e.g. 0.25); or out_size=(H, W).
    A uint8 image returns uint8 (rounded and clipped as MATLAB does); a float image returns
    float64 without clipping.
    """
    if (scale is None) == (out_size is None):
        raise ValueError("exactly one of scale or out_size is required")
    is_uint8 = img.dtype == np.uint8
    x = img.astype(np.float64)
    h, w = x.shape[:2]
    if out_size is None:
        oh, ow = int(np.ceil(h * scale)), int(np.ceil(w * scale))
        sh = sw = float(scale)
    else:
        oh, ow = int(out_size[0]), int(out_size[1])
        sh, sw = oh / h, ow / w
    wh, ih = _weights_indices(h, oh, sh, antialias)
    ww, iw = _weights_indices(w, ow, sw, antialias)
    # MATLAB processes the dimension with the smaller factor first
    if sh <= sw:
        x = _resize_axis(x, wh, ih, 0)
        x = _resize_axis(x, ww, iw, 1)
    else:
        x = _resize_axis(x, ww, iw, 1)
        x = _resize_axis(x, wh, ih, 0)
    if is_uint8:
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    return x


def modcrop(img: np.ndarray, m: int) -> np.ndarray:
    """Crop at the top left so that both sides are divisible by m (NTIRE convention)."""
    h, w = img.shape[:2]
    return img[: h - h % m, : w - w % m]


def center_crop_to_multiple(img: np.ndarray, m: int) -> np.ndarray:
    """Centre-crop so that both sides are divisible by m."""
    h, w = img.shape[:2]
    nh, nw = h - h % m, w - w % m
    t, l = (h - nh) // 2, (w - nw) // 2
    return img[t: t + nh, l: l + nw]
