"""Context test: how much does the error grow when the context around the input image is missing?

Idea. Take a wide enough LR frame and a window in its middle. Run the network on the
window plus a band of real context m pixels wide on every side, then keep only the part of
the output that belongs to the window. At m = 0 the network sees only the window and has to pad at the border, exactly
as in the benchmark. Because the same window is scored at every m, the difference in
error at the same pixels is due to missing context, not to the border content differing from
the central content.

Two more conditions, needing no training, separate two causes:
- ``rep16`` / ``ref16``: m = 0, but before entering the network the window is padded by 16 px
  by edge replication or reflection, which is then cropped from the output. This moves the zero
  padding of the network away from the window without adding real information.
  If the error returns close to the level with real context, the loss is due to zero padding.
  If the error stays as at m = 0, the loss is due to missing information, which no padding
  can recover.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..data.resize import imresize
from ..io import to_tensor, to_uint8
from .metrics import rgb_to_y

RING_EDGES = (0, 1, 2, 3, 4, 8)  # rings by distance to the window edge (LR px): 0,1,2,3,[4..7],[8..]


@dataclass(frozen=True)
class ContextConfig:
    win_hw: tuple[int, int] = (51, 36)       # LR window (H, W): the input size of the main cell
    margins: tuple[int, ...] = (0, 4, 8, 16, 24)
    prepad: tuple[tuple[str, int], ...] = (("replicate", 16), ("reflect", 16))
    scale: int = 4

    @property
    def max_margin(self) -> int:
        return max(self.margins)

    @property
    def frame_lr_hw(self) -> tuple[int, int]:
        m = self.max_margin
        return self.win_hw[0] + 2 * m, self.win_hw[1] + 2 * m


def make_context_frame(img: np.ndarray, cfg: ContextConfig) -> tuple[np.ndarray, ContextConfig]:
    """uint8 original -> HR frame of exactly ``scale × frame_lr_hw``.

    For a landscape image the window is rotated accordingly. The image is downscaled just enough for
    the frame to fit inside it, then centre-cropped. Returns the frame and the rotated configuration.
    """
    h, w = img.shape[:2]
    if w > h:
        cfg = ContextConfig((cfg.win_hw[1], cfg.win_hw[0]), cfg.margins, cfg.prepad, cfg.scale)
    fh, fw = cfg.frame_lr_hw[0] * cfg.scale, cfg.frame_lr_hw[1] * cfg.scale
    r = max(fh / h, fw / w)
    if r > 1.0:
        raise ValueError(f"the {h}×{w} image is smaller than the required {fh}×{fw} frame")
    nh, nw = max(fh, int(round(h * r))), max(fw, int(round(w * r)))
    small = imresize(img, out_size=(nh, nw))
    t, l = (nh - fh) // 2, (nw - fw) // 2
    return small[t:t + fh, l:l + fw], cfg


def ring_index(win_hw: tuple[int, int], scale: int) -> np.ndarray:
    """Ring index of every HR pixel of the window, following RING_EDGES."""
    h, w = win_hw
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx))
    idx = np.searchsorted(np.array(RING_EDGES), d, side="right") - 1
    return np.kron(idx, np.ones((scale, scale), dtype=np.int64))


@torch.no_grad()
def run_context_test(predict, frame_hr: np.ndarray, cfg: ContextConfig) -> list[dict]:
    """Run all conditions for one frame. ``predict``: function lr uint8 -> sr uint8.

    Returns a list of rows: cond, psnr_y, mse_y, mse_ring0..5.
    """
    s = cfg.scale
    M = cfg.max_margin
    wh, ww = cfg.win_hw
    lr_full = imresize(frame_hr, out_size=(frame_hr.shape[0] // s, frame_hr.shape[1] // s))
    hr_win = frame_hr[M * s:(M + wh) * s, M * s:(M + ww) * s]
    hy = rgb_to_y(hr_win)
    rings = ring_index(cfg.win_hw, s)
    rows = []

    def score(sr_win: np.ndarray, cond: str) -> None:
        e2 = (rgb_to_y(sr_win) - hy) ** 2
        row = {"cond": cond, "mse_y": float(e2.mean()),
               "psnr_y": float(10 * np.log10(255.0 ** 2 / max(e2.mean(), 1e-12)))}
        for k in range(len(RING_EDGES)):
            sel = rings == k
            row[f"mse_ring{k}"] = float(e2[sel].mean()) if sel.any() else float("nan")
        rows.append(row)

    for m in cfg.margins:
        x = lr_full[M - m:M + wh + m, M - m:M + ww + m]
        sr = predict(np.ascontiguousarray(x))
        score(sr[m * s:(m + wh) * s, m * s:(m + ww) * s], f"m{m}")
    win = np.ascontiguousarray(lr_full[M:M + wh, M:M + ww])
    for mode, p in cfg.prepad:
        xt = F.pad(to_tensor(win), (p, p, p, p), mode=mode)
        sr = predict(to_uint8(xt))
        score(sr[p * s:(p + wh) * s, p * s:(p + ww) * s], f"{mode[:3]}{p}")
    return rows
