"""Training data for the landmark detector.

Each sample: crop a frame around the ear from the original image (landmark bounding box, randomly
enlarged, forced to the aspect ratio of the input), with slight rotation, horizontal flip, brightness change and random
blur; then bring it to ``input_hw``. The frame is enlarged at random so that the detector tolerates
different framings (AMI: the ear fills most of the image; in-the-wild images: looser).

Cropping, rotation and scaling use one ``cv2.warpAffine`` (bilinear). This is a deliberate
exception to the "single resizing function" rule: it is used only for detector training
images, never for benchmark ground truth or LR images.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..io import imread_rgb


def crop_matrix(pts: np.ndarray, input_hw: tuple[int, int], margin: tuple[float, float, float, float],
                angle_deg: float = 0.0, flip: bool = False) -> np.ndarray:
    """2×3 affine matrix mapping the original image to the ``input_hw`` input.

    ``margin`` = (left, top, right, bottom): enlargement around the landmark bounding box,
    as fractions of the box width and height. The enlarged box is then widened to
    the aspect ratio of the input (so the ear is not distorted).
    """
    h_in, w_in = input_hw
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    x0, x1 = x0 - margin[0] * bw, x1 + margin[2] * bw
    y0, y1 = y0 - margin[1] * bh, y1 + margin[3] * bh
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if bw / bh < w_in / h_in:
        bw = bh * w_in / h_in
    else:
        bh = bw * h_in / w_in
    s = w_in / bw
    a = np.deg2rad(angle_deg)
    c, sn = np.cos(a) * s, np.sin(a) * s
    m = np.array([[c, -sn, 0.0], [sn, c, 0.0]], dtype=np.float64)
    # box centre to input centre (pixel-centre convention)
    m[:, 2] = np.array([(w_in - 1) / 2, (h_in - 1) / 2]) - m[:, :2] @ np.array([cx, cy])
    if flip:
        m = np.array([[-1.0, 0.0, w_in - 1.0], [0.0, 1.0, 0.0]]) @ np.vstack([m, [0, 0, 1]])
    return m


def apply_matrix(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    return (pts.astype(np.float64) @ m[:, :2].T + m[:, 2]).astype(np.float32)


class LandmarkDataset(Dataset):
    """items: list of (image path, (K, 2) landmark array in original image coordinates)."""

    def __init__(self, items: list, input_hw: tuple[int, int] = (136, 96), train: bool = True, seed: int = 0,
                 margin_range: tuple[float, float] = (0.02, 0.35), max_angle: float = 20.0):
        if not items:
            raise ValueError("no images")
        self.items = [(Path(p), np.asarray(q, np.float32)) for p, q in items]
        self.input_hw, self.train, self.seed = tuple(input_hw), train, seed
        self.margin_range, self.max_angle = margin_range, max_angle
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, pts = self.items[i]
        img = imread_rgb(path)
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            margin = tuple(rng.uniform(*self.margin_range, 4))
            angle = float(rng.uniform(-self.max_angle, self.max_angle))
            flip = bool(rng.random() < 0.5)
        else:
            mid = float(np.mean(self.margin_range))
            margin, angle, flip, rng = (mid,) * 4, 0.0, False, None
        m = crop_matrix(pts, self.input_hw, margin, angle, flip)
        out = cv2.warpAffine(img, m, (self.input_hw[1], self.input_hw[0]), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        if self.train:
            x = out.astype(np.float32)
            x = (x - 127.5) * rng.uniform(0.7, 1.3) + 127.5 + rng.uniform(-25, 25)
            if rng.random() < 0.5:
                x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.3, 1.8)))
            if rng.random() < 0.3:
                x = x + rng.normal(0, rng.uniform(1, 6), x.shape)
            out = np.clip(x, 0, 255).astype(np.uint8)
        t = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).float().div_(255.0)
        return t, torch.from_numpy(apply_matrix(pts, m))


def split_items(items: list, part: str = "all", val_frac: float = 0.1) -> tuple[list, list]:
    """Split by file name, deterministically. ``part``: 'a' and 'b' are two disjoint halves
    (for two detectors with different data splits); 'all' uses the whole set. Within the chosen
    part, the last ``val_frac`` in hash order is used for validation."""
    import hashlib

    key = lambda it: hashlib.sha1(Path(it[0]).name.encode()).hexdigest()
    items = sorted(items, key=key)
    if part == "a":
        items = items[0::2]
    elif part == "b":
        items = items[1::2]
    elif part != "all":
        raise ValueError("part must be a, b or all")
    n_val = max(1, int(round(len(items) * val_frac)))
    return items[:-n_val], items[-n_val:]
