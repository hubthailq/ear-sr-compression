"""Read and write landmark files in ``.pts`` format (the ibug format):

    version: 1
    n_points: 55
    {
    x1 y1
    ...
    }

Coordinates in ibug ``.pts`` files start at 1 (MATLAB style). By default ``read_pts``
subtracts 1 to give 0-based pixel-centre coordinates. CHECK this convention
on the real dataset before use (draw a few images with scripts/train_landmarks.py --preview).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def read_pts(path: str | Path, one_based: bool = True) -> np.ndarray:
    lines = [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]
    n = None
    for l in lines:
        if l.lower().startswith("n_points"):
            n = int(l.split(":")[1])
    try:
        a, b = lines.index("{"), lines.index("}")
    except ValueError as e:
        raise ValueError(f"{path}: missing curly braces") from e
    pts = np.array([[float(v) for v in l.split()[:2]] for l in lines[a + 1:b]], dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or (n is not None and len(pts) != n):
        raise ValueError(f"{path}: read {pts.shape}, n_points = {n}")
    return pts - 1.0 if one_based else pts


def write_pts(path: str | Path, pts: np.ndarray, one_based: bool = True) -> None:
    pts = np.asarray(pts, np.float64) + (1.0 if one_based else 0.0)
    body = "\n".join(f"{x:.3f} {y:.3f}" for x, y in pts)
    Path(path).write_text(f"version: 1\nn_points: {len(pts)}\n{{\n{body}\n}}\n")


def find_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    """(image, .pts file with the same name) pairs under ``root``, ordered by name."""
    out = []
    for p in sorted(Path(root).rglob("*.pts")):
        for ext in IMG_EXTS:
            q = p.with_suffix(ext)
            if q.exists():
                out.append((q, p))
                break
    return out
