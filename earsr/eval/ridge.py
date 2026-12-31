"""Table of false and missed ridges: a check on whether an image is sharper for real or because
structure was invented, without landmarks and without deep networks.

Method. Edge maps of the ground truth and of the SR image are taken with Canny on the Y channel,
with both thresholds set from the median gradient magnitude of the ground truth ITSELF (the same
thresholds for both images, so that a sharper SR image gains nothing). With a tolerance of ``tol``
pixels:
    false ridge  = fraction of SR edge pixels with no ground-truth edge pixel within ``tol``
    missed ridge = fraction of ground-truth edge pixels with no SR edge pixel within ``tol``
Lower is better for both. ``ridge_f1`` combines the two.
"""
from __future__ import annotations

import cv2
import numpy as np

from .metrics import rgb_to_y


def _edges(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    g = np.clip(np.round(y), 0, 255).astype(np.uint8)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    return cv2.Canny(g, lo, hi, L2gradient=True) > 0


def canny_thresholds(hr_y: np.ndarray) -> tuple[float, float]:
    g = cv2.GaussianBlur(np.clip(np.round(hr_y), 0, 255).astype(np.uint8), (0, 0), 1.0).astype(np.float64)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    hi = float(max(20.0, np.quantile(mag, 0.85)))
    return 0.5 * hi, hi


def ridge_check(sr: np.ndarray, hr: np.ndarray, tol: int = 1, border: int = 4) -> dict:
    """``sr``, ``hr``: uint8 RGB of the same size. ``border``: removed before counting."""
    if sr.shape != hr.shape:
        raise ValueError("sr and hr must have the same size")
    hy, sy = rgb_to_y(hr), rgb_to_y(sr)
    lo, hi = canny_thresholds(hy)
    eh, es = _edges(hy, lo, hi), _edges(sy, lo, hi)
    if border > 0:
        eh, es = eh[border:-border, border:-border], es[border:-border, border:-border]
    # distance from every pixel to the nearest edge pixel of the other image
    dist_to_h = cv2.distanceTransform((~eh).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_s = cv2.distanceTransform((~es).astype(np.uint8), cv2.DIST_L2, 3)
    n_s, n_h = int(es.sum()), int(eh.sum())
    false_r = float((dist_to_h[es] > tol).mean()) if n_s else 0.0
    missed = float((dist_to_s[eh] > tol).mean()) if n_h else 0.0
    if n_h == 0 and n_s > 0:
        false_r = 1.0
    prec, rec = 1 - false_r, 1 - missed
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"ridge_false": false_r, "ridge_missed": missed, "ridge_f1": float(f1),
            "ridge_n_hr": n_h, "ridge_n_sr": n_s}
