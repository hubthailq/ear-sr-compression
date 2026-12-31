"""Blending line and oracle gate, to decide whether to keep N3. No training.

Given two outputs for the same input: f_S (a PSNR-oriented model) and f_T (a
perceptual model).
- Blending line: α·f_S + (1 − α)·f_T, the same α for every pixel. This is the baseline that
  a pixel-wise gate must beat.
- Oracle gate: knows the ground truth and chooses per pixel. Takes f_S where the error of f_T exceeds
  that of f_S by more than τ, otherwise f_T. Two error definitions:
    'pixel' : L1 error at that pixel (an absolute upper bound);
    'window': mean L1 error in a k×k window around the pixel (closer to what
              a learned gate could do).
If neither oracle beats the blending line by at least 10% LPIPS at equal PSNR, N3 is dropped.
"""
from __future__ import annotations

import cv2
import numpy as np

ALPHAS = tuple(round(x, 2) for x in np.linspace(0, 1, 11))     # grid fixed in advance
TAUS = (0.0, 0.01, 0.02, 0.04, 0.08)                           # on the [0, 1] range


def _f(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float64) / 255.0


def _u8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)


def blend(f_s: np.ndarray, f_t: np.ndarray, alpha: float) -> np.ndarray:
    return _u8(alpha * _f(f_s) + (1 - alpha) * _f(f_t))


def oracle_mask(f_s: np.ndarray, f_t: np.ndarray, hr: np.ndarray, tau: float, mode: str = "pixel",
                k: int = 7) -> np.ndarray:
    """H×W bool mask: True = keep f_S."""
    e_s = np.abs(_f(f_s) - _f(hr)).mean(2)
    e_t = np.abs(_f(f_t) - _f(hr)).mean(2)
    if mode == "window":
        e_s = cv2.blur(e_s, (k, k), borderType=cv2.BORDER_REFLECT)
        e_t = cv2.blur(e_t, (k, k), borderType=cv2.BORDER_REFLECT)
    elif mode != "pixel":
        raise ValueError("mode must be 'pixel' or 'window'")
    return e_t > e_s + tau


def oracle_gate(f_s: np.ndarray, f_t: np.ndarray, hr: np.ndarray, tau: float, mode: str = "pixel",
                k: int = 7) -> tuple[np.ndarray, float]:
    """Returns (uint8 output, fraction of pixels taken from f_S)."""
    m = oracle_mask(f_s, f_t, hr, tau, mode, k)
    return np.where(m[..., None], f_s, f_t), float(m.mean())


def candidates(f_s: np.ndarray, f_t: np.ndarray, hr: np.ndarray, alphas=ALPHAS, taus=TAUS, k: int = 7):
    """Yields (method, param, output, fraction of f_S) for every point of the blending line and both oracles."""
    for a in alphas:
        yield "blend", float(a), blend(f_s, f_t, a), float(a)
    for mode in ("pixel", "window"):
        for t in taus:
            out, frac = oracle_gate(f_s, f_t, hr, t, mode, k)
            yield f"oracle_{mode}", float(t), out, frac
