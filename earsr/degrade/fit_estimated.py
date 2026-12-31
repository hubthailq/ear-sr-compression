"""N2: estimate degradation parameters from real small images (EarVN1.0).

This file uses only numpy, OpenCV and Pillow (no torch), so that it runs wherever
the raw data are.

Three things are estimated:
1. JPEG level: read the quantisation table of the file and derive the quality with the
   libjpeg formula. The most reliable of the three.
2. Noise level: the Immerkaer (1996) method on the high-frequency residual. JPEG compression
   has already removed some noise, so this is a lower bound of the noise before compression.
3. Blur: the blur kernel cannot be estimated from small compressed images. Instead, the sigma
   range is chosen so that the sharpness distribution of simulated images (from large images of
   the same dataset) is closest to that of the real small images (Kolmogorov-Smirnov
   distance). This limitation must be stated.

The parameters are fixed once, before any training, and only from the subjects set aside
for fitting.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# standard JPEG luminance quantisation table (Annex K), in row order
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def _table_for_quality(q: int) -> np.ndarray:
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((_STD_LUMA * s + 50) / 100), 1, 255)


def jpeg_quality_from_file(path: str | Path) -> int | None:
    """libjpeg quality (1..100) that best matches the luminance quantisation table of the file.
    Returns None if the file is not a JPEG or has no table."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            q = getattr(im, "quantization", None)
            if not q:
                return None
            tab = np.sort(np.array(q[0], dtype=np.float64))
    except Exception:
        return None
    best, best_err = None, np.inf
    for cand in range(1, 101):
        err = np.abs(np.sort(_table_for_quality(cand)) - tab).mean()
        if err < best_err:
            best, best_err = cand, err
    return best


def noise_sigma_immerkaer(gray: np.ndarray) -> float:
    """Noise standard deviation (0..255 scale) after Immerkaer."""
    g = gray.astype(np.float64)
    if min(g.shape) < 3:
        return float("nan")
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    r = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REFLECT_101)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6.0)


def sharpness(gray: np.ndarray) -> float:
    """Contrast-independent sharpness: Laplacian energy divided by variance."""
    g = gray.astype(np.float64)
    v = g.var()
    if v < 1e-6:
        return 0.0
    return float(cv2.Laplacian(g, cv2.CV_64F).var() / v)


def ks_distance(a, b) -> float:
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                        - np.searchsorted(b, grid, side="right") / len(b)).max())


def fit(real_small: list, large: list, scale: int = 4, target_short: tuple[int, int] = (24, 48),
        blur_candidates=((0.0, 0.0), (0.0, 0.3), (0.0, 0.6), (0.2, 0.6), (0.2, 1.0), (0.2, 1.5), (0.5, 1.5),
                         (0.5, 2.0), (1.0, 2.5), (1.0, 3.0)),
        seed: int = 0, max_images: int = 2000) -> dict:
    """Returns a dict of parameters in the ``DegradeParams`` format, with diagnostics.

    real_small: paths of real small images (short side within ``target_short``).
    large     : paths of large images of the same dataset, from the same fitting subjects.
    """
    from ..data.resize import imresize
    from . import ops

    rng = np.random.default_rng(seed)
    real_small = list(real_small)[:max_images]
    large = list(large)[:max_images]
    if len(real_small) < 20 or len(large) < 20:
        raise ValueError("at least 20 real small images and 20 large images are required")
    qs, sig, sharp_real = [], [], []
    for p in real_small:
        q = jpeg_quality_from_file(p)
        if q is not None:
            qs.append(q)
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        sig.append(noise_sigma_immerkaer(g))
        sharp_real.append(sharpness(g))
    if not qs:
        raise ValueError("no JPEG quantisation table could be read")
    vals, counts = np.unique(qs, return_counts=True)
    jpeg_q = [[int(v), float(c / counts.sum())] for v, c in zip(vals, counts)]
    sig = np.array([s for s in sig if np.isfinite(s)])
    noise_rng = (float(np.quantile(sig, 0.05)), float(np.quantile(sig, 0.95)))

    def simulate(blur_rng):
        # Every candidate reuses the same random stream (same size, noise and JPEG level for each image),
        # so candidates differ only in blur and the result does not depend on their order or number.
        rng = np.random.default_rng(seed)
        out = []
        for p in large:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = np.ascontiguousarray(img[:, :, ::-1])
            h, w = img.shape[:2]
            s_lr = int(rng.integers(target_short[0], target_short[1] + 1))
            s_hr = s_lr * scale
            if min(h, w) < s_hr:
                continue
            oh, ow = (int(round(h * s_hr / w)), s_hr) if h >= w else (s_hr, int(round(w * s_hr / h)))
            hr = imresize(img, out_size=(oh - oh % scale, ow - ow % scale))
            x = ops.gaussian_blur(hr, rng.uniform(*blur_rng) * scale / 2.0)
            x = ops.bicubic_down(x, scale)
            x = ops.gaussian_noise(x, rng.uniform(*noise_rng), rng)
            x = ops.jpeg(x, int(rng.choice(vals, p=counts / counts.sum())))
            out.append(sharpness(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)))
        return out

    diag = []
    for cand in blur_candidates:
        sim = simulate(cand)
        if len(sim) < 20:
            continue
        diag.append({"blur_sigma": list(cand), "ks": ks_distance(sim, sharp_real), "n_sim": len(sim)})
    if not diag:
        raise ValueError("cannot simulate: the large images are not large enough for the small size required")
    best = min(diag, key=lambda d: d["ks"])
    # An optimum at the largest blur of the grid means the grid is not wide enough. An optimum at "no blur" is not a
    # fault of the grid (blur cannot be smaller), but means the estimated degradation adds almost no blur.
    top = max(d["blur_sigma"][1] for d in diag)
    edge = {"best_is_no_blur": best["blur_sigma"][1] == 0.0, "best_at_upper_edge": best["blur_sigma"][1] == top}
    return {"params": {"blur_sigma": best["blur_sigma"], "blur_prob": 1.0, "noise_sigma": list(noise_rng),
                       "noise_prob": 1.0, "jpeg_q": jpeg_q, "jpeg_prob": 1.0,
                       "source": f"fit_estimated: {len(real_small)} real small images, {len(large)} large images"},
            "diagnostics": {"blur_candidates": diag, **edge, "n_real_small": len(sharp_real), "n_jpeg_tables": len(qs),
                            "jpeg_q_median": float(np.median(qs)), "noise_sigma_median": float(np.median(sig)),
                            "limitation": "blur is matched only through the sharpness distribution; noise is a lower bound because of compression"}}


def save_fit(result: dict, params_path: str | Path, diag_path: str | Path | None = None) -> None:
    Path(params_path).parent.mkdir(parents=True, exist_ok=True)
    with open(params_path, "w") as f:
        json.dump(result["params"], f, indent=1)
    if diag_path:
        with open(diag_path, "w") as f:
            json.dump(result["diagnostics"], f, indent=1)
