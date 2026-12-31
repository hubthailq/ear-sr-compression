"""The degradation types.

- ``bic``: bicubic, as in NTIRE.
- ``bicjpeg{q}``: bicubic then JPEG at quality q. Used to see whether the ranking changes.
- ``generic``: blur, downscale, noise and compression with parameters drawn from wide
  Real-ESRGAN-like ranges (a shortened first-order version).
- ``est``: the same structure, with parameters taken from a file that ``fit_estimated`` produces
  from real EarVN1.0 images (N2).
- ``jpegmix``: bicubic then JPEG, with levels drawn from the ``jpeg_q`` distribution of the parameter file; no blur, no
  noise. Separates the "distribution of JPEG levels" from the rest of ``est``.
- ``jpegu``: bicubic then JPEG, with levels drawn uniformly from ``JPEGU_RANGE``; no parameter file needed. The baseline "compression,
  but nothing measured from data".

Each function takes a uint8 HR image and returns a uint8 LR image. With the same ``seed`` and the same
image key, the result is identical bit for bit.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ops


def rng_for(seed: int, key: str) -> np.random.Generator:
    """A separate random generator for each image, independent of the processing order."""
    h = hashlib.sha1(f"{seed}|{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


@dataclass
class DegradeParams:
    """Parameter ranges of the random degradation. ``jpeg_q`` is a list of (level, probability)."""
    blur_sigma: tuple[float, float] = (0.2, 3.0)
    blur_prob: float = 1.0
    noise_sigma: tuple[float, float] = (1.0, 30.0)
    noise_prob: float = 1.0
    jpeg_q: list = field(default_factory=lambda: [[30, 0.25], [50, 0.25], [70, 0.25], [90, 0.25]])
    jpeg_prob: float = 1.0
    source: str = "generic-default"

    @staticmethod
    def load(path: str | Path) -> "DegradeParams":
        with open(path) as f:
            d = json.load(f)
        return DegradeParams(**d)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=1)


JPEGU_RANGE = (60, 95)             # JPEG levels of the jpegu kind, both ends included
PARAM_KINDS = ("est", "jpegmix")   # kinds that require an estimated parameter file


def needs_params(kind: str) -> bool:
    return kind in PARAM_KINDS


def _draw_quality(p: DegradeParams, rng: np.random.Generator) -> int:
    qs = np.array([q for q, _ in p.jpeg_q], dtype=np.float64)
    pr = np.array([w for _, w in p.jpeg_q], dtype=np.float64)
    return int(rng.choice(qs, p=pr / pr.sum()))


def random_degrade(hr: np.ndarray, scale: int, p: DegradeParams, rng: np.random.Generator) -> np.ndarray:
    """blur -> bicubic downscale -> noise -> JPEG, with parameters drawn from ``p``."""
    x = hr
    if rng.random() < p.blur_prob:
        # sigma is in LR pixels, so it is multiplied by the scale factor when blurring at HR
        s = rng.uniform(*p.blur_sigma)
        x = ops.gaussian_blur(x, s * scale / 2.0)
    x = ops.bicubic_down(x, scale)
    if rng.random() < p.noise_prob:
        x = ops.gaussian_noise(x, rng.uniform(*p.noise_sigma), rng)
    if rng.random() < p.jpeg_prob:
        x = ops.jpeg(x, _draw_quality(p, rng))
    return x


_BICJPEG = re.compile(r"^bicjpeg(\d{1,3})$")
# Controls on the degradation order; used for scoring only, not for training.
_BICJPEG444 = re.compile(r"^bicjpeg(\d{1,3})c444$")          # like bicjpegQ but without chroma subsampling (4:4:4)
_SHIFTJPEG = re.compile(r"^shiftjpeg(\d{1,3})$")             # block grid offset 1..7 px from the image
_DBLJPEG = re.compile(r"^dbljpeg(\d{1,3})to(\d{1,3})$")      # compress at Q1 off grid, then again at Q2 on grid
_JPEGBIC = re.compile(r"^jpeg(\d{1,3})bic$")                 # compress the large image first, then downscale
_BICWEBP = re.compile(r"^bicwebp(\d{1,3})$")                # a codec other than JPEG, for scoring only
_BICAVIF = re.compile(r"^bicavif(\d{1,3})$")
SHIFT_RANGE = (1, 7)


def _shift(seed: int, key: str) -> tuple[int, int]:
    r = rng_for(seed, "shift|" + key)
    lo, hi = SHIFT_RANGE
    return int(r.integers(lo, hi + 1)), int(r.integers(lo, hi + 1))


def degrade(hr: np.ndarray, scale: int, kind: str, seed: int = 0, key: str = "",
            params: DegradeParams | None = None) -> np.ndarray:
    """The single entry point for creating an LR image.

    kind: ``bic`` | ``bicjpegQ`` | ``generic`` | ``est`` | ``jpegmix`` | ``jpegu``.
    ``est`` and ``jpegmix`` require ``params`` (loaded from the ``fit_estimated`` file).
    """
    if kind == "bic":
        return ops.bicubic_down(hr, scale)
    m = _BICJPEG.match(kind)
    if m:
        return ops.jpeg(ops.bicubic_down(hr, scale), int(m.group(1)))
    m = _BICJPEG444.match(kind)
    if m:
        return ops.jpeg(ops.bicubic_down(hr, scale), int(m.group(1)), chroma444=True)
    m = _SHIFTJPEG.match(kind)
    if m:
        return ops.jpeg_shifted(ops.bicubic_down(hr, scale), int(m.group(1)), *_shift(seed, key))
    m = _DBLJPEG.match(kind)
    if m:
        first = ops.jpeg_shifted(ops.bicubic_down(hr, scale), int(m.group(1)), *_shift(seed, key))
        return ops.jpeg(first, int(m.group(2)))
    m = _JPEGBIC.match(kind)
    if m:
        return ops.bicubic_down(ops.jpeg(hr, int(m.group(1))), scale)
    m = _BICWEBP.match(kind)
    if m:
        return ops.webp(ops.bicubic_down(hr, scale), int(m.group(1)))
    m = _BICAVIF.match(kind)
    if m:
        return ops.avif(ops.bicubic_down(hr, scale), int(m.group(1)))
    if kind == "generic":
        return random_degrade(hr, scale, params or DegradeParams(), rng_for(seed, key))
    if kind == "est":
        if params is None:
            raise ValueError("kind 'est' needs params estimated from real images")
        return random_degrade(hr, scale, params, rng_for(seed, key))
    if kind == "jpegmix":
        if params is None:
            raise ValueError("kind 'jpegmix' needs params estimated from real images")
        return ops.jpeg(ops.bicubic_down(hr, scale), _draw_quality(params, rng_for(seed, key)))
    if kind == "jpegu":
        lo, hi = JPEGU_RANGE
        return ops.jpeg(ops.bicubic_down(hr, scale), int(rng_for(seed, key).integers(lo, hi + 1)))
    raise ValueError(f"unknown degradation kind: {kind}")
