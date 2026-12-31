"""Basic degradation operations on uint8 RGB images. Every random operation takes a
``numpy.random.Generator`` so that it is deterministic for a given seed."""
from __future__ import annotations

import cv2
import numpy as np

from ..data.resize import imresize


def bicubic_down(hr: np.ndarray, scale: int) -> np.ndarray:
    """MATLAB-style bicubic downscaling, as in NTIRE. ``hr`` must be divisible by ``scale``."""
    h, w = hr.shape[:2]
    if h % scale or w % scale:
        raise ValueError(f"the {h}×{w} image is not divisible by {scale}")
    return imresize(hr, out_size=(h // scale, w // scale))


def jpeg(img: np.ndarray, quality: int, chroma444: bool = False) -> np.ndarray:
    """JPEG encode and decode at ``quality`` (libjpeg scale 1..100).

    OpenCV uses 4:2:0 chroma subsampling by default (Y 2×2, Cb and Cr 1×1); ``chroma444`` keeps full chroma.
    """
    flags = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if chroma444:
        flags += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], flags)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])


def _codec(img: np.ndarray, ext: str, flags: list[int], name: str) -> np.ndarray:
    ok, buf = cv2.imencode(ext, img[:, :, ::-1], flags)
    if not ok:
        raise RuntimeError(f"{name} encoding failed (was OpenCV built with the {name} codec?)")
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if out is None or out.shape != img.shape:
        raise RuntimeError(f"{name} decoding failed or changed the size")
    return np.ascontiguousarray(out[:, :, ::-1])


def webp(img: np.ndarray, quality: int) -> np.ndarray:
    """Lossy WebP encode and decode (libwebp through OpenCV, scale 1..100)."""
    return _codec(img, ".webp", [cv2.IMWRITE_WEBP_QUALITY, int(quality)], "WebP")


def avif(img: np.ndarray, quality: int) -> np.ndarray:
    """AVIF encode and decode (libavif through OpenCV, scale 0..100; 100 is lossless)."""
    return _codec(img, ".avif", [cv2.IMWRITE_AVIF_QUALITY, int(quality)], "AVIF")


def jpeg_shifted(img: np.ndarray, quality: int, dy: int, dx: int) -> np.ndarray:
    """JPEG with a block grid offset from the image: reflect-pad ``dy`` rows on top and ``dx`` columns on the left, encode, then crop back.

    Simulates an ear crop taken from an already compressed image, where the 8×8 grid does not start at the corner of the crop. The size is unchanged.
    """
    if dy == 0 and dx == 0:
        return jpeg(img, quality)
    pad = np.pad(img, ((dy, 0), (dx, 0), (0, 0)), mode="reflect")
    return np.ascontiguousarray(jpeg(pad, quality)[dy:, dx:])


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    k = int(2 * np.ceil(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT_101)


def gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise, ``sigma`` on the 0..255 scale."""
    if sigma <= 0:
        return img
    x = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)
