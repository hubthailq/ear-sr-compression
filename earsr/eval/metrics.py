"""Full-reference metrics: PSNR, SSIM (Y and RGB), LPIPS, DISTS.

Conventions:
- Besides PSNR, SSIM, LPIPS and DISTS there are (for every model and image, no downloads needed):
  MS-SSIM (number of scales reduced with image size), GMSD, gradient PSNR, and LR-PSNR (consistency
  with the input). Through pyiqa (optional): ST-LPIPS, TOPIQ-FR, FSIM, VIF, PieAPP.
- PSNR-Y, SSIM-Y: MATLAB-style ``rgb2ycbcr`` Y channel (BT.601, range 16..235),
  with a border of the scale factor removed. This is the NTIRE Image SR convention.
- PSNR-RGB: on the uint8 RGB image, border of the scale factor removed. This is the
  NTIRE Efficient SR convention (the 26.90 dB threshold is computed this way).
- All metrics are computed on rounded uint8 images, as when the image is saved.

LPIPS and DISTS need ImageNet weights (AlexNet, VGG16). If they cannot be downloaded,
the functions return NaN with a reason and do not stop the program.
"""
from __future__ import annotations

import cv2
import numpy as np

__all__ = ["rgb_to_y", "psnr", "ssim", "ms_ssim", "gmsd", "grad_psnr", "lr_psnr", "crop_border", "crop_center",
           "PerceptualMetrics", "fr_metrics", "PYIQA_FR", "LR_PSNR_CAP"]

# full-reference metrics taken from pyiqa (pyiqa names; NOT RUN on the development machine)
PYIQA_FR = ("dists", "stlpips", "topiq_fr", "fsim", "vif", "pieapp")
LR_PSNR_CAP = 100.0   # dB; see lr_psnr


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float64 Y channel in 16..235 (not rounded), as in MATLAB."""
    x = img.astype(np.float64) / 255.0
    return 16.0 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]


def crop_border(img: np.ndarray, b: int) -> np.ndarray:
    return img if b <= 0 else img[b:-b, b:-b]


def crop_center(img: np.ndarray, margin: int) -> np.ndarray:
    """Central region: remove ``margin`` pixels on every side."""
    return crop_border(img, margin)


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    if a.shape != b.shape:
        raise ValueError(f"different sizes: {a.shape} and {b.shape}")
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / mse))


def _ssim_single(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    win = np.outer(k, k.T)
    mu1 = cv2.filter2D(a, -1, win)[5:-5, 5:-5]
    mu2 = cv2.filter2D(b, -1, win)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = cv2.filter2D(a * a, -1, win)[5:-5, 5:-5] - mu1_sq
    s2 = cv2.filter2D(b * b, -1, win)[5:-5, 5:-5] - mu2_sq
    s12 = cv2.filter2D(a * b, -1, win)[5:-5, 5:-5] - mu12
    m = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return float(m.mean())


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of Wang et al. (11×11 Gaussian window, σ = 1.5), range 0..255.

    2-D image: computed directly. 3-channel image: mean over channels.
    Returns NaN if a side is smaller than 11 px.
    """
    if a.shape != b.shape:
        raise ValueError(f"different sizes: {a.shape} and {b.shape}")
    if min(a.shape[:2]) < 11:
        return float("nan")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 2:
        return _ssim_single(a, b)
    return float(np.mean([_ssim_single(a[..., c], b[..., c]) for c in range(a.shape[2])]))


def _down2(x: np.ndarray) -> np.ndarray:
    """Downscale by 2 with 2×2 averaging (the last odd row or column is dropped)."""
    h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2
    x = x[:h, :w]
    return 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])


def _ssim_cs(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(SSIM, contrast-structure term), averaged, with the same window as ``ssim``."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    win = np.outer(k, k.T)
    f = lambda z: cv2.filter2D(z, -1, win)[5:-5, 5:-5]
    mu1, mu2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - mu1 * mu1, f(b * b) - mu2 * mu2, f(a * b) - mu1 * mu2
    cs = (2 * s12 + c2) / (s1 + s2 + c2)
    lum = (2 * mu1 * mu2 + c1) / (mu1 * mu1 + mu2 * mu2 + c1)
    return float((lum * cs).mean()), float(cs.mean())


_MS_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)   # Wang, Simoncelli, Bovik 2003


def ms_ssim(a: np.ndarray, b: np.ndarray, max_scales: int = 5) -> tuple[float, int]:
    """MS-SSIM on a 2-D image, range 0..255. Returns (value, number of scales used).

    The standard version uses 5 scales and needs at least 176 px per side. The ear images here are smaller,
    so the number of scales is reduced to fit the image (each scale needs at least 11 px after
    downscaling), and the standard weights of the scales used are renormalised to
    sum to 1. The value is therefore NOT comparable with 5-scale MS-SSIM in the literature;
    compare only between models at the same image size. Report the number of scales.
    """
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("ms_ssim needs two 2-D images of the same size")
    n = 0
    while n < max_scales and min(a.shape) // (2 ** n) >= 11:
        n += 1
    if n == 0:
        return float("nan"), 0
    w = np.array(_MS_WEIGHTS[:n]) / sum(_MS_WEIGHTS[:n])
    a, b = a.astype(np.float64), b.astype(np.float64)
    val = 1.0
    for i in range(n):
        s, cs = _ssim_cs(a, b)
        val *= max(s if i == n - 1 else cs, 0.0) ** w[i]
        if i < n - 1:
            a, b = _down2(a), _down2(b)
    return float(val), n


def _prewitt_mag(x: np.ndarray) -> np.ndarray:
    kx = np.array([[1, 0, -1]] * 3, dtype=np.float64) / 3.0
    gx = cv2.filter2D(x, -1, kx, borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(x, -1, kx.T, borderType=cv2.BORDER_REFLECT)
    return np.sqrt(gx * gx + gy * gy)


def gmsd(a: np.ndarray, b: np.ndarray, c: float = 170.0) -> float:
    """Gradient Magnitude Similarity Deviation (Xue et al., 2014), 2-D image in 0..255.
    LOWER is better; 0 for identical images. As in the original paper: downscale by 2 with
    2×2 averaging, Prewitt gradients, constant c = 170."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("gmsd needs two 2-D images of the same size")
    a, b = _down2(a.astype(np.float64)), _down2(b.astype(np.float64))
    if min(a.shape) < 3:
        return float("nan")
    g1, g2 = _prewitt_mag(a), _prewitt_mag(b)
    gms = (2 * g1 * g2 + c) / (g1 * g1 + g2 * g2 + c)
    return float(gms.std())


def grad_psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR between the gradient magnitude maps (Sobel 3×3) of the Y channel: measures the accuracy
    of edges and ridges alone, less dominated by flat regions than ordinary PSNR."""
    def mag(x):
        x = x.astype(np.float64)
        return np.hypot(cv2.Sobel(x, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_64F, 0, 1, ksize=3)) / 4.0
    return psnr(mag(a)[1:-1, 1:-1], mag(b)[1:-1, 1:-1])


def lr_psnr(sr: np.ndarray, hr: np.ndarray, scale: int) -> float:
    """Consistency with the input (LR-PSNR): bicubic downscale of both the SR image and the ground truth,
    then PSNR-Y. A model that invents detail can reach a good LPIPS while changing the
    low-frequency content; this metric catches that. The downscaled ground truth is used (not the
    degraded LR image), so that the metric is meaningful for every degradation type.

    Capped at ``LR_PSNR_CAP`` (100 dB): an SR image whose downscaled version equals the downscaled ground truth has infinite PSNR,
    and one infinite value ruins every mean."""
    from ..data.resize import imresize

    h, w = hr.shape[0] // scale, hr.shape[1] // scale
    return min(LR_PSNR_CAP, psnr(rgb_to_y(imresize(sr, out_size=(h, w))), rgb_to_y(imresize(hr, out_size=(h, w)))))


class PerceptualMetrics:
    """LPIPS (AlexNet) and DISTS, loaded once and reused.

    ``available`` says which metrics can be used; ``reason`` gives the cause otherwise.
    Library versions and backbones are recorded in ``info`` to be saved with the results.
    """

    def __init__(self, device: str = "cpu", want: tuple[str, ...] = ("lpips", "dists")):
        self.device = device
        self.fn: dict = {}        # name -> GpuFirst holding the metric network (prefers ``device``, CPU when out of memory)
        self._score: dict = {}    # name -> function (net, x, y) -> float
        self.reason: dict = {}
        self.info: dict = {}
        for name in want:
            try:
                if name == "lpips":
                    import lpips  # type: ignore

                    self._add("lpips", lambda dev: lpips.LPIPS(net="alex", verbose=False).to(dev).eval(),
                              lambda net, x, y: float(net(x * 2 - 1, y * 2 - 1).item()))
                    self.info["lpips"] = f"lpips {getattr(lpips, '__version__', '?')}, net=alex, v0.1"
                elif name in PYIQA_FR:
                    import pyiqa  # type: ignore

                    net = self._add(name, lambda dev, name=name: pyiqa.create_metric(name, device=dev),
                                    lambda net, x, y: float(net(x, y).item()))
                    self.info[name] = (f"pyiqa {getattr(pyiqa, '__version__', '?')}, {name}, "
                                       f"lower_better={getattr(net, 'lower_better', '?')}")
                else:
                    raise ValueError(f"unknown metric: {name}")
            except Exception as e:  # missing library or weights could not be downloaded
                self.fn.pop(name, None)
                self.reason[name] = f"{type(e).__name__}: {str(e)[:200]}"

    def _add(self, name: str, factory, score):
        """Register a metric: ``factory(device)`` builds the network, ``score(net, x, y)`` returns a number.
        The network is built at once (so that loading errors show here); returns it."""
        from ..device import GpuFirst

        runner = GpuFirst(factory, self.device, name=name).warm()
        self.fn[name], self._score[name] = runner, score
        return runner._get(runner.last_device)

    @property
    def available(self) -> list[str]:
        return list(self.fn)

    def __call__(self, sr: np.ndarray, hr: np.ndarray) -> dict:
        import torch

        out = {}
        if not self.fn:
            return out
        from ..device import full_precision

        with torch.no_grad(), full_precision():
            x = torch.from_numpy(sr).permute(2, 0, 1).float().div(255).unsqueeze(0)
            y = torch.from_numpy(hr).permute(2, 0, 1).float().div(255).unsqueeze(0)
            for k, runner in self.fn.items():
                score = self._score[k]
                try:  # GPU out-of-memory is handled by GpuFirst (rerun on the CPU); other errors give NaN
                    out[k] = runner.run(lambda net, dev: score(net, x.to(dev), y.to(dev)))
                except Exception:
                    out[k] = float("nan")
        return out


def fr_metrics(sr: np.ndarray, hr: np.ndarray, scale: int, center_margin_lr: int = 8,
               box: tuple[int, int, int, int] | None = None,
               perceptual: PerceptualMetrics | None = None) -> dict:
    """Metrics for a pair of uint8 RGB images.

    Three regions:
    - whole image, with a border of ``scale`` px removed (no suffix);
    - central region, ``center_margin_lr * scale`` px removed on every side (suffix ``_c``);
    - inside the ear bounding box ``box = (top, left, bottom, right)`` in HR coordinates
      (suffix ``_box``), if given.
    """
    if sr.shape != hr.shape:
        raise ValueError(f"different sizes: {sr.shape} and {hr.shape}")
    out: dict = {}
    sy, hy = rgb_to_y(sr), rgb_to_y(hr)
    b = scale
    out["psnr_y"] = psnr(crop_border(sy, b), crop_border(hy, b))
    out["ssim_y"] = ssim(crop_border(sy, b), crop_border(hy, b))
    out["psnr_rgb"] = psnr(crop_border(sr, b), crop_border(hr, b))
    out["ms_ssim_y"], out["ms_ssim_scales"] = ms_ssim(crop_border(sy, b), crop_border(hy, b))
    out["gmsd"] = gmsd(crop_border(sy, b), crop_border(hy, b))
    out["grad_psnr"] = grad_psnr(crop_border(sy, b), crop_border(hy, b))
    out["lr_psnr_y"] = lr_psnr(sr, hr, scale)
    m = center_margin_lr * scale
    if min(hr.shape[:2]) - 2 * m >= 8:
        out["psnr_y_c"] = psnr(crop_center(sy, m), crop_center(hy, m))
        out["ssim_y_c"] = ssim(crop_center(sy, m), crop_center(hy, m))
    else:
        out["psnr_y_c"] = float("nan")
        out["ssim_y_c"] = float("nan")
    if box is not None:
        t, l, bo, r = box
        out["psnr_y_box"] = psnr(sy[t:bo, l:r], hy[t:bo, l:r])
    if perceptual is not None:
        out.update(perceptual(sr, hr))
    return out
