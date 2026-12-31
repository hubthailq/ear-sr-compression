"""Training datasets, with three sampling protocols.

native: crop patches from the original image (492×702 for AMI). The scale differs
        from test time; control arm only.
fixed : downscale the original to the size of the current cell (``tier``), then crop patches.
        This is the obvious choice for someone training an SR model.
rand  : downscale the original to a short side s drawn at random from a grid in
        [tier_min, tier_max], then crop patches; one model for all sizes.

LR images are made by degrading the whole HR image (already at size s) and only then cropping
aligned patches. Cropping the HR patch first and then downscaling would be wrong at the patch
borders, because the antialiasing filter reflects at the edges.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..degrade.pipelines import DegradeParams, degrade
from ..io import imread_rgb
from .resize import center_crop_to_multiple, imresize

PROTOCOLS = ("native", "fixed", "rand")


def short_side_transform(h: int, w: int, s: int | None, multiple: int = 4) -> tuple[float, float, float, float]:
    """Coordinate transform matching ``resize_short_side`` (or a centre crop only, if
    ``s`` is None): returns (fy, fx, oy, ox) such that a point (x, y) of the original, in the
    pixel-centre convention, maps to the new image as
        x' = (x + 0.5) * fx - 0.5 - ox,   y' = (y + 0.5) * fy - 0.5 - oy.
    """
    if s is None or min(h, w) == s:
        nh, nw, fy, fx = h, w, 1.0, 1.0
    else:
        nh, nw = (int(round(h * s / w)), s) if h >= w else (s, int(round(w * s / h)))
        fy, fx = nh / h, nw / w
    return fy, fx, float((nh % multiple) // 2), float((nw % multiple) // 2)


def point_heatmaps(xy: np.ndarray, size: int, sigma: float, mode: str = "heatmap") -> np.ndarray:
    """``size``×``size`` Gaussian maps for the points ``xy`` (K, 2) in the pixel coordinates
    of the patch. mode 'heatmap': K channels; 'points': 1 channel (maximum over points)."""
    g = np.arange(size, dtype=np.float32)
    d2 = (g[None, None, :] - xy[:, 0, None, None]) ** 2 + (g[None, :, None] - xy[:, 1, None, None]) ** 2
    hm = np.exp(-d2 / (2 * sigma * sigma)).astype(np.float32)
    return hm if mode == "heatmap" else hm.max(0, keepdims=True)


def resize_short_side(img: np.ndarray, s: int, multiple: int = 4) -> np.ndarray:
    """Downscale to short side ``s``, then centre-crop to a multiple of ``multiple``."""
    h, w = img.shape[:2]
    if min(h, w) == s:
        return center_crop_to_multiple(img, multiple)
    if h >= w:
        out = (int(round(h * s / w)), s)
    else:
        out = (s, int(round(w * s / h)))
    return center_crop_to_multiple(imresize(img, out_size=out), multiple)


def _short_side(path) -> int:
    """Short side of an image, reading only the file header."""
    from PIL import Image

    with Image.open(path) as im:
        return min(im.size)


class _LRU:
    def __init__(self, max_items: int):
        self.max, self.d = max_items, OrderedDict()

    def get(self, k, make):
        if k in self.d:
            self.d.move_to_end(k)
            return self.d[k]
        v = make()
        self.d[k] = v
        if len(self.d) > self.max:
            self.d.popitem(last=False)
        return v


def photometric_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Change brightness, gamma and colour balance of a uint8 RGB image; values above 255 are clipped, as in an over-exposed photo.

    Why this exists: AMI was shot indoors against a dark background and no image has bright regions (the 99th
    pixel percentile is at most 199). A model fine-tuned on AMI alone fails on images with bright regions: SPAN drops
    from 39.6 dB to 11 dB when the brightness of the validation images is multiplied by 1.6, while the published model stays at 35 dB.
    Range: brightness gain 0.7 to 2.2 (log scale), gamma 0.7 to 1.4, each colour channel shifted by at most 10%.
    """
    gain = float(np.exp(rng.uniform(np.log(0.7), np.log(2.2))))
    gamma = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))
    ch = rng.uniform(0.9, 1.1, size=3)
    x = (img.astype(np.float64) / 255.0) ** gamma * (gain * ch)
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


class SRTrainDataset(Dataset):
    """Each item: (lr, hr) float tensors in [0, 1], of size patch_lr and patch_lr × scale.

    paths     : list of original images (already filtered to the training subjects of the fold).
    protocol  : native | fixed | rand.
    tier      : size of the current cell (for 'fixed').
    rand_grid : short-side grid for 'rand', default 96, 104, ..., 192.
    degrade_kind, params: degradation type.
    min_downscale: the original must be downscaled at least this many times to give the HR image
                (safety margin for in-the-wild JPEG images; AMI uses 1.0). Images too small
                for every size are dropped; ``self.dropped`` records how many.
    photo_prob: probability of applying ``photometric_jitter`` to the HR image **before** degradation (the LR image is made
                from the changed HR image, so clipped regions and compression artefacts are where they should be). 0 changes nothing and
                the samples are identical to those of the version without this option.
    landmarks : dict image path (str) -> (K, 2) array of (x, y) coordinates on the original image
                (N1). If given, each item is (lr, hr, maps, has_label): Gaussian maps at LR
                resolution; ``has_label`` = 0 for images without landmarks.
    Sample ``idx`` is drawn with a random generator seeded by (seed, idx), so the result
    does not depend on the number of workers and training resumes exactly where it stopped.
    The training loop walks idx = 0, 1, 2, ... exactly once (no epochs).
    """

    def __init__(self, paths: list, scale: int = 4, protocol: str = "rand", patch_lr: int = 24,
                 tier: int = 144, rand_grid: tuple[int, ...] = tuple(range(96, 193, 8)),
                 degrade_kind: str = "bic", params: DegradeParams | None = None, hflip: bool = True,
                 rot90: bool = False, seed: int = 0, cache_items: int = 4096,
                 landmarks: dict | None = None, n_landmarks: int = 55, aux_mode: str = "heatmap",
                 aux_sigma: float = 1.0, min_downscale: float = 1.0, photo_prob: float = 0.0):
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if not 0.0 <= photo_prob <= 1.0:
            raise ValueError("photo_prob must be in [0, 1]")
        self.photo_prob = float(photo_prob)
        if not paths:
            raise ValueError("the image list is empty")
        self.paths = [Path(p) for p in paths]
        self.scale, self.protocol, self.patch_lr = scale, protocol, patch_lr
        self.tier, self.rand_grid = tier, tuple(rand_grid)
        self.min_downscale, self.dropped = float(min_downscale), 0
        # allowed HR sizes for each image (the original is never upscaled to make ground truth)
        self.sizes: list[tuple[int, ...]] | None = None
        if protocol != "native":
            want = (tier,) if protocol == "fixed" else self.rand_grid
            keep, sizes = [], []
            for q in self.paths:
                short = _short_side(q)
                ok = tuple(v for v in want if v * self.min_downscale <= short)
                if ok:
                    keep.append(q)
                    sizes.append(ok)
            self.dropped = len(self.paths) - len(keep)
            if not keep:
                raise ValueError(f"no image is large enough for size {want} with margin {min_downscale}")
            self.paths, self.sizes = keep, sizes
        self.kind, self.params = degrade_kind, params
        self.hflip, self.rot90 = hflip, rot90
        self.seed = seed
        self.landmarks = None if landmarks is None else {str(k): np.asarray(v, np.float32) for k, v in landmarks.items()}
        if self.landmarks is not None:
            if rot90:
                raise ValueError("rot90 is not supported with landmarks")
            if aux_mode not in ("heatmap", "points"):
                raise ValueError("aux_mode must be 'heatmap' or 'points'")
            bad = [k for k, v in self.landmarks.items() if v.shape != (n_landmarks, 2)]
            if bad:
                raise ValueError(f"{len(bad)} images have a number of landmarks other than {n_landmarks}, e.g. {bad[0]}")
        self.n_landmarks, self.aux_mode, self.aux_sigma = n_landmarks, aux_mode, aux_sigma
        self._shape: dict = {}
        self._orig = _LRU(max(64, cache_items // 4))
        self._hr = _LRU(cache_items)
        self._lr = _LRU(cache_items)

    def __len__(self) -> int:
        return 1 << 40  # effectively infinite; the training loop supplies the index

    def _hr_image(self, i: int, s: int | None) -> np.ndarray:
        def make():
            orig = self._orig.get(i, lambda: imread_rgb(self.paths[i]))
            self._shape[i] = orig.shape[:2]
            if s is None:  # native
                return center_crop_to_multiple(orig, self.scale)
            return resize_short_side(orig, s, multiple=max(4, self.scale))
        return self._hr.get((i, s), make)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng([self.seed, int(idx)])
        i = int(rng.integers(len(self.paths)))
        if self.protocol == "native":
            s = None
        elif self.protocol == "fixed":
            s = self.tier
        else:
            s = int(rng.choice(self.sizes[i]))
        hr = self._hr_image(i, s)
        jitter = False
        if self.photo_prob > 0.0:
            # separate generator, so that enabling this option does not change the other draws (image, size, crop position, flip)
            prng = np.random.default_rng([self.seed, int(idx), 7919])
            jitter = bool(prng.random() < self.photo_prob)
            if jitter:
                hr = photometric_jitter(hr, prng)
        if self.kind == "bic" and jitter:
            lr = degrade(hr, self.scale, "bic")            # the HR image was changed: do not use the cache
        elif self.kind == "bic":
            lr = self._lr.get((i, s), lambda: degrade(hr, self.scale, "bic"))
        else:  # random degradation: generated anew each time
            lr = degrade(hr, self.scale, self.kind, seed=int(rng.integers(1 << 31)), key=str(idx),
                         params=self.params)
        p = self.patch_lr
        lh, lw = lr.shape[:2]
        if lh < p or lw < p:
            raise RuntimeError(f"the {lh}×{lw} LR image is smaller than patch {p}; reduce patch_lr or increase the image size")
        y, x = int(rng.integers(lh - p + 1)), int(rng.integers(lw - p + 1))
        lp = lr[y:y + p, x:x + p]
        hp = hr[y * self.scale:(y + p) * self.scale, x * self.scale:(x + p) * self.scale]
        flipped = bool(self.hflip and rng.random() < 0.5)
        if flipped:
            lp, hp = lp[:, ::-1], hp[:, ::-1]
        if self.rot90:
            k = int(rng.integers(4))
            lp, hp = np.rot90(lp, k), np.rot90(hp, k)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div_(255.0)
        if self.landmarks is None:
            return to_t(lp), to_t(hp)
        n_ch = self.n_landmarks if self.aux_mode == "heatmap" else 1
        pts = self.landmarks.get(str(self.paths[i]))
        if pts is None:
            return to_t(lp), to_t(hp), torch.zeros(n_ch, p, p), torch.zeros(())
        if i not in self._shape:  # HR image taken from the cache but original size not recorded (does not happen within one process)
            self._shape[i] = imread_rgb(self.paths[i]).shape[:2]
        oh, ow = self._shape[i]
        mult = self.scale if s is None else max(4, self.scale)
        fy, fx, oy, ox = short_side_transform(oh, ow, s, mult)
        # original -> HR image -> LR image -> patch
        px = ((pts[:, 0] + 0.5) * fx - ox) / self.scale - 0.5 - x
        py = ((pts[:, 1] + 0.5) * fy - oy) / self.scale - 0.5 - y
        if flipped:
            px = (p - 1) - px
        hm = point_heatmaps(np.stack([px, py], 1), p, self.aux_sigma, self.aux_mode)
        return to_t(lp), to_t(hp), torch.from_numpy(hm), torch.ones(())


class MixedDataset(Dataset):
    """Mix several ``SRTrainDataset`` objects (e.g. AMI and extra EarVN1.0 images). Sample
    ``idx`` is taken from dataset k with probability ``probs[k]`` (default: proportional to image count),
    drawn with a generator seeded by (seed, idx), so it is reproducible."""

    def __init__(self, parts: list, probs: list[float] | None = None, seed: int = 0):
        if not parts:
            raise ValueError("at least one dataset is required")
        self.parts = list(parts)
        w = np.array(probs if probs is not None else [len(d.paths) for d in self.parts], dtype=np.float64)
        if len(w) != len(self.parts) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("invalid probs")
        self.cum = np.cumsum(w / w.sum())
        self.seed = seed

    @property
    def paths(self) -> list:
        return [p for d in self.parts for p in d.paths]

    def __len__(self) -> int:
        return 1 << 40

    def __getitem__(self, idx: int):
        u = np.random.default_rng([self.seed, 7919, int(idx)]).random()
        k = min(int(np.searchsorted(self.cum, u, side="right")), len(self.parts) - 1)
        return self.parts[k][idx]


def list_images(root: str | Path, exts=(".png", ".jpg", ".jpeg", ".bmp")) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in exts)
