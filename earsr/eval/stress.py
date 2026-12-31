""""Bright image" test: does the model still work when images are brighter than the training data?

Why this test exists: a model fine-tuned on AMI alone had a normal validation PSNR
(39.3 dB) but failed completely on EarVN1.0 images with bright regions (SPAN: 15.9 dB, published baseline 35.4 dB).
AMI has no such image, so ordinary validation cannot see this. The test multiplies the brightness of the
validation images, scores again, and compares the gap to bicubic at each gain with the gap on the original images.
A stable model keeps that gap; a broken one drops by tens of dB. The comparison is with itself on the original images
(not a requirement to beat bicubic), because on compressed inputs a model that was not fine-tuned is below bicubic without being unstable.

The test is not used to select the checkpoint (that still follows validation PSNR); it only raises an alarm.
"""
from __future__ import annotations

import numpy as np

from ..data.resize import imresize
from ..degrade.pipelines import DegradeParams, degrade
from .metrics import crop_border, psnr, rgb_to_y

GAINS = (1.0, 1.4, 1.8)     # the first gain is the reference (original images)
MAX_GAP_DROP_DB = 1.5       # the gap to bicubic may drop at most this much from its value on the original images


def brighten(img: np.ndarray, gain: float) -> np.ndarray:
    """Multiply the brightness and clip at 255 (burnt-out regions), like an over-exposed photo."""
    return np.clip(np.round(img.astype(np.float64) * gain), 0, 255).astype(np.uint8)


def brightness_stress(predict, hrs: list, scale: int, kind: str = "bic", params: DegradeParams | None = None,
                      gains: tuple[float, ...] = GAINS, max_gap_drop_db: float = MAX_GAP_DROP_DB) -> dict:
    """Score ``predict`` (function lr uint8 -> sr uint8) on the ground-truth images ``hrs`` after scaling brightness.

    Inputs are regenerated from the changed ground truth with the degradation type ``kind`` of the run.
    Returns the mean PSNR-Y of the model and of bicubic at each gain, the number of images where the model is more than
    10 dB below bicubic (``n_broken``), the largest drop of the gap to bicubic relative to the first gain
    (``gap_drop``), and ``stable``: no broken image and that drop within ``max_gap_drop_db``.
    """
    f = lambda sr, hr: psnr(crop_border(rgb_to_y(sr), scale), crop_border(rgb_to_y(hr), scale))
    out: dict = {"gains": list(gains), "model": [], "bicubic": [], "n_broken": [], "n": len(hrs)}
    for g in gains:
        m, b = [], []
        for j, hr0 in enumerate(hrs):
            hr = brighten(hr0, g)
            lr = degrade(hr, scale, kind, seed=j, key=f"stress{g}", params=params)
            m.append(f(predict(lr), hr))
            b.append(f(imresize(lr, float(scale)), hr))
        m, b = np.array(m), np.array(b)
        out["model"].append(float(m.mean()))
        out["bicubic"].append(float(b.mean()))
        out["n_broken"].append(int((m < b - 10.0).sum()))
    gaps = [m - b for m, b in zip(out["model"], out["bicubic"])]
    out["gap_drop"] = float(max(gaps[0] - g for g in gaps))
    out["stable"] = bool(sum(out["n_broken"]) == 0 and out["gap_drop"] <= max_gap_drop_db)
    return out


def describe(res: dict) -> str:
    parts = [f"×{g:g}: {m:.2f} dB (bicubic {b:.2f}, broken {k}/{res['n']})"
             for g, m, b, k in zip(res["gains"], res["model"], res["bicubic"], res["n_broken"])]
    return (("STABLE" if res["stable"] else "UNSTABLE") + f" on bright images (largest drop of the gap to bicubic "
            f"{res['gap_drop']:.2f} dB). " + "; ".join(parts))
