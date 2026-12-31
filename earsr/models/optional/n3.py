"""N3: choose two operating points (F: fidelity-leaning, P: sharpness-leaning) by the gate
bias, on the validation set. Test subjects are not used."""
from __future__ import annotations

import numpy as np
import torch

from ...eval.metrics import crop_border, psnr, rgb_to_y
from ...io import to_tensor, to_uint8
from .heads import TwoHeadGated

BIAS_GRID = (-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0)   # grid fixed in advance


@torch.no_grad()
def _val_psnr(model: TwoHeadGated, pairs, scale: int, gate=None) -> float:
    dev = next(model.parameters()).device
    v = []
    for lr, hr in pairs:
        sr = to_uint8(model(to_tensor(lr).to(dev), gate=gate))
        v.append(psnr(crop_border(rgb_to_y(sr), scale), crop_border(rgb_to_y(hr), scale)))
    return float(np.mean(v))


def choose_operating_points(model: TwoHeadGated, pairs: list, scale: int, fidelity_deficit_db: float = 0.05,
                            psnr_budget_db: float = 0.5, grid: tuple = BIAS_GRID) -> dict:
    """Sweep the gate bias over the fixed grid.

    F: the SMALLEST bias at which PSNR is at most ``fidelity_deficit_db`` below the fidelity head.
    P: the SMALLEST bias at which PSNR is at most ``psnr_budget_db`` below the fidelity head
       (a smaller bias uses the texture head more).
    A point for which no value qualifies is None.
    """
    model.eval()
    old = model.gate_bias
    ref = _val_psnr(model, pairs, scale, gate=1.0)
    curve = []
    for b in sorted(grid):
        model.gate_bias = float(b)
        curve.append({"gate_bias": float(b), "psnr_y": _val_psnr(model, pairs, scale)})
    model.gate_bias = old
    pick = lambda d: next((c["gate_bias"] for c in curve if c["psnr_y"] >= ref - d), None)
    return {"ref_psnr_y_fidelity_head": ref, "psnr_y_texture_head": _val_psnr(model, pairs, scale, gate=0.0),
            "F": pick(fidelity_deficit_db), "P": pick(psnr_budget_db), "curve": curve,
            "fidelity_deficit_db": fidelity_deficit_db, "psnr_budget_db": psnr_budget_db}
