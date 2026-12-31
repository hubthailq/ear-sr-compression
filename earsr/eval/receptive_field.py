"""Measure the receptive field of an SR network from gradients.

The gradient of the central output element is taken with respect to the input. ``radius`` is the largest
Chebyshev distance (in LR pixels) at which the gradient is still non-zero: the theoretical receptive
field. ``r95`` is the smallest radius containing 95% of the gradient energy: the effective
receptive field. If ``radius`` reaches the border of the test image, the network has a global operation (or
a receptive field larger than the test image) and ``saturated`` is True.
"""
from __future__ import annotations

import numpy as np
import torch


def measure_receptive_field(model: torch.nn.Module, scale: int, size: int = 97, n_inputs: int = 3,
                            seed: int = 0, tol: float = 0.0) -> dict:
    """Computed on a float64 copy of the model, counting every non-zero gradient
    (``tol=0``), so that the result does not depend on the magnitude of the weights."""
    import copy

    if size % 2 == 0:
        raise ValueError("size must be odd so that there is a central point")
    model = copy.deepcopy(model).double().eval()
    g = torch.Generator().manual_seed(seed)
    c = size // 2
    acc = torch.zeros(size, size, dtype=torch.float64)
    for _ in range(n_inputs):
        x = torch.rand(1, 3, size, size, generator=g, dtype=torch.float64).requires_grad_(True)
        try:
            y = model(x)
            y[..., c * scale:(c + 1) * scale, c * scale:(c + 1) * scale].sum().backward()
        except RuntimeError as e:  # e.g. the network has an in-place operation that blocks the gradient
            return {"radius": None, "r95": None, "saturated": None, "test_size": size,
                    "error": str(e).split("\n")[0][:160]}
        acc += x.grad.detach().abs().sum(1)[0].double()
    acc = acc.numpy()
    yy, xx = np.mgrid[0:size, 0:size]
    cheb = np.maximum(np.abs(yy - c), np.abs(xx - c))
    nz = acc > tol * acc.max()
    radius = int(cheb[nz].max()) if nz.any() else 0
    e = acc ** 2
    tot = e.sum()
    r95 = 0
    for r in range(c + 1):
        if e[cheb <= r].sum() >= 0.95 * tot:
            r95 = r
            break
    return {"radius": radius, "r95": int(r95), "saturated": bool(radius >= c), "test_size": size}
