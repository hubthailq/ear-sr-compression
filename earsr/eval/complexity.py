"""Parameter and operation counts, on the deploy form (branches merged).

FLOPs here are multiply-accumulate operations of Conv2d and Linear layers for one input image,
without bias, as fvcore counts convolutions. The matrix multiplications in transformer
attention are not counted; the SwinIR figure is therefore lower than the true one and is
flagged ``flops_partial``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_flops(model: nn.Module, input_hw: tuple[int, int] = (256, 256),
                probe_hw: tuple[int, int] | None = (64, 64)) -> dict:
    """Count at ``probe_hw`` and scale by the number of pixels up to ``input_hw``. For purely
    convolutional networks the result equals a direct count (checked by a test) and is much
    faster for large networks. ``probe_hw=None``: count directly at ``input_hw``."""
    if probe_hw is not None and tuple(probe_hw) != tuple(input_hw):
        r = _count_flops_direct(model, probe_hw)
        k = (input_hw[0] * input_hw[1]) / (probe_hw[0] * probe_hw[1])
        return {"flops": int(round(r["flops"] * k)), "flops_g": r["flops"] * k / 1e9,
                "flops_partial": r["flops_partial"], "input_hw": tuple(input_hw), "probe_hw": tuple(probe_hw)}
    return _count_flops_direct(model, input_hw)


@torch.no_grad()
def _count_flops_direct(model: nn.Module, input_hw: tuple[int, int]) -> dict:
    total = [0]
    partial = [False]
    hooks = []

    def conv_hook(m: nn.Conv2d, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        total[0] += int(out.numel() / out.shape[0]) * k

    def lin_hook(m: nn.Linear, inp, out):
        total[0] += int(out.numel() / out.shape[0]) * m.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
        elif isinstance(m, nn.MultiheadAttention) or type(m).__name__ in ("WindowAttention",):
            partial[0] = True
    was = model.training
    model.eval()
    try:
        model(torch.zeros(1, 3, *input_hw))
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    return {"flops": total[0], "flops_g": total[0] / 1e9, "flops_partial": partial[0], "input_hw": input_hw}


def ntire_efficiency_score(runtime: float, flops: float, params: float, base_runtime: float,
                           base_flops: float, base_params: float,
                           weights: tuple[float, float, float] = (0.7, 0.15, 0.15)) -> float:
    """NTIRE Efficient SR style score: weighted sum of exp(2 × value / baseline value).

    Lower is better. The three baseline values must be measured in the same environment as the model
    being scored; this function has no NTIRE default constants.
    """
    import math

    w1, w2, w3 = weights
    return (w1 * math.exp(2 * runtime / base_runtime) + w2 * math.exp(2 * flops / base_flops)
            + w3 * math.exp(2 * params / base_params))
