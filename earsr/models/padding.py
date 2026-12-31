"""Change the border padding of any network (N5b), independently of its architecture.

Every ``nn.Conv2d`` with a kernel larger than 1×1 and with padding is switched to the new padding mode.
Padding modes have no learnable parameters, so existing weights still load; the network only gives
different results near the borders. Used for backbones in merged form (every NTIRE model
in the registry). The configurable SPAN backbone of the project handles padding itself in the
training branch too (``span.py``) and does not use this function.

Limitation: padding written by hand with ``F.pad`` or ``F.conv2d`` inside ``forward``
is not changed. ``count_padded_convs`` tells how many layers were changed; a test compares
outputs in the image interior to make sure no layer was missed or changed wrongly.
"""
from __future__ import annotations

import torch.nn as nn

MODES = ("zeros", "replicate", "reflect")
ALIAS = {"zero": "zeros", "zeros": "zeros", "replicate": "replicate", "reflect": "reflect"}


def _targets(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and max(m.kernel_size) > 1 and isinstance(m.padding, tuple) and max(m.padding) > 0:
            yield m


def count_padded_convs(model: nn.Module) -> int:
    return sum(1 for _ in _targets(model))


def set_padding_mode(model: nn.Module, mode: str) -> int:
    """Set the padding mode of every padded convolution. Returns the number of layers changed."""
    mode = ALIAS.get(mode, mode)
    if mode not in MODES:
        raise ValueError(f"padding mode must be one of {MODES}")
    n = 0
    for m in _targets(model):
        m.padding_mode = mode
        # nn.Conv2d uses this attribute when padding_mode is not 'zeros'
        m._reversed_padding_repeated_twice = tuple(x for p in reversed(m.padding) for x in (p, p))
        n += 1
    return n
