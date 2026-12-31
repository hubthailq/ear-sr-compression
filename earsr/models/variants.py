"""Backbone variants for N5b: padding mode and depth-to-width ratio.

Three shapes with roughly the same number of operations (channels squared times the number of 3×3
convolutions in the backbone):
    ref : 48 channels, 6 blocks  (original SPAN)    48² × 20 = 46,080
    wide: 64 channels, 3 blocks  (shallow, wide)    64² × 11 = 45,056
    deep: 36 channels, 11 blocks (deep, narrow)     36² × 35 = 45,360
Equal operation counts do not guarantee equal latency. Before use, measure the real latency
(scripts/bench_local.py, deploy/jetson) and adjust the channel count until the difference is
at most 10% (scripts/match_latency.py finds the channel count).

Besides the three shape names, a variant accepts two numeric tags: ``cNN`` (channels) and ``bNN``
(blocks), e.g. ``zero-c56`` is "baseline widened to the same latency", ``reflect-c40-b9``.
The part after ``+`` (e.g. ``zero+gan``, ``zero+lr1e-4``) is only a label of the
run and does not change the architecture.
"""
from __future__ import annotations

import re

from .span import PADDING_MODES, SPAN

SHAPES: dict[str, tuple[int, int]] = {"ref": (48, 6), "wide": (64, 3), "deep": (36, 11)}
_PAD_ALIAS = {"zero": "zeros", "zeros": "zeros", "replicate": "replicate", "reflect": "reflect"}


_NUM = re.compile(r"^([cb])(\d{1,3})$")


def arch_part(variant: str) -> str:
    """Drop the label after '+': 'zero-c56+gan' -> 'zero-c56'."""
    return variant.split("+")[0]


def parse_variant_full(variant: str) -> tuple[str, int, int]:
    """Returns (padding mode, channels, blocks)."""
    pad, (ch, nb) = "zeros", SHAPES["ref"]
    for p in arch_part(variant).split("-"):
        m = _NUM.match(p)
        if p in _PAD_ALIAS:
            pad = _PAD_ALIAS[p]
        elif p in SHAPES:
            ch, nb = SHAPES[p]
        elif m:
            if m.group(1) == "c":
                ch = int(m.group(2))
            else:
                nb = int(m.group(2))
        else:
            raise ValueError(f"cannot parse '{p}' in variant '{variant}'")
    assert pad in PADDING_MODES
    if ch < 4 or nb < 2:
        raise ValueError(f"variant '{variant}': channels must be at least 4, blocks at least 2")
    return pad, ch, nb


def parse_variant(variant: str) -> tuple[str, str]:
    """'reflect-wide' -> ('reflect', 'wide'); 'zero' -> ('zeros', 'ref'). A shape that
    matches no name in SHAPES gives 'custom'."""
    pad, ch, nb = parse_variant_full(variant)
    shape = next((k for k, v in SHAPES.items() if v == (ch, nb)), "custom")
    return pad, shape


def is_published_shape(variant: str) -> bool:
    """True if the variant has exactly the architecture of the published weights (zero padding, 48 channels, 6 blocks)."""
    return parse_variant_full(variant) == ("zeros", *SHAPES["ref"])


def has_published_channels(variant: str) -> bool:
    """True if the channel and block counts match the published weights (the padding mode has no parameters, so it need not match)."""
    return parse_variant_full(variant)[1:] == SHAPES["ref"]


def build_span_variant(variant: str = "zero", scale: int = 4, deploy: bool = False, img_range: float = 1.0) -> SPAN:
    """``img_range`` differs from 1 only when published weights trained on another range are about to be loaded; when loading
    a checkpoint of this project the value range comes from the checkpoint."""
    pad, ch, nb = parse_variant_full(variant)
    return SPAN(feature_channels=ch, n_blocks=nb, upscale=scale, padding_mode=pad, deploy=deploy, img_range=img_range)


def all_variants() -> list[str]:
    """The five variants of T6 (iv): the reference backbone, two other padding modes, two other shapes."""
    return ["zero", "replicate", "reflect", "zero-wide", "zero-deep"]
