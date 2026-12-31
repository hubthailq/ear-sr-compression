"""Run id. Two different configurations never give the same id.

    {exp}_{backbone}-{variant}_{pretrain}_{protocol}_x{scale}_hr{tier}_{degrade}_f{fold}

variant : zero | replicate | reflect (padding), optionally with wide | deep, e.g. ``reflect-wide``
pretrain: pub (published weights) | ps{N} (shortened, N% of the steps) | pf (full) | none (from scratch)
protocol: native (cropped from originals) | fixed (HR at the exact size) | rand (random scale) | na (not trained)
tier    : short side of the ground truth at test time; ``all`` if one model serves every size
The seed equals the fold number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"^[A-Za-z0-9.+-]+$")
_PRETRAIN = re.compile(r"^(pub|pf|none|ps\d{1,3})$")
PROTOCOLS = ("native", "fixed", "rand", "na")


@dataclass(frozen=True)
class RunId:
    exp: str
    backbone: str
    variant: str
    pretrain: str
    protocol: str
    scale: int
    tier: str
    degrade: str
    fold: int

    def __post_init__(self):
        for name in ("exp", "backbone", "variant", "degrade"):
            v = getattr(self, name)
            if not _TOKEN.match(v) or "_" in v:
                raise ValueError(f"invalid {name}='{v}' (letters, digits, dot, plus and hyphen only; no underscore)")
        if "-" in self.backbone:
            raise ValueError("backbone must not contain a hyphen (the hyphen separates backbone from variant)")
        if not _PRETRAIN.match(self.pretrain):
            raise ValueError(f"invalid pretrain='{self.pretrain}'")
        if self.protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if not re.match(r"^(\d+|all)$", str(self.tier)):
            raise ValueError("tier must be a number or 'all'")
        if not 0 <= int(self.fold) <= 5:
            raise ValueError("fold from 1 to 5 (0 for runs without folds, e.g. pre-training)")

    def __str__(self) -> str:
        return (f"{self.exp}_{self.backbone}-{self.variant}_{self.pretrain}_{self.protocol}"
                f"_x{self.scale}_hr{self.tier}_{self.degrade}_f{self.fold}")

    @property
    def seed(self) -> int:
        return int(self.fold)

    @staticmethod
    def parse(s: str) -> "RunId":
        m = re.match(r"^([^_]+)_([^_]+?)-([^_]+)_([^_]+)_([^_]+)_x(\d+)_hr([^_]+)_([^_]+)_f(\d+)$", s)
        if not m:
            raise ValueError(f"cannot parse run id: {s}")
        e, b, v, p, pr, sc, t, d, f = m.groups()
        return RunId(e, b, v, p, pr, int(sc), t, d, int(f))
