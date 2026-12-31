"""Group the runs of block n2 into "arms": same backbone and training degradation, different folds."""
from __future__ import annotations

import re

RUN = re.compile(r"^(?:N2|REV)_(?P<bb>[a-z0-9]+)-zero\+(?P<tag>[a-z]+)(?:\+s(?P<seed>\d+))?_pub_rand_x4_hrall_"
                 r"(?P<kind>[a-z0-9]+)_f(?P<fold>\d)$")
AMI_ONLY = " [AMI only]"
PUBLISHED = " (published)"


def arm_of(model: str) -> tuple[str, int]:
    """Run name or model name -> (arm, fold). Models with published weights and interpolation baselines have fold 0.

    ``N2_span-zero+xearvn_pub_rand_x4_hrall_est_f3`` -> (``span/est``, 3); the label ``+pa`` (AMI only) adds a suffix.
    Supplementary runs carry the prefix ``REV_`` and are grouped the same way (``rrdb/est``).
    """
    g = RUN.match(model)
    if not g:
        return (model if model in ("bicubic", "bicubic_sharp", "direct", "ref_large") else model + PUBLISHED), 0
    seed = f" [seed {g['seed']}]" if g["seed"] else ""   # extra-seed runs: separate arm
    return f"{g['bb']}/{g['kind']}" + ("" if g["tag"] == "xearvn" else AMI_ONLY) + seed, int(g["fold"])
