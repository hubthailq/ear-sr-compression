"""Minimum detectable difference (MDE) for a paired comparison.

Used after T2 to adjust thresholds once before training: a threshold below the
MDE has to be raised.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np


def mde_paired(diff, clusters, n_subjects: int | None = None, alpha: float = 0.05, power: float = 0.8) -> dict:
    """``diff``: per-image paired difference of a representative pair of methods.

    Computes the standard deviation of the per-subject mean difference, then extrapolates the
    standard error to ``n_subjects`` subjects. MDE = (z_{1-α/2} + z_{power}) × SE.
    """
    diff, clusters = np.asarray(diff, float), np.asarray(clusters)
    ok = np.isfinite(diff)
    diff, clusters = diff[ok], clusters[ok]
    uniq = np.unique(clusters)
    per = np.array([diff[clusters == u].mean() for u in uniq])
    sd = float(per.std(ddof=1))
    n = int(n_subjects or len(uniq))
    se = sd / np.sqrt(n)
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return {"sd_between_subjects": sd, "n_subjects": n, "se": float(se), "mde": float(z * se),
            "alpha": alpha, "power": power}
