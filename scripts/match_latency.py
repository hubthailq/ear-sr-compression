#!/usr/bin/env python3
"""Find the channel count of the SPAN backbone that gives a target latency (within 10%).

Used for two things:
1. "Baseline widened to the latency of the proposed model":
     python scripts/match_latency.py --target-variant replicate-deep --base zero
   -> prints the ``zero-cNN`` variant with the closest latency.
2. Adjust the "wide" and "deep" shapes to the latency of the reference backbone (N5b):
     python scripts/match_latency.py --target-variant zero --base zero-b3     # shallow, wide
     python scripts/match_latency.py --target-variant zero --base zero-b11    # deep, narrow

The measurements are on the current machine. After choosing, export the variant
(``export_for_device.py --variants ...``) and confirm on the device.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from earsr.deploy.latency import measure_latency  # noqa: E402
from earsr.eval.complexity import count_params  # noqa: E402
from earsr.models.variants import arch_part, build_span_variant, parse_variant_full  # noqa: E402

INPUT_HW = {4: (68, 48), 2: (136, 96)}


def latency_of(variant: str, scale: int, device: str, warmup: int, runs: int, half: bool) -> float:
    m = build_span_variant(variant, scale=scale).eval().switch_to_deploy()
    return measure_latency(m, INPUT_HW[scale], device, warmup, runs, half)["median_ms"]


def with_channels(base: str, c: int) -> str:
    parts = [p for p in arch_part(base).split("-") if not (p[0] == "c" and p[1:].isdigit()) and p not in ("wide", "deep")]
    _, _, nb = parse_variant_full(base)
    if not any(p[0] == "b" and p[1:].isdigit() for p in parts) and nb != 6:
        parts.append(f"b{nb}")
    return "-".join(parts + [f"c{c}"])


def search(target_ms: float, base: str, measure, c_min: int = 16, c_max: int = 128, step: int = 2,
           tol: float = 0.10) -> dict:
    """Binary search on the channel count (latency grows with channels). ``measure(variant) -> ms``."""
    lo, hi = c_min // step, c_max // step
    tried = {}
    while lo <= hi:
        mid = (lo + hi) // 2
        c = mid * step
        tried[c] = measure(with_channels(base, c))
        if tried[c] < target_ms:
            lo = mid + 1
        else:
            hi = mid - 1
    best = min(tried, key=lambda c: abs(tried[c] - target_ms))
    rel = (tried[best] - target_ms) / target_ms
    return {"variant": with_channels(base, best), "channels": best, "ms": tried[best], "target_ms": target_ms,
            "rel_diff": rel, "within_tol": abs(rel) <= tol, "tried": dict(sorted(tried.items()))}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--target-variant", help="variant whose latency is to be matched")
    g.add_argument("--target-ms", type=float)
    ap.add_argument("--base", default="zero", help="variant whose channel count is changed (padding and block count kept)")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    meas = lambda v: latency_of(v, a.scale, a.device, a.warmup, a.runs, a.half)
    target = a.target_ms if a.target_ms else meas(a.target_variant)
    print(f"target latency: {target:.3f} ms" + (f" ({a.target_variant})" if a.target_variant else ""))
    r = search(target, a.base, meas)
    for c, ms in r["tried"].items():
        print(f"  {with_channels(a.base, c):22s} {ms:8.3f} ms")
    p = count_params(build_span_variant(r["variant"], a.scale).eval().switch_to_deploy())
    print(f"chosen {r['variant']}: {r['ms']:.3f} ms, difference {r['rel_diff']:+.1%}, {p / 1e3:.0f} thousand parameters"
          + ("" if r["within_tol"] else "  (NOT within 10%: try --base with another block count)"))
    return r


if __name__ == "__main__":
    main()
