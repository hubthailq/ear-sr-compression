#!/usr/bin/env python3
"""N2: estimate the degradation parameters from real ear images, once, before any training.

  python scripts/fit_degradation.py --root /path/EarVN1.0_raw --roles splits/earvn_roles.json \
      --out configs/degrade_estimated.json

Uses only images of subjects with role 'fit'. If there is no role file, the script creates
it (splitting subjects into train, test, fit, clf, viewer) and writes it so that it can be committed.
The script does not need torch; it runs on a machine with only numpy, OpenCV and Pillow.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from earsr.data import wild  # noqa: E402
from earsr.degrade.fit_estimated import fit, save_fit  # noqa: E402

ROLE_FRACTIONS = wild.ROLE_FRACTIONS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="root folder, laid out as root/<subject>/<image>")
    ap.add_argument("--roles", default="splits/earvn_roles.json")
    ap.add_argument("--out", default="configs/degrade_estimated.json")
    ap.add_argument("--small", type=int, nargs=2, default=[24, 48], help="short-side range of the real small images")
    ap.add_argument("--scale", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.root)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in wild.EXTS)
    subjects = sorted({p.parent.name for p in files})
    roles, made = wild.load_or_make_roles(subjects, a.roles)
    if made:
        print(f"created {a.roles}: commit this file")
    fit_files = [p for p in files if roles.get(p.parent.name) == "fit"]
    small, large = [], []
    for p in fit_files:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        s = min(img.shape[:2])
        if a.small[0] <= s <= a.small[1]:
            small.append(p)
        elif s >= a.small[1] * a.scale:
            large.append(p)
    print(f"group 'fit': {len(fit_files)} images; real small images {len(small)}; large images {len(large)}")
    res = fit(small, large, scale=a.scale, target_short=tuple(a.small))
    save_fit(res, a.out, Path(a.out).with_suffix(".diagnostics.json"))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
