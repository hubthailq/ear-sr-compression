#!/usr/bin/env python3
"""JPEG level of every real small ear image of EarVN1.0 (short side 24-48 px), read from the quantisation table of the file.

Reads file headers only, without decoding; not used to train or to choose anything. Used to describe the distribution of JPEG
levels of the whole set (the 16 "fit" subjects are used only to fit the training degradation).

  python scripts/jpeg_quality_survey.py --root data/raw/EarVN1.0 --out results/jpeg_quality_earvn.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earsr.data import wild  # noqa: E402
from earsr.degrade.fit_estimated import jpeg_quality_from_file  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/EarVN1.0")
    ap.add_argument("--roles", default="splits/earvn_roles.json")
    ap.add_argument("--out", default="results/jpeg_quality_earvn.csv")
    ap.add_argument("--small", type=int, nargs=2, default=[24, 48])
    a = ap.parse_args(argv)
    files = sorted(p for p in Path(a.root).rglob("*") if p.suffix.lower() in wild.EXTS)
    roles, _ = wild.load_or_make_roles(sorted({p.parent.name for p in files}), a.roles)
    n = Counter()
    for p in files:
        with Image.open(p) as im:
            short = min(im.size)
        if a.small[0] <= short <= a.small[1]:
            q = jpeg_quality_from_file(p)
            n[(p.parent.name.split(".")[0], roles.get(p.parent.name, ""), -1 if q is None else q)] += 1
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "role", "jpeg_q", "images"])
        w.writerows([*k, v] for k, v in sorted(n.items()))
    print(f"{a.out}: {sum(n.values())} small images of {len({k[0] for k in n})} subjects, from {len(files)} images")


if __name__ == "__main__":
    main()
