#!/usr/bin/env python3
"""P1 and P2: build the AMI benchmark and the test LR images.

  python scripts/build_benchmark.py --ami-raw /path/AMI --out data/bench/ami

Creates ground-truth images with short sides 96, 144, 192 and 244 px, checks that the existing fold file
(splits/ami_5fold.json) matches the images, then generates the test LR images for ×4 and ×2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from earsr.data.ami import MAIN_TIERS, TIERS, build_ami_benchmark, check_ami, scan_ami  # noqa: E402
from earsr.data.build_lr import build_lr_set  # noqa: E402
from earsr.data.splits import load_folds, make_folds, save_folds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami-raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="splits/ami_5fold.json")
    ap.add_argument("--kinds", nargs="+", default=["bic", "bicjpeg75"])
    ap.add_argument("--scales", type=int, nargs="+", default=[4, 2])
    a = ap.parse_args()
    items = scan_ami(a.ami_raw)
    print("dataset check:", check_ami(items))
    man = build_ami_benchmark(a.ami_raw, a.out, TIERS)
    print("written", man)
    subjects = sorted({i.subject for i in items})
    fp = Path(a.folds)
    if fp.exists():
        d = load_folds(fp)
        fold_subj = sorted({s for f in d["folds"].values() for part in f.values() for s in part})
        if fold_subj != subjects:
            raise SystemExit("the fold file does not match the subject list of the dataset; folds are not regenerated automatically. "
                             "Check the data, or delete the fold file if you really want new folds.")
        print(f"fold file matches the dataset (sha1 {d['sha1'][:12]})")
    else:
        d = make_folds(subjects)
        save_folds(d, fp)
        print(f"new fold file created: {fp} (sha1 {d['sha1'][:12]}). Commit this file.")
    for t in MAIN_TIERS:
        for s in a.scales:
            for k in a.kinds:
                print("LR:", build_lr_set(a.out, t, s, k))


if __name__ == "__main__":
    main()
