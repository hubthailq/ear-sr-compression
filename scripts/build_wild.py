#!/usr/bin/env python3
"""Build a benchmark from in-the-wild ear images (EarVN1.0, AWEx): filter, create ground truth, write the manifest.

EarVN1.0, held-out test group, safety margin 2:
  python scripts/build_wild.py --root /path/EarVN1.0 --name earvn --out data/bench/earvn \
      --tiers 96 --safety 2.0 --roles splits/earvn_roles.json --role test
AWEx (never used for training, so no roles are needed), two margins:
  python scripts/build_wild.py --root /path/awex --name awex --out data/bench/awex_s20 --tiers 96 144 --safety 2.0
  python scripts/build_wild.py --root /path/awex --name awex --out data/bench/awex_s15 --tiers 96 144 --safety 1.5

Downscaled natural images for the context test and the interaction test outside ear images (T6 v):
  python scripts/build_wild.py --root /path/DIV2K_valid_HR --name div2k --out data/bench/div2k \
      --tiers 144 576 --safety 2.0 --subject-per-image

The folder layout must be ``root/<subject>/<image>`` (unless --subject-per-image is used). Then score with
``scripts/evaluate.py --bench ... --folds none``.

Rejected images are recorded with the reason in ``<out>/dropped_hr<tier>.csv``. On the first run the script
scans the whole set (reads every image) and saves the result to ``<out>/scan.csv`` so that it is not scanned again.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from earsr.data import wild  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", required=True, help="dataset name written into the manifest (earvn, awex)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", type=int, nargs="+", default=[96])
    ap.add_argument("--safety", type=float, default=2.0, help="the original must be downscaled at least this many times")
    ap.add_argument("--roles", default=None, help="subject role file (created if missing)")
    ap.add_argument("--role", default="test")
    ap.add_argument("--subject-per-image", action="store_true",
                    help="treat every image as a 'subject' (for natural image sets such as DIV2K, to bootstrap over images)")
    ap.add_argument("--max-per-subject", type=int, default=0, help="limit on images per subject (0: no limit)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    scan_csv = out / "scan.csv"
    if scan_csv.exists():
        rows = wild.load_scan(scan_csv)
        print(f"reusing {scan_csv} ({len(rows)} images)")
    else:
        rows = wild.scan(a.root)
        if not rows:
            raise SystemExit(f"no image found under {a.root}")
        wild.save_scan(rows, scan_csv)
    if a.subject_per_image:
        for r in rows:
            r["subject"] = "".join(c if c.isalnum() else "-" for c in Path(r["path"]).stem)
    print(f"{len(rows)} images, {len({r['subject'] for r in rows})} subjects; unreadable: {sum(not r['ok'] for r in rows)}")
    if a.roles:
        roles, made = wild.load_or_make_roles(sorted({r["subject"] for r in rows}), a.roles)
        if made:
            print(f"created {a.roles}: commit this file")
        rows = [r for r in rows if roles.get(r["subject"]) == a.role]
        print(f"role '{a.role}': {len(rows)} images, {len({r['subject'] for r in rows})} subjects")
    report = {}
    for tier in a.tiers:
        keep, drop = wild.select(rows, tier, a.safety)
        if a.max_per_subject:
            seen, kept = Counter(), []
            for r in keep:
                seen[r["subject"]] += 1
                if seen[r["subject"]] <= a.max_per_subject:
                    kept.append(r)
                else:
                    drop.append({**r, "why": "over the per-subject image limit"})
            keep = kept
        with open(out / f"dropped_hr{tier}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "subject", "why"], extrasaction="ignore")
            w.writeheader()
            w.writerows(drop)
        why = Counter(" ".join(r["why"].split(" ")[:2]) for r in drop)
        if not keep:
            print(f"tier {tier}: NO image left (rejected {len(drop)}: {dict(why)})")
            report[tier] = 0
            continue
        wild.build_hr(a.root, keep, out, tier, a.name)
        report[tier] = len(keep)
        print(f"tier {tier}: kept {len(keep)} images of {len({r['subject'] for r in keep})} subjects; rejected {len(drop)} ({dict(why)})")
    return report


if __name__ == "__main__":
    main()
