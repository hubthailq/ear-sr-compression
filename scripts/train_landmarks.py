#!/usr/bin/env python3
"""Train ear landmark detectors on a set of images with ``.pts`` files (e.g. the 55-landmark
set of Imperial College; check the terms of use first).

Two detectors with different architectures and data parts (A generates labels for N1, B is used for measurement):
  python scripts/train_landmarks.py --data /path/landmarks --arch heatmap --part a --out weights/lm_A_heatmap.pt
  python scripts/train_landmarks.py --data /path/landmarks --arch regress --part b --out weights/lm_B_regress.pt
Without N1 one detector is enough:  --part all

``--preview N`` draws the landmarks on the first N images to check the coordinate convention of the .pts files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import torch  # noqa: E402

from earsr.io import imread_rgb  # noqa: E402
from earsr.landmarks.data import split_items  # noqa: E402
from earsr.landmarks.pts import find_pairs, read_pts  # noqa: E402
from earsr.landmarks.train import train_detector  # noqa: E402


def main(argv=None) -> dict | None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="folders holding images and .pts files of the same name")
    ap.add_argument("--arch", default="heatmap", choices=["heatmap", "regress"])
    ap.add_argument("--part", default="all", choices=["a", "b", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--zero-based", action="store_true", help=".pts coordinates start at 0 (default: 1)")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--preview", type=int, default=0)
    a = ap.parse_args(argv)
    pairs = [pq for d in a.data for pq in find_pairs(d)]
    if not pairs:
        raise SystemExit("no image and .pts pair found")
    items = [(img, read_pts(pts, one_based=not a.zero_based)) for img, pts in pairs]
    n_pts = {len(q) for _, q in items}
    if len(n_pts) != 1:
        raise SystemExit(f"inconsistent number of landmarks: {sorted(n_pts)}")
    print(f"{len(items)} images, {n_pts.pop()} landmarks each")
    if a.preview:
        out = Path(a.out).with_suffix("") .parent / "lm_preview"
        out.mkdir(parents=True, exist_ok=True)
        for img, pts in items[: a.preview]:
            im = imread_rgb(img)[:, :, ::-1].copy()
            for i, (x, y) in enumerate(pts):
                cv2.circle(im, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1)
            cv2.imwrite(str(out / (Path(img).stem + ".jpg")), im)
        print(f"drew {a.preview} images into {out}; check them by eye, then run again without --preview")
        return None
    tr, va = split_items(items, a.part)
    print(f"part '{a.part}': {len(tr)} training images, {len(va)} validation images")
    res = train_detector(tr, va, a.out, a.arch, a.width, iters=a.iters, batch_size=a.batch_size, lr=a.lr,
                         val_every=a.val_every, workers=a.workers, device=a.device, seed=a.seed,
                         extra={"part": a.part, "data": a.data})
    print({k: v for k, v in res.items() if k != "history"})
    return res


if __name__ == "__main__":
    main()
