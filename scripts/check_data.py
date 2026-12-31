#!/usr/bin/env python3
"""Check that the datasets are in place and have the expected layout (see docs/DATA_AND_OUTPUTS.md).

  python scripts/check_data.py                 # default layout under data/raw
  python scripts/check_data.py --root /data    # if the data are elsewhere

Reads file names and image headers only; changes nothing. AMI is required; the other
sets are needed only when the corresponding step is run.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from earsr.data import ami  # noqa: E402
from earsr.landmarks.pts import find_pairs  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
# (subfolder, required?, what it is used for)
LAYOUT = [("AMI", True, "main benchmark; every stage"),
          ("DIV2K_train_HR", False, "pre-training (T6 iv)"),
          ("DIV2K_valid_HR", False, "pre-training validation; context and interaction tests (T6 v)"),
          ("EarVN1.0", False, "N2: degradation estimation, classifier, extra images, in-the-wild test"),
          ("awex", False, "in-the-wild cross-dataset test"),
          ("landmarks", False, "N1 and landmark error (optional)")]


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in EXTS)


def check_ami(d: Path) -> tuple[bool, str]:
    items = ami.scan_ami(d)
    rep = ami.check_ami(items)
    if rep["n_images"] != 700 or rep["n_subjects"] != 100 or rep["incomplete_subjects"] or rep["duplicate_keys"]:
        return False, f"700 files NNN_<view>_ear.jpg of 100 subjects are needed; found {rep['n_images']} images, {rep['n_subjects']} subjects"
    sizes = Counter()
    for it in items[::25]:
        with Image.open(it.path) as im:
            sizes[im.size] += 1
    if set(sizes) != {(492, 702)}:
        return False, f"images must be 492×702 (width × height); found {dict(sizes)}"
    other = len(_images(d)) - 700
    return True, "700 images, 100 subjects, 492×702" + (f" ({other} other image files ignored)" if other else "")


def check_subject_tree(d: Path, min_subjects: int) -> tuple[bool, str]:
    imgs = _images(d)
    if not imgs:
        return False, "no images"
    loose = [p for p in imgs if p.parent == d]
    subj = Counter(p.parent.name for p in imgs if p.parent != d)
    if loose and not subj:
        return False, "images are directly in the root folder; the layout <root>/<subject>/<image> is needed"
    depth = Counter(len(p.relative_to(d).parts) for p in imgs)
    msg = f"{len(imgs)} images, {len(subj)} subject folders"
    if len(depth) > 1 or 2 not in depth:
        msg += f"; NOTE: uneven folder depth {dict(depth)} (the subject id is taken from the folder holding the image)"
    if len(subj) < min_subjects:
        return False, msg + f"; fewer than {min_subjects} subjects, check the layout"
    return True, msg


def check_flat(d: Path, min_images: int) -> tuple[bool, str]:
    n = len(_images(d))
    return n >= min_images, f"{n} images" + ("" if n >= min_images else f" (at least {min_images} expected)")


def check_landmarks(d: Path) -> tuple[bool, str]:
    pairs = find_pairs(d)
    return bool(pairs), f"{len(pairs)} image and .pts pairs with the same name"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw")
    for name, _, _ in LAYOUT:
        ap.add_argument(f"--{name.lower().replace('_', '-').replace('.', '')}", default=None,
                        help=f"separate path for {name} (default <root>/{name})")
    a = ap.parse_args(argv)
    checks = {"AMI": check_ami, "DIV2K_train_HR": lambda d: check_flat(d, 800),
              "DIV2K_valid_HR": lambda d: check_flat(d, 100), "EarVN1.0": lambda d: check_subject_tree(d, 100),
              "awex": lambda d: check_subject_tree(d, 100), "landmarks": check_landmarks}
    bad = 0
    for name, required, use in LAYOUT:
        d = Path(getattr(a, name.lower().replace(".", "")) or Path(a.root) / name)
        if not d.is_dir():
            status, msg = ("MISSING" if required else "absent"), "folder not found"
            bad += required
        else:
            ok, msg = checks[name](d)
            status = "OK" if ok else "BAD"
            bad += (not ok) and required
        print(f"[{status:7s}] {name:15s} {d}\n            {msg}\n            used for: {use}")
    w = Path("weights")
    n = len(list(w.glob("*.pth"))) if w.is_dir() else 0
    print(f"[{'OK' if n >= 24 else 'MISSING':7s}] weights         {w}  ({n}/24 .pth files; run bash scripts/get_weights.sh)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
