"""In-the-wild ear images (EarVN1.0, AWEx): filtering, subject roles, ground-truth creation.

Uses only numpy and OpenCV (no torch), so that it runs wherever the raw data are.

Folder convention: ``root/<subject>/<image>``; the parent folder name is the subject id.

Filtering (every rejected image is recorded with the reason):
- cannot be read, or not 8-bit 3-channel;
- short side below ``tier × safety`` (safety margin: the image must be downscaled at
  least ``safety`` times to give a ground truth of size ``tier``);
- aspect ratio outside [ar_min, ar_max];
- exact duplicate (same pixel hash) or near duplicate within one subject (dHash).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .resize import center_crop_to_multiple, imresize

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
# subject roles in EarVN1.0: disjoint groups
ROLE_FRACTIONS = {"train": 0.45, "test": 0.25, "fit": 0.10, "clf": 0.10, "viewer": 0.10}


def _read(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, "cannot be read"
    if img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 4:
        # PNG with an alpha channel (the AWE and CVLE parts of AWEx). A fully opaque alpha channel is dropped;
        # a non-opaque one rejects the image, because compositing a background would add content.
        if int(img[:, :, 3].min()) < 255:
            return None, "4-channel image with transparent pixels (alpha < 255)"
        img = img[:, :, :3]
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        return None, f"not an 8-bit 3-channel image ({img.dtype}, {img.shape})"
    return np.ascontiguousarray(img[:, :, ::-1]), ""


def dhash(img: np.ndarray, size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def scan(root: str | Path) -> list[dict]:
    """List the images with their sizes; no filtering."""
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in EXTS:
            continue
        img, why = _read(p)
        row = {"path": str(p.relative_to(root)), "subject": p.parent.name, "ok": img is not None, "why": why}
        if img is not None:
            row.update(h=img.shape[0], w=img.shape[1], sha1=hashlib.sha1(img.tobytes()).hexdigest(), dhash=dhash(img))
        rows.append(row)
    return rows


def select(rows: list[dict], tier: int, safety: float = 2.0, ar_min: float = 0.4, ar_max: float = 2.5,
           near_dup_bits: int = 2) -> tuple[list[dict], list[dict]]:
    """Returns (kept, rejected). Each rejected row has the key ``why``."""
    keep, drop = [], []
    seen_sha: set = set()
    seen_hash: dict[str, list[int]] = {}
    for r in rows:
        if not r["ok"]:
            drop.append(r)
            continue
        h, w = r["h"], r["w"]
        why = ""
        if min(h, w) < tier * safety:
            why = f"short side {min(h, w)} < {tier}×{safety}"
        elif not ar_min <= h / w <= ar_max:
            why = f"aspect ratio {h / w:.2f}"
        elif r["sha1"] in seen_sha:
            why = "exact duplicate"
        elif any(bin(r["dhash"] ^ x).count("1") <= near_dup_bits for x in seen_hash.get(r["subject"], [])):
            why = "near duplicate within one subject"
        if why:
            drop.append({**r, "why": why})
        else:
            keep.append(r)
            seen_sha.add(r["sha1"])
            seen_hash.setdefault(r["subject"], []).append(r["dhash"])
    return keep, drop


def assign_roles(subjects: list[str], fractions: dict[str, float], seed: int = 20261005) -> dict[str, str]:
    """Split the subjects into disjoint role groups, e.g.
    {'train': .5, 'test': .2, 'fit': .1, 'clf': .1, 'viewer': .1}."""
    subjects = sorted(set(subjects))
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("the role fractions must sum to 1")
    rng = np.random.default_rng(seed)
    perm = [subjects[i] for i in rng.permutation(len(subjects))]
    out, start = {}, 0
    names = list(fractions)
    for i, n in enumerate(names):
        k = len(perm) - start if i == len(names) - 1 else int(round(fractions[n] * len(perm)))
        for s in perm[start:start + k]:
            out[s] = n
        start += k
    return out


def build_hr(root: str | Path, keep: list[dict], out_dir: str | Path, tier: int, name: str) -> Path:
    """Downscale the kept images to short side ``tier``, crop to a multiple of 4, save PNGs and the manifest."""
    root, out_dir = Path(root), Path(out_dir)
    (out_dir / f"hr{tier}").mkdir(parents=True, exist_ok=True)
    rows, used = [], set()
    for i, r in enumerate(keep):
        img, _ = _read(root / r["path"])
        h, w = img.shape[:2]
        out = (int(round(h * tier / w)), tier) if h >= w else (tier, int(round(w * tier / h)))
        hr = center_crop_to_multiple(imresize(img, out_size=out), 4)
        # "view" comes from the original file name, so that an image has the same key at every tier
        view = "".join(c if c.isalnum() else "-" for c in Path(r["path"]).stem) or f"{i:05d}"
        if (r["subject"], view) in used:
            view = f"{view}-{i:05d}"
        used.add((r["subject"], view))
        rel = f"hr{tier}/{r['subject']}_{view}.png"
        cv2.imwrite(str(out_dir / rel), hr[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        rows.append({"dataset": name, "subject": r["subject"], "view": view, "tier": tier, "file": rel,
                     "h": hr.shape[0], "w": hr.shape[1], "sha1": hashlib.sha1(hr.tobytes()).hexdigest(),
                     "src": r["path"], "src_h": h, "src_w": w})
    # one manifest.csv per dataset, in the same format as the AMI benchmark; tiers already present are kept
    man = out_dir / "manifest.csv"
    old = []
    if man.exists():
        with open(man, newline="") as f:
            old = [r for r in csv.DictReader(f) if int(r["tier"]) != tier]
    with open(man, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(old + rows)
    return man


def load_or_make_roles(subjects: list[str], path: str | Path, fractions: dict | None = None) -> tuple[dict, bool]:
    """Read the role file; create and write it if missing. Returns (roles, just_created)."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text()), False
    roles = assign_roles(subjects, fractions or ROLE_FRACTIONS)
    save_json(roles, path)
    return roles, True


def save_scan(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = ["path", "subject", "ok", "why", "h", "w", "sha1", "dhash"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def load_scan(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ok"] = r["ok"] == "True"
        if r["ok"]:
            r["h"], r["w"], r["dhash"] = int(r["h"]), int(r["w"]), int(r["dhash"])
    return rows


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
