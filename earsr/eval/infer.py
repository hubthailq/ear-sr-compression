"""Run a model on a stored set of LR images and record per-image metrics.

No averaging here. All statistics are in ``earsr.stats``.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data.ami import read_manifest
from ..data.resize import imresize
from ..data.splits import fold_of_subject, load_folds
from ..device import GpuFirst, full_precision
from ..io import imread_rgb, imwrite_rgb, to_tensor, to_uint8
from .metrics import PerceptualMetrics, fr_metrics

BASELINES = ("bicubic", "bicubic_sharp")
FIELDS_HEAD = ["model", "dataset", "subject", "view", "key", "fold", "scale", "tier", "degrade"]


def unsharp(img: np.ndarray, sigma: float = 1.0, amount: float = 0.5) -> np.ndarray:
    """A simple sharpening filter (unsharp mask), for the 'bicubic + sharpening' baseline."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(np.round(img.astype(np.float64) * (1 + amount) - blur.astype(np.float64) * amount),
                   0, 255).astype(np.uint8)


def make_predictor(model_name: str, scale: int, device: str = "cpu"):
    """Returns a function ``lr uint8 -> sr uint8`` for a model or an interpolation baseline."""
    if model_name == "bicubic":
        return lambda lr: imresize(lr, float(scale))
    if model_name == "bicubic_sharp":
        return lambda lr: unsharp(imresize(lr, float(scale)))
    from ..models import registry

    if model_name in registry.CHAINS:
        # Restore first, then upscale. The intermediate image is rounded to 8 bits, like a restored image that has been saved.
        pre_name, post_name = registry.CHAINS[model_name]
        post = make_predictor(post_name, scale, device)
        pre = GpuFirst(lambda dev: registry.build_restorer(pre_name).to(dev), device, name=pre_name).warm()

        @torch.no_grad()
        def chained(lr: np.ndarray) -> np.ndarray:
            with full_precision():
                clean = pre.run(lambda model, dev: to_uint8(model(to_tensor(lr).to(dev))))
            return post(clean)

        chained.runner = pre
        return chained
    if model_name in registry.SPECS and registry.SPECS[model_name].scale != scale:
        raise ValueError(f"{model_name} is a ×{registry.SPECS[model_name].scale} model, not ×{scale}")
    # Prefer ``device``; if it runs out of memory, that image runs on the CPU and the GPU is retried later (earsr/device.py).
    runner = GpuFirst(lambda dev: registry.build_model(model_name).to(dev), device, name=model_name).warm()

    @torch.no_grad()
    def predict(lr: np.ndarray) -> np.ndarray:
        with full_precision():
            return runner.run(lambda model, dev: to_uint8(model(to_tensor(lr).to(dev))))

    predict.runner = runner
    return predict


def evaluate_on_bench(model_name: str, bench_root: str | Path, tier: int, scale: int, kind: str,
                      folds_path: str | Path | None, out_csv: str | Path, device: str = "cpu",
                      perceptual: PerceptualMetrics | None = None, predictor=None,
                      save_sr_dir: str | Path | None = None, limit: int | None = None,
                      extra_metrics=None, subjects: set | None = None,
                      boxes: dict | None = None) -> Path:
    """Write ``out_csv``, one row per test image. Returns the path.

    Used for every benchmark with a ``manifest.csv`` (AMI, EarVN1.0, AWEx).
    ``folds_path``: AMI fold file; None for a set without folds (column fold = 0).
    ``predictor``: a supplied lr->sr function (for self-trained models); if None it is
    built from the model registry by ``model_name``.
    ``extra_metrics``: list of functions ``f(sr, hr, row) -> dict`` (landmarks, ridges, ...).
    ``subjects``: score only the images of these subjects (e.g. the test subjects of one fold).
    ``boxes``: dict image key -> ear bounding box (top, left, bottom, right) as fractions
    of the image (``load_boxes``); if given, adds the column ``psnr_y_box``.
    """
    bench_root = Path(bench_root)
    fold_of = fold_of_subject(load_folds(folds_path)) if folds_path else {}
    rows = [r for r in read_manifest(bench_root / "manifest.csv") if r["tier"] == tier]
    if subjects is not None:
        rows = [r for r in rows if r["subject"] in subjects]
    if not rows:
        raise RuntimeError(f"no image of tier {tier} in {bench_root}")
    lr_dir = bench_root / "lr" / f"hr{tier}_x{scale}_{kind}"
    if not lr_dir.is_dir():
        raise FileNotFoundError(f"LR images not generated: {lr_dir} (call build_lr_set first)")
    predict = predictor or make_predictor(model_name, scale, device)
    runner = getattr(predict, "runner", None)
    if limit:
        rows = rows[:limit]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for r in rows:
        key = f"{r['subject']}_{r['view']}"
        hr = imread_rgb(bench_root / r["file"])
        lr = imread_rgb(lr_dir / f"{key}.png")
        t0 = time.perf_counter()
        with full_precision():   # also for a supplied predictor (e.g. test scoring at the end of train.py)
            sr = predict(lr)
        dt = (time.perf_counter() - t0) * 1000.0
        if sr.shape != hr.shape:
            raise RuntimeError(f"{model_name} {key}: output {sr.shape}, ground truth {hr.shape}")
        box = None
        if boxes is not None and key in boxes:
            t, l, b, rr = boxes[key]
            hh, ww = hr.shape[:2]
            box = (max(0, int(np.floor(t * hh))), max(0, int(np.floor(l * ww))),
                   min(hh, int(np.ceil(b * hh))), min(ww, int(np.ceil(rr * ww))))
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                box = None
        m = fr_metrics(sr, hr, scale, perceptual=perceptual, box=box)
        with full_precision():
            for f in (extra_metrics or []):
                m.update(f(sr, hr, r))
        if save_sr_dir is not None:
            imwrite_rgb(Path(save_sr_dir) / f"{key}.png", sr)
        row = {"model": model_name, "dataset": r.get("dataset", "ami"), "subject": r["subject"],
               "view": r["view"], "key": key, "fold": fold_of.get(r["subject"], 0), "scale": scale,
               "tier": tier, "degrade": kind}
        row.update({k: (v if isinstance(v, (int, np.integer)) else round(v, 6) if np.isfinite(v) else v)
                    for k, v in m.items()})
        row["host_ms"] = round(dt, 3)
        # device that ran this image (differs from ``device`` when the GPU was out of memory); host_ms is comparable only within one device
        if runner is not None:
            row["device"] = runner.last_device or str(device)
        else:  # interpolation baselines run on the CPU; a supplied predictor runs on the device given by the caller
            row["device"] = "cpu" if predictor is None else str(device)
        out_rows.append(row)
    if len({r["key"] for r in out_rows}) != len(out_rows):
        raise RuntimeError("duplicate image key in the results")
    for k in (perceptual.available if perceptual is not None else []):
        n_nan = sum(1 for r in out_rows if not (isinstance(r.get(k), (int, float)) and np.isfinite(r[k])))
        if n_nan:
            print(f"WARNING: {model_name} hr{tier} {kind}: column {k} empty for {n_nan}/{len(out_rows)} images "
                  f"(the metric raised an error)", flush=True)
    if runner is not None and runner.fallbacks:
        n_cpu = sum(r["device"] == "cpu" for r in out_rows)
        print(f"[device] {model_name}: {n_cpu}/{len(out_rows)} images ran on the CPU because {runner.primary} was out of memory "
              f"({runner.fallbacks} switches)", flush=True)
    fields = []
    for r in out_rows:
        fields += [k for k in r if k not in fields]
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(out_rows)
    return out_csv


def load_boxes(path: str | Path) -> dict:
    """Read a bounding box file (columns key, top, left, bottom, right as fractions of the image)."""
    with open(path, newline="") as f:
        return {r["key"]: (float(r["top"]), float(r["left"]), float(r["bottom"]), float(r["right"]))
                for r in csv.DictReader(f)}


# old name, kept so that older calling code still works
evaluate_on_ami = evaluate_on_bench
