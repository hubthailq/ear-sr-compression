#!/usr/bin/env python3
"""Evaluate models on a benchmark with a ``manifest.csv`` (AMI, EarVN1.0, AWEx):
registry models (published weights), interpolation baselines and self-trained models.

T2 (no training):
  python scripts/evaluate.py --bench data/bench/ami --out results/t2 --tiers 96 144 192 --kinds bic bicjpeg75

Self-trained models (run folders of train.py), on an in-the-wild set:
  python scripts/evaluate.py --bench data/bench/earvn --folds none --tiers 96 --kinds bic est \
      --degrade-params configs/degrade_estimated.json --models bicubic --runs runs/S2_... runs/S2_...

Extra metrics: --ridge (false and missed ridges); --landmark-ckpt (landmark error and noise floor);
--boxes (PSNR inside the ear bounding box); --nr (no-reference metrics, size 244).

Each (model, size, degradation type) gives one CSV file of per-image metrics. Rerunning
skips existing files (use --overwrite to recompute).

Note: a model trained on one AMI fold may only be scored on the test subjects
of that fold. On the AMI benchmark the script enforces this (it reads the fold from the
run configuration) unless --all-subjects is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from earsr.data.build_lr import build_lr_set  # noqa: E402
from earsr.data.splits import load_folds  # noqa: E402
from earsr.degrade.pipelines import DegradeParams, needs_params  # noqa: E402
from earsr.device import describe_device  # noqa: E402
from earsr.eval.infer import BASELINES, evaluate_on_bench, load_boxes  # noqa: E402
from earsr.eval.metrics import PerceptualMetrics  # noqa: E402
from earsr.models.registry import SPECS, list_models  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="benchmark folder (with manifest.csv)")
    ap.add_argument("--folds", default="splits/ami_5fold.json", help="'none' for sets without folds (EarVN1.0, AWEx)")
    ap.add_argument("--degrade-params", default=None, help="parameter file for kind 'est' (configs/degrade_estimated.json)")
    ap.add_argument("--out", default="results/t2")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--tiers", type=int, nargs="+", default=[96, 144, 192])
    ap.add_argument("--kinds", nargs="+", default=["bic", "bicjpeg75"])
    ap.add_argument("--models", nargs="*", default=None,
                    help="default: every model with weights at this scale (empty list if --runs is given)")
    ap.add_argument("--groups", nargs="*", default=None, help="run only these groups (light mid upper perceptual)")
    ap.add_argument("--runs", nargs="*", default=[], help="run folders of train.py or pretrain.py")
    ap.add_argument("--ckpt", default="best", help="checkpoint name in ckpt/ of the run (best, step123, ...)")
    ap.add_argument("--gate-bias", type=float, default=None, help="operating point for N3 models")
    ap.add_argument("--all-subjects", action="store_true", help="score self-trained models on all AMI subjects")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-perceptual", action="store_true", help="skip LPIPS and DISTS")
    ap.add_argument("--require-perceptual", action="store_true",
                    help="exit at once if a perceptual metric cannot be loaded (default: print the reason and run without that column)")
    ap.add_argument("--more-metrics", action="store_true",
                    help="add ST-LPIPS, TOPIQ-FR, FSIM, VIF, PieAPP through pyiqa (slower; downloads weights the first time)")
    ap.add_argument("--nr", action="store_true", help="no-reference metrics and the NTIRE perceptual score (size 244)")
    ap.add_argument("--ridge", action="store_true", help="table of false and missed ridges")
    ap.add_argument("--landmark-ckpt", default=None, help="landmark detector used for MEASUREMENT (different from the N1 label generator)")
    ap.add_argument("--boxes", default=None, help="ear bounding box file (scripts/landmark_tools.py boxes)")
    ap.add_argument("--save-sr", default=None, help="save SR images into this folder (for the viewer study)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N images (quick try)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.no_perceptual and a.require_perceptual:
        ap.error("--no-perceptual and --require-perceptual cannot be used together")

    if a.models is not None:
        models = list(a.models)
    else:
        models = [] if a.runs else list(BASELINES) + list_models(a.scale, available_only=True)
    if a.groups:
        models = [m for m in models if m in BASELINES or SPECS[m].group in a.groups]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(describe_device(a.device) + ". All scoring runs in full FP32 (TF32 off)", flush=True)
    perc = None
    if not a.no_perceptual:
        from earsr.eval.metrics import PYIQA_FR

        perc = PerceptualMetrics(a.device, want=("lpips",) + (PYIQA_FR if a.more_metrics else ("dists",)))
        print(f"perceptual metrics available: {perc.available}; unavailable: {perc.reason}")
        if a.require_perceptual and perc.reason:
            raise SystemExit("STOP (--require-perceptual): could not load " + "; ".join(
                f"{k} ({v})" for k, v in perc.reason.items()) + ". Install lpips and pyiqa and let the machine download the weights the "
                "first time; or drop this flag to run without those columns.")
        with open(out_dir / "perceptual_info.txt", "w") as f:
            f.write(f"available: {perc.info}\nunavailable: {perc.reason}\n")
        if not perc.available:
            perc = None

    folds = None if a.folds.lower() == "none" else a.folds
    params = DegradeParams.load(a.degrade_params) if a.degrade_params else None
    extra = []
    if a.nr:
        from earsr.eval.metrics_nr import NoReferenceMetrics, add_ntire_score

        nr = NoReferenceMetrics(a.device)
        print(f"no-reference metrics available: {nr.available}; unavailable: {nr.reason}")
        extra.append(lambda sr, hr, row: nr(sr))
    if a.ridge:
        from earsr.eval.ridge import ridge_check

        extra.append(lambda sr, hr, row: ridge_check(sr, hr))
    if a.landmark_ckpt:
        from earsr.landmarks.metric import LandmarkScorer

        extra.append(LandmarkScorer(a.landmark_ckpt, a.device).metric_fn())
    boxes = load_boxes(a.boxes) if a.boxes else None

    # (name, predictor or None, set of subjects to score or None)
    jobs = [(m, None, None) for m in models]
    for rd in a.runs:
        from earsr.train.finetune import predictor_from_run

        pred = predictor_from_run(rd, a.device, a.ckpt, gate_bias=a.gate_bias)
        if pred.scale != a.scale:
            raise SystemExit(f"{rd}: a ×{pred.scale} model while scoring ×{a.scale}")
        cfg = json.loads((Path(rd) / "config.json").read_text())
        fold = cfg.get("extra", {}).get("fold")
        subjects = None
        if folds and fold and not a.all_subjects:
            subjects = set(load_folds(folds)["folds"][str(fold)]["test"])
        name = pred.run_id + ("" if a.ckpt == "best" else f"@{a.ckpt}") + \
            ("" if a.gate_bias is None else f"@b{a.gate_bias:g}")
        jobs.append((name, pred, subjects))
    if not jobs:
        raise SystemExit("there is no model to score")

    for tier in a.tiers:
        for kind in a.kinds:
            build_lr_set(a.bench, tier, a.scale, kind, params=params if needs_params(kind) else None)
            for name, pred, subjects in jobs:
                out = out_dir / f"{name}__hr{tier}_x{a.scale}_{kind}.csv"
                if out.exists() and not a.overwrite:
                    continue
                save = Path(a.save_sr) / f"hr{tier}_x{a.scale}_{kind}" / name if a.save_sr else None
                evaluate_on_bench(name, a.bench, tier, a.scale, kind, folds, out, device=a.device, perceptual=perc,
                                  predictor=pred, limit=a.limit, extra_metrics=extra, subjects=subjects,
                                  boxes=boxes, save_sr_dir=save)
                if a.nr:
                    import pandas as pd

                    d = pd.read_csv(out, dtype={"subject": str, "view": str})
                    pd.DataFrame([add_ntire_score(r) for r in d.to_dict("records")]).to_csv(out, index=False)
                print(f"done {out.name}", flush=True)


if __name__ == "__main__":
    main()
