#!/usr/bin/env python3
"""Generate the command lists for each experiment block of stage 2.
One command per line; run them in order with ``scripts/run_queue.py``.

  python scripts/make_jobs.py lr    --ami-raw /path/AMI --bench data/bench/ami > jobs/lr.txt
  python scripts/make_jobs.py t6ii  --ami-raw ... --bench ...                  > jobs/t6ii.txt
  python scripts/make_jobs.py t6iii ...                                        > jobs/t6iii.txt
  python scripts/make_jobs.py pre   --div2k-train /path/DIV2K_train_HR --div2k-val /path/DIV2K_valid_HR > jobs/pre.txt
  python scripts/make_jobs.py t6iv  ... > jobs/t6iv.txt
  python scripts/make_jobs.py s2    ... > jobs/s2.txt

Blocks:
  n2    early test of N2: two baselines × three training degradations (bic, generic, est), fold 2
  pad   cheap test of N5b: published weights, three padding modes, fine-tuning, folds 2, 3, 4 (no pre-training)
  lr    learning-rate search: three values per baseline, fold 2 only (test set not scored)
  t6ii  three protocols (native, fixed, rand), folds 2, 3, 4
  t6iii training from scratch on ear images against published weights
  pre   pre-training with the SAME recipe: five SPAN variants, the widened baseline (--ctl-variants) and
        baselines of other architecture families (--ctl-backbones, default rlfn). --budget 100 for the full budget
  t6iv  fine-tune every model of 'pre' from its checkpoint (controlled arm)
  s2    main cell: the real-time baselines × 5 folds (including folds 1 and 5)

The list of baselines, the step counts and the three learning rates are starting values; change them on the
command line after the first trial run. The best learning rate of each baseline (from block
'lr') is passed back with ``--lr-of span=2e-4 rlfn=1e-4``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from earsr.models.variants import all_variants  # noqa: E402

DEV_FOLDS = (2, 3, 4)
ALL_FOLDS = (1, 2, 3, 4, 5)
LRS = ("5e-5", "1e-4", "2e-4")


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("block", choices=["n2", "pad", "lr", "t6ii", "t6iii", "pre", "t6iv", "s2"])
    ap.add_argument("--ami-raw", default="/path/AMI")
    ap.add_argument("--bench", default="data/bench/ami")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--baselines", nargs="+", default=["span", "disp26", "errn26"],
                    help="real-time baselines (span = configurable 48-channel SPAN; other names come from the registry)")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--scratch-iters", type=int, default=100000)
    ap.add_argument("--degrade", default="bic")
    ap.add_argument("--degrade-params", default=None)
    ap.add_argument("--protocol", default="rand", help="protocol chosen in T6 (ii), for the later blocks")
    ap.add_argument("--lr-of", nargs="*", default=[], help="chosen learning rates, as name=value")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--full-iters", type=int, default=500000)
    ap.add_argument("--div2k-train", default="/path/DIV2K_train_HR")
    ap.add_argument("--div2k-val", default="/path/DIV2K_valid_HR")
    ap.add_argument("--variants", nargs="*", default=None, help="default: the five variants of T6 (iv)")
    ap.add_argument("--ctl-backbones", nargs="*", default=["rlfn"],
                    help="baselines of other architecture families, trained from scratch with the same recipe (controlled arm)")
    ap.add_argument("--ctl-variants", nargs="*", default=[],
                    help="extra SPAN variants for the controlled arm, e.g. the widened baseline zero-c56 (from match_latency.py)")
    ap.add_argument("--extra", default="", help="extra arguments for every train.py command")
    a = ap.parse_args(argv)
    lr_of = dict(kv.split("=") for kv in a.lr_of)
    deg = f"--degrade {a.degrade}" + (f" --degrade-params {a.degrade_params}" if a.degrade_params else "")
    base = (f"python scripts/train.py --ami-raw {a.ami_raw} --bench {a.bench} --out {a.out} {deg}"
            + (f" {a.extra}" if a.extra else ""))
    variants = a.variants or all_variants()

    def tr(exp, backbone, fold, protocol, tier=144, variant="zero", pretrain="pub", more=""):
        lr = f" --lr {lr_of[backbone]}" if backbone in lr_of and "--lr " not in more else ""
        return (f"{base} --exp {exp} --backbone {backbone} --variant {variant} --pretrain {pretrain} "
                f"--protocol {protocol} --tier {tier} --fold {fold} --iters {a.iters}{lr}{(' ' + more) if more else ''}")

    def pre_dir(v, backbone="span"):
        tag = "pf" if a.budget >= 100 else f"ps{a.budget}"
        return f"{a.out}/PRE_{backbone}-{v}_{tag}_na_x4_hrall_bic_f0/ckpt/best.pt", tag

    # controlled arm: every model trained from scratch with the same data and number of steps
    controlled = [("span", v) for v in list(variants) + list(a.ctl_variants)] + [(b, "zero") for b in a.ctl_backbones]

    jobs = []
    if a.block == "n2":
        # Early test of N2: the same baseline, three training degradations, fold 2.
        if not a.degrade_params:
            raise SystemExit("block n2 needs --degrade-params (configs/degrade_estimated.json from fit_degradation.py)")
        for b in a.baselines[:2]:
            for kind in ("bic", "generic", "est"):
                j = tr("N2", b, 2, a.protocol, more="--no-test")
                j = j.replace(deg, f"--degrade {kind}" + (f" --degrade-params {a.degrade_params}" if kind == "est" else ""))
                jobs.append(j)
    elif a.block == "pad":
        # Cheap test of N5b: published weights, change the padding, then fine-tune; no pre-training needed.
        for b in a.baselines:
            for v in ("zero", "replicate", "reflect"):
                for f in DEV_FOLDS:
                    jobs.append(tr("T6pad", b, f, a.protocol, variant=v))
    elif a.block == "lr":
        for b in a.baselines:
            for lr in LRS:
                jobs.append(tr("LR", b, 2, a.protocol, more=f"--lr {lr} --tag lr{lr} --no-test"))
    elif a.block == "t6ii":
        for f in DEV_FOLDS:
            for b in a.baselines:
                jobs.append(tr("T6ii", b, f, "native"))
                jobs.append(tr("T6ii", b, f, "rand"))
            for i, b in enumerate(a.baselines):
                for t in ((96, 144, 192) if i < 2 else (144,)):
                    jobs.append(tr("T6ii", b, f, "fixed", tier=t))
    elif a.block == "t6iii":
        for f in DEV_FOLDS:
            jobs.append(tr("T6iii", "span", f, a.protocol))
            jobs.append(tr("T6iii", "span", f, a.protocol, pretrain="none").replace(
                f"--iters {a.iters}", f"--iters {a.scratch_iters}"))
    elif a.block == "pre":
        for b, v in controlled:
            jobs.append(f"python scripts/pretrain.py --backbone {b} --variant {v} --budget {a.budget} "
                        f"--full-iters {a.full_iters} --train-dir {a.div2k_train} --val-dir {a.div2k_val} --out {a.out}")
    elif a.block == "t6iv":
        for b, v in controlled:
            ck, tag = pre_dir(v, b)
            for f in DEV_FOLDS:
                jobs.append(tr("T6iv", b, f, a.protocol, variant=v, pretrain=tag, more=f"--init-ckpt {ck}"))
    elif a.block == "s2":
        for b in a.baselines:
            for f in ALL_FOLDS:
                jobs.append(tr("S2", b, f, a.protocol))
    print("\n".join(jobs))
    return jobs


if __name__ == "__main__":
    main()
