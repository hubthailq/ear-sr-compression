"""Summarise the context test: how many dB are lost without context, in which
ring, and whether padding first by replication or reflection makes up for it."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..stats.bootstrap import paired_diff

_NAME = re.compile(r"^(?P<model>.+)__(?P<dataset>[^_]+)__(?P<config>[a-z]+)\.csv$")


def load_dir(d: str | Path) -> pd.DataFrame:
    frames = [pd.read_csv(f, dtype={"subject": str}) for f in sorted(Path(d).glob("*.csv")) if _NAME.match(f.name)]
    if not frames:
        raise FileNotFoundError(f"no result files in {d}")
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """One row per (dataset, config, model).

    loss_db      : PSNR with full context minus PSNR without (largest m minus m0), paired.
    recovered_at : smallest context width at which PSNR is within 0.01 dB of the full-context level.
    ring0_ratio  : MSE in the outermost ring without context divided by that with context.
    inner_ratio  : the same ratio for the innermost ring (8 px inwards).
    rep_db/ref_db: PSNR with replicate / reflect pre-padding, minus PSNR at m0.
    """
    rows = []
    for (ds, cfg, model), g in df.groupby(["dataset", "config", "model"]):
        p = g.pivot(index="key", columns="cond", values="psnr_y")
        subj = g.drop_duplicates("key").set_index("key").subject.reindex(p.index).values
        ms = sorted((c for c in p.columns if re.match(r"^m\d+$", c)), key=lambda c: int(c[1:]))
        full = ms[-1]
        e = paired_diff(p[full].values, p["m0"].values, subj, n_boot=n_boot)
        rec = next((int(c[1:]) for c in ms if p[full].mean() - p[c].mean() <= 0.01), int(full[1:]))
        r0 = g.pivot(index="key", columns="cond", values="mse_ring0")
        r5 = g.pivot(index="key", columns="cond", values="mse_ring5")
        row = {"dataset": ds, "config": cfg, "model": model, "n": len(p), "psnr_full": p[full].mean(),
               "psnr_m0": p["m0"].mean(), "loss_db": e.point, "loss_lo": e.lo, "loss_hi": e.hi,
               "recovered_at_px": rec, "ring0_ratio": r0["m0"].mean() / r0[full].mean(),
               "inner_ratio": r5["m0"].mean() / r5[full].mean()}
        for c in p.columns:
            if c.startswith("rep"):
                row["rep_db"] = p[c].mean() - p["m0"].mean()
            if c.startswith("ref"):
                row["ref_db"] = p[c].mean() - p["m0"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "config", "loss_db"], ascending=[True, True, False])


def to_markdown(s: pd.DataFrame) -> str:
    lines = ["# T6 (i), (v): context test (no training)", "",
             "Loss from missing context = PSNR-Y of the window when the network sees full real context, minus PSNR-Y when the network "
             "sees only the window. Same window, same pixels; paired comparison, bootstrap over subjects (or images).", ""]
    for (ds, cfg), g in s.groupby(["dataset", "config"]):
        lines += [f"## {ds}, configuration {cfg} ({int(g.n.max())} images)", "",
                  "| Model | PSNR, full context | Loss without context (dB) [95% CI] | Fully recovered at | "
                  "Outermost ring MSE (ratio) | Inner ring MSE (ratio) | Replicate pre-padding (dB) | Reflect pre-padding (dB) |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append(f"| {r.model} | {r.psnr_full:.2f} | {r.loss_db:.3f} [{r.loss_lo:.3f}, {r.loss_hi:.3f}] | "
                         f"{int(r.recovered_at_px)} px | {r.ring0_ratio:.2f} | {r.inner_ratio:.3f} | "
                         f"{r.get('rep_db', float('nan')):+.2f} | {r.get('ref_db', float('nan')):+.2f} |")
        lines.append("")
    return "\n".join(lines)
