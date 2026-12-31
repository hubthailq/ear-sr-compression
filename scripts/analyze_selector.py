#!/usr/bin/env python3
"""Feasibility test of a run-time selection rule: for each compressed input, choose between
bicubic and a published bicubic-trained model using only run-time information (the JPEG level read from the file and a
sharpness statistic of the small image itself), without the original image.

Compared rules (parameters chosen on a calibration set, tested on a held-out set):
  model   always use the published model
  bicubic always use bicubic
  jpeg    JPEG level only: for each level, pick the side with the higher mean PSNR on the calibration set
  ratio   estimate the ratio E_c/E_i: E_c from the JPEG level (mean over the calibration set), E_i from the self-interpolation
          error of the small image (log E_i regressed linearly on the log of that statistic); use the model when the estimated ratio is below a common threshold
  qc      for each JPEG level, its own threshold on the sharpness statistic
  oracle  knows which side is better for each image (upper bound)

Sharpness statistic ("self-interpolation error"): MSE on the Y channel between the small image and the small image downscaled ×0.5 and upscaled ×2 with
bicubic. Original images are used only for scoring (PSNR already in results/t2*) and for calibration.

Calibration set: subjects of folds 2, 3, 4 (AMI) and images 0801 to 0850 (DIV2K). Test sets: subjects of folds 1, 5 (AMI), images 0851 to
0900 (DIV2K), and all of EarVN1.0 and AWEx (not used for calibration). Three calibration scenarios: on AMI, on DIV2K, on
both. Criterion fixed in advance: a rule using sharpness is useful if it beats the JPEG-level-only rule significantly (95% confidence
interval, bootstrap over subjects) on the test sets.

Needs the small images in data/bench (rebuild with build_benchmark.py, build_wild.py and build_lr_set).

  python3 scripts/analyze_selector.py                    # model span_ch48; writes results/selector/
  python3 scripts/analyze_selector.py --model rrdb_psnr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from earsr.data.resize import imresize  # noqa: E402
from earsr.io import imread_rgb  # noqa: E402
from earsr.stats.bootstrap import paired_diff  # noqa: E402

SETS = {  # name: (result folder, benchmark folder, sizes, input kinds)
    "AMI": ("t2", "ami", (96, 144), ("bic", "bicjpeg93", "bicjpeg85", "bicjpeg75", "bicjpeg60")),
    "DIV2K": ("t2_div2k", "div2k", (96, 144, 192), ("bic", "bicjpeg93", "bicjpeg85", "bicjpeg75", "bicjpeg60")),
    "EarVN1.0": ("t2_earvn", "earvn", (96,), ("bic", "bicjpeg93", "bicjpeg75")),
    "AWEx": ("t2_awex", "awex_s20", (96, 144), ("bic", "bicjpeg93", "bicjpeg75")),
}
RULES = ("model", "bicubic", "jpeg", "ratio", "qc", "oracle")


def qual(kind: str) -> int:
    return 100 if kind == "bic" else int(kind.replace("bicjpeg", ""))


def y_of(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float64)


def self_interp(lr: np.ndarray) -> float:
    """Y-channel MSE between the small image and its ×0.5 downscaled, ×2 upscaled version (cropped to even size)."""
    h, w = lr.shape[0] // 2 * 2, lr.shape[1] // 2 * 2
    x = lr[:h, :w]
    back = imresize(imresize(x, 0.5), 2.0)
    return float(np.mean((y_of(x) - y_of(back)) ** 2))


def load(res: Path, bench: Path, model: str) -> pd.DataFrame:
    rows = []
    for name, (rdir, bdir, tiers, kinds) in SETS.items():
        for t in tiers:
            clean = None
            for k in kinds:
                fb, fm = res / rdir / f"bicubic__hr{t}_x4_{k}.csv", res / rdir / f"{model}__hr{t}_x4_{k}.csv"
                if not (fb.is_file() and fm.is_file()):
                    print(f"skipping {name} {t} {k}: missing {fb.name if not fb.is_file() else fm.name}")
                    continue
                b = pd.read_csv(fb, dtype={"subject": str, "view": str}).set_index("key")
                m = pd.read_csv(fm, dtype={"subject": str, "view": str}).set_index("key")
                lrdir = bench / bdir / "lr" / f"hr{t}_x4_{k}"
                for key in b.index.intersection(m.index):
                    rows.append({"dataset": name, "tier": t, "kind": k, "q": qual(k), "key": key,
                                 "subject": f"{name}:{b.loc[key, 'subject']}", "fold": int(b.loc[key, "fold"]),
                                 "p_bic": float(b.loc[key, "psnr_y"]), "p_model": float(m.loc[key, "psnr_y"]),
                                 "s_self": self_interp(imread_rgb(lrdir / f"{key}.png"))})
    d = pd.DataFrame(rows)
    d["d"] = d.p_model - d.p_bic
    mse = lambda p: 255.0 ** 2 * 10 ** (-p / 10)   # noqa: E731
    d["mse_bic"] = mse(d.p_bic)
    ei = d[d.kind == "bic"].set_index(["dataset", "tier", "key"]).mse_bic.rename("E_i")
    d = d.join(ei, on=["dataset", "tier", "key"])
    d["E_c"] = (d.mse_bic - d.E_i).clip(lower=0)
    d["ratio_true"] = d.E_c / d.E_i
    return d


def split(d: pd.DataFrame, folds_path: Path) -> pd.Series:
    """'dev' (calibration) or 'test' for each row."""
    fj = json.loads(folds_path.read_text())["folds"]
    dev_ami = {s for f in ("2", "3", "4") for s in fj[f]["test"]}
    sub = d.subject.str.split(":", n=1).str[1]
    num = pd.to_numeric(sub.str[:4], errors="coerce")
    is_dev = ((d.dataset == "AMI") & sub.isin(dev_ami)) | ((d.dataset == "DIV2K") & (num <= 850))
    return pd.Series(np.where(is_dev, "dev", "test"), index=d.index)


def best_threshold(x: np.ndarray, d: np.ndarray, below: bool) -> float:
    """Threshold on x that maximises the total difference d when the model is chosen for x < threshold (below) or x > threshold."""
    o = np.argsort(x)
    xs, ds = x[o], d[o]
    cs = np.concatenate([[0.0], np.cumsum(ds)])          # cs[i]: sum of d over the i elements with the smallest x
    gains = cs if below else cs[-1] - cs
    cuts = np.concatenate([[-np.inf], (xs[:-1] + xs[1:]) / 2, [np.inf]])
    return float(cuts[int(np.argmax(gains))])


class Rules:
    """The selection rules, calibrated on ``cal``."""

    def __init__(self, cal: pd.DataFrame):
        self.q_pick = cal.groupby("q").d.mean().gt(0).to_dict()            # True: use the model at this level
        # E_i from the self-interpolation error (clean images of the calibration set), E_c from the JPEG level
        c = cal[cal.kind == "bic"]
        self.b, self.a = np.polyfit(np.log(c.s_self), np.log(c.E_i), 1)
        self.ec = cal.groupby("q").E_c.mean().to_dict()
        r = self.r_hat(cal)
        self.tau = best_threshold(r, cal.d.to_numpy(), below=True)
        self.qc = {}
        for q, g in cal.groupby("q"):
            x, dd = np.log(g.s_self.to_numpy()), g.d.to_numpy()
            t_hi, t_lo = best_threshold(x, dd, below=False), best_threshold(x, dd, below=True)
            gain = lambda thr, below: dd[(x < thr) if below else (x > thr)].sum()   # noqa: E731
            self.qc[q] = (t_hi, False) if gain(t_hi, False) >= gain(t_lo, True) else (t_lo, True)

    def ei_hat(self, d: pd.DataFrame) -> np.ndarray:
        return np.exp(self.a + self.b * np.log(d.s_self.to_numpy()))

    def r_hat(self, d: pd.DataFrame) -> np.ndarray:
        ec = d.q.map(lambda q: self.ec.get(q, np.nan)).to_numpy()
        return ec / self.ei_hat(d)

    def choose(self, d: pd.DataFrame, rule: str) -> np.ndarray:
        """True: use the model."""
        if rule == "model":
            return np.ones(len(d), bool)
        if rule == "bicubic":
            return np.zeros(len(d), bool)
        if rule == "oracle":
            return d.d.to_numpy() > 0
        if rule == "jpeg":
            return d.q.map(lambda q: self.q_pick.get(q, True)).to_numpy(bool)
        if rule == "ratio":
            r = self.r_hat(d)
            return np.where(np.isnan(r), True, r < self.tau)
        if rule == "qc":
            x = np.log(d.s_self.to_numpy())
            out = np.ones(len(d), bool)
            for q, (thr, below) in self.qc.items():
                m = (d.q == q).to_numpy()
                out[m] = (x[m] < thr) if below else (x[m] > thr)
            return out
        raise KeyError(rule)


def evaluate(test: pd.DataFrame, rules: Rules) -> tuple[pd.DataFrame, dict]:
    out = {r: np.where(rules.choose(test, r), test.p_model, test.p_bic) for r in RULES}
    rows = []
    for (ds, q), idx in test.groupby(["dataset", "q"]).groups.items():
        i = test.index.get_indexer(idx)
        rows.append({"dataset": ds, "q": q, "n": len(i), **{r: float(out[r][i].mean()) for r in RULES},
                     **{f"use_{r}": float(rules.choose(test.iloc[i], r).mean()) for r in ("jpeg", "ratio", "qc")}})
    comp = {}
    for ds, g in test.groupby("dataset"):
        i = test.index.get_indexer(g.index)
        subj = g.subject.to_numpy()
        comp[ds] = {f"{a}-{b}": paired_diff(out[a][i], out[b][i], subj, n_boot=2000)
                    for a, b in (("jpeg", "model"), ("ratio", "model"), ("qc", "model"), ("ratio", "jpeg"),
                                 ("qc", "jpeg"), ("oracle", "jpeg"))}
    return pd.DataFrame(rows), comp


def fmt(e) -> str:
    star = " *" if e.lo > 0 or e.hi < 0 else ""
    return f"{e.point:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]{star}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--bench", default="data/bench")
    ap.add_argument("--folds", default="splits/ami_5fold.json")
    ap.add_argument("--model", default="span_ch48")
    ap.add_argument("--out", default=None, help="default: <results>/selector")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.results) / "selector"
    out.mkdir(parents=True, exist_ok=True)
    d = load(Path(a.results), Path(a.bench), a.model)
    d["split"] = split(d, Path(a.folds))
    d.to_csv(out / f"per_image_{a.model}.csv", index=False)
    md = [f"# Run-time selection rule: bicubic or `{a.model}` (PSNR-Y, dB)", "",
          f"{len(d)} decisions (image × size × JPEG level). An asterisk marks a 95% confidence interval that excludes 0 (bootstrap over subjects).", ""]

    # 1. how well the sharpness statistic estimates E_i (within each set, clean images)
    md += ["## 1. Self-interpolation error of the small image against the true E_i", "", "| Set | Spearman (s_self, E_i) | Spearman (r̂, true ratio), compressed images |", "|---|---|---|"]
    allr = Rules(d[d.split == "dev"])
    keep = {"model": a.model, "corr": {}, "scenarios": {}}
    for ds, g in d.groupby("dataset"):
        c = g[g.kind == "bic"]
        z = g[g.kind != "bic"]
        rho_i, rho_r = spearmanr(c.s_self, c.E_i).statistic, spearmanr(allr.r_hat(z), z.ratio_true).statistic
        keep["corr"][ds] = {"s_self_vs_Ei": float(rho_i), "rhat_vs_ratio": float(rho_r)}
        md.append(f"| {ds} | {rho_i:.2f} | {rho_r:.2f} |")
    md.append("")

    # 2. three calibration scenarios
    summ = []
    for scen, cal_sets in (("calibrated on AMI", ("AMI",)), ("calibrated on DIV2K", ("DIV2K",)),
                           ("calibrated on AMI and DIV2K", ("AMI", "DIV2K"))):
        cal = d[(d.split == "dev") & d.dataset.isin(cal_sets)]
        test = d[d.split == "test"].reset_index(drop=True)
        R = Rules(cal)
        tab, comp = evaluate(test, R)
        keep["scenarios"]["+".join(cal_sets)] = {
            "jpeg_levels_model": sorted(int(q) for q, v in R.q_pick.items() if v), "tau": R.tau,
            "comparisons": {ds: {k: {"point": e.point, "lo": e.lo, "hi": e.hi} for k, e in c.items()} for ds, c in comp.items()}}
        tab.insert(0, "scenario", scen)
        summ.append(tab)
        md += [f"## 2. {scen}", "",
               f"The jpeg rule picks the model at levels: {sorted(q for q, v in R.q_pick.items() if v)}; ratio rule: threshold "
               f"r̂ < {R.tau:.3f}.", "",
               "| Test set | jpeg vs always model | ratio vs always model | qc vs always model | "
               "**ratio vs jpeg** | **qc vs jpeg** | oracle vs jpeg |", "|---|---|---|---|---|---|---|"]
        for ds, c in comp.items():
            md.append(f"| {ds} | " + " | ".join(fmt(c[k]) for k in ("jpeg-model", "ratio-model", "qc-model",
                                                                    "ratio-jpeg", "qc-jpeg", "oracle-jpeg")) + " |")
        md += ["", "Mean PSNR by JPEG level (test set):", "",
               "| Set | level | n | always model | always bicubic | jpeg | ratio | qc | oracle | share using the model (jpeg / ratio / qc) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in tab.to_dict("records"):
            md.append(f"| {r['dataset']} | {r['q']} | {r['n']} | {r['model']:.2f} | {r['bicubic']:.2f} | {r['jpeg']:.2f} | "
                      f"{r['ratio']:.2f} | {r['qc']:.2f} | {r['oracle']:.2f} | "
                      f"{r['use_jpeg']:.2f} / {r['use_ratio']:.2f} / {r['use_qc']:.2f} |")
        md.append("")
    pd.concat(summ).to_csv(out / f"summary_{a.model}.csv", index=False)
    (out / f"comparisons_{a.model}.json").write_text(json.dumps(keep, indent=1, ensure_ascii=False))
    (out / f"summary_{a.model}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
