"""CMC and TAR@FAR curves from the score matrices stored by recog_eval.py.

Each result folder of recog_eval.py holds ``meta.json`` (enrolled subjects, in column order), ``probes.csv`` (the subject
of each probe, in row order) and one ``<name>.npy`` per upscaling method: the cosine score matrix probes × enrolled
subjects. No network is run again.

- CMC: fraction of probes whose true subject is within the first k ranks, k = 1..K.
- TAR@FAR: every (probe, enrolled subject) pair is one verification; pairs of the same subject are genuine, the others
  impostor. The threshold is set so that the fraction of impostors above it equals FAR; TAR is the fraction of genuine pairs above it.
For a method with several fold models (several .npy files), each number is computed per file and then averaged, as the paper
pools the fold models. Subject bootstrap confidence intervals are given for the difference from a base method (bicubic by default).

Usage:
  python scripts/recog_curves.py --dir results/recog_up/earvn_{m} ... --out results/recog_curves/earvn
  (each --spec has the form name=folder[:file_pattern]; the default pattern is all *.npy except ref_large and direct)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FARS = (0.01, 0.001)


def load(dir_: Path, pattern: str | None):
    meta = json.loads((dir_ / "meta.json").read_text())
    subj = np.array(meta["subjects"]).astype(str)
    with open(dir_ / "probes.csv") as fh:
        probe_subj = np.array([r["subject"] for r in csv.DictReader(fh)]).astype(str)
    files = sorted(dir_.glob(pattern or "*.npy"))
    files = [f for f in files if f.stem not in ("ref_large", "direct")]
    if not files:
        raise SystemExit(f"no .npy file in {dir_} matches {pattern}")
    col = {s: i for i, s in enumerate(subj)}
    true_idx = np.array([col[s] for s in probe_subj])
    mats = [np.load(f).astype(np.float64) for f in files]
    for m in mats:
        if m.shape != (len(probe_subj), len(subj)):
            raise SystemExit(f"wrong score matrix size in {dir_}: {m.shape}")
    return mats, true_idx, probe_subj


def per_probe(mats, true_idx, kmax):
    """Returns (hits[k, probe]: mean over folds of 1{rank <= k}, genuine, impostor per fold)."""
    hits = np.zeros((kmax, len(true_idx)))
    gen, imp = [], []
    rows = np.arange(len(true_idx))
    for m in mats:
        g = m[rows, true_idx]
        rank = 1 + (m > g[:, None]).sum(1)
        for k in range(1, kmax + 1):
            hits[k - 1] += (rank <= k)
        mask = np.ones_like(m, bool)
        mask[rows, true_idx] = False
        gen.append(g)
        imp.append(m[mask].reshape(len(rows), -1))
    return hits / len(mats), gen, imp


def tar_at_far(gen, imp, far):
    out = []
    for g, i in zip(gen, imp):
        thr = np.quantile(i.ravel(), 1 - far)
        out.append(float((g > thr).mean()))
    return float(np.mean(out))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", nargs="+", required=True, help="name=folder[:file_pattern]")
    ap.add_argument("--base", default="bicubic", help="base method for the differences")
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for sp in a.spec:
        name, rest = sp.split("=", 1)
        d, _, pat = rest.partition(":")
        data[name] = load(Path(d), pat or None)
    subj0 = next(iter(data.values()))[2]
    for name, (_, _, ps) in data.items():
        if not np.array_equal(ps, subj0):
            raise SystemExit(f"the probes of {name} are not in the same order as those of the other methods")
    res = {n: per_probe(m, t, a.kmax) for n, (m, t, _) in data.items()}
    rng = np.random.default_rng(0)
    us = np.unique(subj0)
    idx = {u: np.where(subj0 == u)[0] for u in us}
    rows = []
    for n, (hits, gen, imp) in res.items():
        r = {"method": n, **{f"cmc{k}": round(100 * float(hits[k - 1].mean()), 2) for k in range(1, a.kmax + 1)}}
        for far in FARS:
            r[f"tar@far{far:g}"] = round(100 * tar_at_far(gen, imp, far), 2)
        if a.base in res and n != a.base:   # CMC difference at ranks 1 and 5 from the base method, bootstrap over subjects
            hb = res[a.base][0]
            for k in (1, 5):
                d = 100 * (hits[k - 1] - hb[k - 1])
                bs = [d[np.concatenate([idx[u] for u in rng.choice(us, len(us))])].mean() for _ in range(a.n_boot)]
                r[f"d_cmc{k}"] = round(float(d.mean()), 2)
                r[f"d_cmc{k}_lo"], r[f"d_cmc{k}_hi"] = (round(float(np.percentile(bs, q)), 2) for q in (2.5, 97.5))
        rows.append(r)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "method", k))
    with open(out / "curves.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r["method"], "CMC1", r["cmc1"], "CMC5", r["cmc5"], "TAR@FAR1%", r["tar@far0.01"],
              "TAR@FAR0.1%", r["tar@far0.001"])
    print("written", out / "curves.csv")


if __name__ == "__main__":
    main()
