#!/usr/bin/env python3
"""Ear identification on REAL small images after upscaling with each method.

  python scripts/recog_eval.py --root data/raw/EarVN1.0 --roles splits/earvn_roles.json \
      --recognizer runs/RECOG_resnet18/ckpt.pt --models bicubic span_ch48 disp26 --runs runs/N2_*+* \
      --out results/recog/resnet18

Protocol: for each subject of the scoring group (never used to train SR or the recogniser), half of the large images are
enrolled, and the template of the subject is the mean feature. Probes are real small images (short side within --probe-short), upscaled ×4
with each method and brought to the input size of the recogniser with the same resizing. Method ``direct`` skips
upscaling; ``ref_large`` uses the other half of the large images as probes, which shows how far the recogniser can go.
With --synth KIND: probes are the half of the large images not used for enrolment, downscaled to short side
4×--synth-short as when the benchmark is built (scripts/build_wild.py), then degraded with earsr.degrade (bic, bicjpeg93, ...). Same
subjects, same images, only the degradation changes: the effect of the compression level is separated from all other differences between real small and large images.
Each method writes <name>.csv (per probe, in the order of probes.csv) and <name>.npy (scores against every template;
not committed to git). Summarise with summarize_recog.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from earsr.degrade.fit_estimated import jpeg_quality_from_file  # noqa: E402
from earsr.eval.infer import make_predictor  # noqa: E402
from earsr.io import imread_rgb, imwrite_rgb  # noqa: E402
from earsr.recog.data import INPUT_HW, list_images, split_gallery_probe, to_input  # noqa: E402
from earsr.recog.metrics import score_probes, templates  # noqa: E402
from earsr.recog.model import load_recognizer  # noqa: E402


@torch.no_grad()
def embed(model, root: Path, rows: list[dict], device: str, upscale=None, save_dir: Path | None = None,
          save_n: int = 0, batch: int = 128, prep=None) -> np.ndarray:
    out, buf = [], []
    # images saved for illustration are spread evenly over the probe list (that is, over many subjects) instead of taking the first ones
    keep = set(np.linspace(0, len(rows) - 1, min(save_n, len(rows))).round().astype(int).tolist()) if save_n else set()

    def flush():
        if buf:
            out.append(model.embed(torch.stack(buf).to(device)).float().cpu().numpy())
            buf.clear()

    for i, r in enumerate(rows):
        img = imread_rgb(root / r["path"])
        if prep is not None:   # synthetic probes: large image downscaled, then degraded
            img = prep(img, r)
        if upscale is not None:
            img = upscale(img)
            if save_dir is not None and i in keep:
                imwrite_rgb(save_dir / (Path(r["path"]).as_posix().replace("/", "__").rsplit(".", 1)[0] + ".png"), img)
        buf.append(to_input(img, INPUT_HW))
        if len(buf) == batch:
            flush()
    flush()
    return np.concatenate(out)


def synth_prep(kind: str, short: int, scale: int, params=None):
    """Function that makes a small probe from a large image: downscale to short side ``short*scale`` (cropped to a multiple), then ``degrade``."""
    from earsr.data.resize import imresize
    from earsr.data.resize import center_crop_to_multiple
    from earsr.degrade.pipelines import degrade

    t = short * scale

    def prep(img, r):
        h, w = img.shape[:2]
        size = (int(round(h * t / w)), t) if h >= w else (t, int(round(w * t / h)))
        hr = center_crop_to_multiple(imresize(img, out_size=size), scale)
        return degrade(hr, scale, kind, key=r["path"], params=params)
    return prep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--roles", default=None, help="subject role file; if omitted, every subject of the set is scored "
                    "(only for sets never used in training, such as AWEx)")
    ap.add_argument("--role", nargs="+", default=["test", "viewer"],
                    help="scored group: subjects not used to train SR or the recogniser")
    ap.add_argument("--recognizer", required=True, help="ckpt of train_recognizer.py, or imagenet-resnet50")
    ap.add_argument("--recognizer-init", default="imagenet", choices=["imagenet", "none"],
                    help="for the imagenet-* control network only; 'none' to try when the weights cannot be downloaded")
    ap.add_argument("--models", nargs="*", default=["bicubic", "span_ch48", "disp26"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--probe-short", type=int, nargs=2, default=[24, 48])
    ap.add_argument("--gallery-min-short", type=int, default=96)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-sr", default=None, help="save the upscaled images of the first --save-n probes (for figures)")
    ap.add_argument("--save-n", type=int, default=16)
    ap.add_argument("--save-match", default=None, help="save images only for methods whose name matches this expression")
    ap.add_argument("--limit", type=int, default=None, help="take only the first N probes of each subject (quick try)")
    ap.add_argument("--synth", default=None, help="synthetic probes from half of the large images, with this degradation (bic, bicjpeg75, ...)")
    ap.add_argument("--synth-short", type=int, default=36, help="short side of the synthetic probes")
    ap.add_argument("--degrade-params", default=None, help="parameter file for --synth est")
    ap.add_argument("--probe-jpeg", type=int, default=None,
                    help="recompress the real probes at this JPEG quality before upscaling")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, ck = load_recognizer(a.recognizer, a.device, init=a.recognizer_init)
    seen = set(ck.get("extra", {}).get("subjects", []))
    rows = list_images(root, a.roles, tuple(a.role) if a.roles else None, cache=out / "scan.csv")
    leak = seen & {r["subject"] for r in rows}
    if leak:
        raise SystemExit(f"STOP: the recogniser was trained on {len(leak)} subjects of the scoring group (e.g. {sorted(leak)[:3]})")
    sp = split_gallery_probe(rows, tuple(a.probe_short), a.gallery_min_short)
    prep = None
    if a.synth and a.probe_jpeg:
        raise SystemExit("--synth and --probe-jpeg cannot be used together")
    if a.probe_jpeg:   # real probes decoded and compressed again at this level (same libjpeg 4:2:0 as in the benchmark)
        from earsr.degrade.ops import jpeg as _jpeg

        prep = (lambda img, r, q=a.probe_jpeg: _jpeg(img, q))
    if a.synth:
        from earsr.degrade.pipelines import DegradeParams

        params = DegradeParams.load(a.degrade_params) if a.degrade_params else None
        prep = synth_prep(a.synth, a.synth_short, a.scale, params)
        sp["probe"] = list(sp["ref"])   # same subjects and images as ref_large; only the downscaling and degradation differ
    if a.limit:
        cnt, keep = {}, []
        for r in sp["probe"]:
            cnt[r["subject"]] = cnt.get(r["subject"], 0) + 1
            if cnt[r["subject"]] <= a.limit:
                keep.append(r)
        sp["probe"] = keep
    if not sp["probe"]:
        raise SystemExit("there are no probes")
    g_subj = np.array([r["subject"] for r in sp["gallery"]])
    uniq, temp = templates(embed(model, root, sp["gallery"], a.device), g_subj)
    for r in sp["probe"]:   # JPEG level of the probe file itself (None if not a JPEG), to split results by compression level
        r["jpeg_q"] = None if a.synth else jpeg_quality_from_file(root / r["path"])   # level of the original file
    meta = {"root": str(a.root), "role": a.role if a.roles else ["all"], "recognizer": a.recognizer, "recognizer_cfg": ck["cfg"], "subjects": uniq.tolist(),
            "n_gallery": len(sp["gallery"]), "n_ref": len(sp["ref"]), "n_probe": len(sp["probe"]),
            "dropped_subjects": sp["dropped"], "gallery_only_subjects": sp["gallery_only"],
            "n_probe_subjects": len({r["subject"] for r in sp["probe"]}), "probe_short": a.probe_short, "gallery_min_short": a.gallery_min_short,
            "scale": a.scale, "input_hw": list(INPUT_HW), "limit": a.limit,
            "synth": a.synth, "synth_short": a.synth_short if a.synth else None, "probe_jpeg": a.probe_jpeg}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    for nm in ("probe", "ref", "gallery"):
        with open(out / f"{nm}s.csv" if nm != "gallery" else out / "gallery.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["path", "subject", "short", "jpeg_q"])
            wr.writerows([r["path"], r["subject"], r["short"], "" if r.get("jpeg_q") is None else r["jpeg_q"]] for r in sp[nm])
    print(f"scoring group {meta['role']} of {a.root}: {len(uniq)} subjects enrolled ({len(sp['gallery'])} images), of which "
          f"{meta['n_probe_subjects']} have real small probes ({len(sp['probe'])} images); {len(sp['ref'])} large probes; "
          f"{len(sp['dropped'])} subjects dropped for lack of large images", flush=True)

    # (name, function building the upscaler or None, list of probes)
    jobs = [("ref_large", None, sp["ref"]), ("direct", None, sp["probe"])]
    jobs += [(m, (lambda m=m: make_predictor(m, a.scale, a.device)), sp["probe"]) for m in a.models]
    for rd in a.runs:
        from earsr.train.finetune import predictor_from_run

        jobs.append((Path(rd).name, (lambda rd=rd: predictor_from_run(rd, a.device)), sp["probe"]))
    for name, make, probes in jobs:
        f = out / f"{name}.csv"
        if f.exists() and not a.overwrite:
            continue
        up = make() if make else None
        save = Path(a.save_sr) / name if (a.save_sr and up is not None and
                                          (not a.save_match or re.search(a.save_match, name))) else None
        emb = embed(model, root, probes, a.device, upscale=up, save_dir=save, save_n=a.save_n,
                    prep=prep if name != "ref_large" else None)
        s = score_probes(emb, np.array([r["subject"] for r in probes]), uniq, temp)
        np.save(out / f"{name}.npy", s["scores"].astype(np.float32))
        with open(f, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["subject", "rank", "genuine", "max_impostor"])   # same order as probes.csv (or ref.csv)
            for r, rk, g, mi in zip(probes, s["rank"], s["genuine"], s["max_impostor"]):
                wr.writerow([r["subject"], int(rk), f"{g:.5f}", f"{mi:.5f}"])
        print(f"done {name}: rank-1 {100 * float((s['rank'] == 1).mean()):.2f}% on {len(probes)} probes", flush=True)
        del up


if __name__ == "__main__":
    main()
