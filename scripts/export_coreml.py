#!/usr/bin/env python3
"""Export models to Core ML (.mlpackage) to measure latency on an iPhone with Xcode.

  .venv-coreml/bin/python scripts/export_coreml.py                       # default baselines, published weights
  .venv-coreml/bin/python scripts/export_coreml.py --runs runs/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f2
  .venv-coreml/bin/python scripts/export_coreml.py --models fbcnn_span_ch48 fbcnn_bicubic   # restore then upscale

With --precision fp32, file names and the names in results/coreml_export.json carry the suffix _fp32. FBCNN needs FP32: in FP16 its output
departs far from PyTorch (PSNR between the two outputs about 30 dB, against over 50 dB for the other models).
A name in ``CHAINS`` of the model registry (restore then upscale) is exported as a single Core ML model, two networks in series,
without quantisation in between (``earsr.models.registry.Chain``).

Fixed input 68×48 (height × width), batch 1: the largest input size of the paper at ×4 (short side 48 px). Branches are merged
(deploy form) before export. After export, the Core ML output is compared with PyTorch on the same image (needs macOS).
Latency is NOT measured here: open each .mlpackage in Xcode and run it on the iPhone (deploy_ios/README.md).
Needs coremltools (not in the system Python): python3 -m venv --system-site-packages .venv-coreml &&
.venv-coreml/bin/python -m pip install coremltools
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from earsr.eval.complexity import count_params  # noqa: E402
from earsr.models.registry import CHAINS, SPECS, build_chain, build_model  # noqa: E402

INPUT_HW = (68, 48)
DEFAULT = ["span_ch48", "disp26", "edsr_baseline", "swinir_light", "rrdb_psnr", "bsrgan"]


def to_deploy(model: torch.nn.Module) -> torch.nn.Module:
    model = model.cpu().eval()
    for m in model.modules():
        if hasattr(m, "switch_to_deploy"):
            m.switch_to_deploy()
    return model


def test_image(hw: tuple[int, int]) -> torch.Tensor:
    """A smooth test image (low-frequency noise), as in export_onnx.py: with white noise, comparing absolute errors loses meaning."""
    g = torch.Generator().manual_seed(0)
    low = torch.rand(1, 3, max(2, hw[0] // 8), max(2, hw[1] // 8), generator=g)
    return torch.nn.functional.interpolate(low, size=hw, mode="bicubic", align_corners=False).clamp(0, 1)


def export(model: torch.nn.Module, path: Path, precision: str, target: str) -> dict:
    import coremltools as ct

    model = to_deploy(model)
    x = test_image(INPUT_HW)
    with torch.no_grad():
        y = model(x).numpy()
        traced = torch.jit.trace(model, x, check_trace=False)
    ml = ct.convert(traced, inputs=[ct.TensorType(name="lr", shape=tuple(x.shape))], outputs=[ct.TensorType(name="sr")],
                    convert_to="mlprogram", minimum_deployment_target=getattr(ct.target, target),
                    compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32)
    path.parent.mkdir(parents=True, exist_ok=True)
    ml.save(str(path))
    info = {"path": str(path), "precision": precision, "target": target, "input_h": INPUT_HW[0], "input_w": INPUT_HW[1],
            "params": count_params(model), "checked": False}
    try:   # trial run on macOS (CPU only) and comparison with PyTorch
        out = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY).predict({"lr": x.numpy()})["sr"]
        d = np.abs(out.astype(np.float64) - y)
        mse = float(((np.clip(out, 0, 1) - np.clip(y, 0, 1)) ** 2).mean())
        info.update(checked=True, max_abs_diff=float(d.max()), psnr_vs_torch_db=float(10 * np.log10(1.0 / max(mse, 1e-12))),
                    out_shape=list(out.shape))
    except Exception as e:   # e.g. a machine that cannot run Core ML
        info["check_skipped"] = f"{type(e).__name__}: {str(e)[:160]}"
    return info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT, help="registry model names (published weights)")
    ap.add_argument("--runs", nargs="*", default=[], help="run folders of train.py (the models of the paper)")
    ap.add_argument("--out", default="deploy_ios/models")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--target", default="iOS17", help="minimum iOS version (name in coremltools.target)")
    a = ap.parse_args(argv)
    out, index = Path(a.out), []
    jobs = [(n, "chain", (lambda n=n: build_chain(n))) if n in CHAINS else (n, "zoo", (lambda n=n: build_model(n)))
            for n in a.models if n in CHAINS or SPECS[n].scale == 4]
    for rd in a.runs:
        from earsr.train.finetune import load_run_model

        cfg = json.loads((Path(rd) / "config.json").read_text())
        jobs.append((cfg["run_id"].replace("+", "p"), "trained", (lambda rd=rd: load_run_model(rd)[0])))
    sfx = "" if a.precision == "fp16" else f"_{a.precision}"     # the FP32 version has a suffix and does not overwrite the measured FP16 one
    for name, kind, make in jobs:
        name = name + sfx
        try:
            info = export(make(), out / f"{name}.mlpackage", a.precision, a.target)
        except Exception as e:   # an operator cannot be converted: record it and continue
            info = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"could NOT convert {name}: {info['error']}", flush=True)
        info.update(name=name, kind=kind)
        index.append(info)
        if "error" not in info:
            print(f"{name}: {info['params'] / 1e3:.0f} thousand parameters; max difference from PyTorch "
                  f"{info.get('max_abs_diff', float('nan')):.4f}; PSNR between the two outputs "
                  f"{info.get('psnr_vs_torch_db', float('nan')):.1f} dB", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    # a copy in results/ (tracked by git) to keep the numbers of the PyTorch comparison; merged with earlier exports
    keep = Path("results/coreml_export.json")
    old = {d["name"]: d for d in json.loads(keep.read_text())} if keep.exists() else {}
    old.update({d["name"]: d for d in index})
    keep.write_text(json.dumps(list(old.values()), indent=1))
    print(f"wrote {len(index)} entries to {out / 'index.json'} and updated {keep}")


if __name__ == "__main__":
    main()
