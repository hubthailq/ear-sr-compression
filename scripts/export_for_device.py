#!/usr/bin/env python3
"""Export the ONNX files to be measured on the device (T3) into ``deploy_jetson/onnx/``.

Two groups:
1. Every registry model with weights, at the input sizes:
   ×4: 68×48 (height × width); ×2: 136×96.
2. Three padding modes (and two shapes) of the SPAN backbone, random weights. Latency
   does not depend on weight values; this group answers "does the device support this padding
   mode and how much slower is it" before pre-training is paid for.

Then copy the whole ``deploy_jetson`` folder to the device and run
``python3 bench_trtexec.py`` there.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from earsr.deploy.export_onnx import export_onnx  # noqa: E402
from earsr.eval.complexity import count_flops, count_params  # noqa: E402
from earsr.models.registry import SPECS, build_model, list_models  # noqa: E402
from earsr.models.span import switch_all_to_deploy  # noqa: E402
from earsr.models.variants import all_variants, build_span_variant  # noqa: E402

INPUT_HW = {4: (68, 48), 2: (136, 96)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="deploy_jetson/onnx")
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--skip-zoo", action="store_true")
    ap.add_argument("--variants", nargs="*", default=None,
                    help="SPAN variants to export (default: the five variants of T6 iv); e.g. add zero-c56")
    ap.add_argument("--runs", nargs="*", default=[], help="run folders of train.py: export trained models")
    a = ap.parse_args()
    out = Path(a.out)
    index = []
    if not a.skip_zoo:
        for name in list_models(available_only=True):
            spec = SPECS[name]
            m = build_model(name)
            hw = INPUT_HW[spec.scale]
            try:
                info = export_onnx(m, out / f"{name}.onnx", hw, a.opset)
            except Exception as e:  # e.g. an operator that cannot be exported at this opset
                index.append({"name": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                print(f"could NOT export {name}: {e}")
                continue
            info.update(name=name, kind="zoo", scale=spec.scale, group=spec.group, params=count_params(m),
                        flops_g_256=count_flops(m)["flops_g"])
            index.append(info)
            print(f"{name}: ONNX difference from PyTorch {info.get('max_abs_diff')}")
    for rd in a.runs:
        from earsr.train.finetune import load_run_model

        m, cfg = load_run_model(rd)
        switch_all_to_deploy(m.eval())
        sc = int(cfg["extra"]["scale"])
        name = cfg["run_id"].replace("+", "p")
        info = export_onnx(m, out / f"{name}.onnx", INPUT_HW[sc], a.opset)
        info.update(name=name, run_id=cfg["run_id"], kind="trained", scale=sc, params=count_params(m),
                    flops_g_256=count_flops(m)["flops_g"])
        index.append(info)
        print(f"{name}: ONNX difference from PyTorch {info.get('max_abs_diff')}")
    for v in (a.variants if a.variants is not None else all_variants()):
        torch.manual_seed(0)
        m = build_span_variant(v, scale=4, deploy=False).eval().switch_to_deploy()
        info = export_onnx(m, out / f"spanvar_{v}.onnx", INPUT_HW[4], a.opset)
        info.update(name=f"spanvar_{v}", kind="variant_random_init", scale=4, params=count_params(m),
                    flops_g_256=count_flops(m)["flops_g"])
        index.append(info)
        print(f"spanvar_{v}: operators {info.get('ops')}")
    with open(out / "index.json", "w") as f:
        json.dump(index, f, indent=1)
    print(f"wrote {len(index)} entries to {out}/index.json")


if __name__ == "__main__":
    main()
