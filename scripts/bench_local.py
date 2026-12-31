#!/usr/bin/env python3
"""Measure latency on the current machine (PyTorch CPU or GPU).

For relative comparison and for matching variants by latency. NOT a substitute for numbers
measured on the device (deploy_jetson/).

  python scripts/bench_local.py --out results/latency_local.csv
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from earsr.deploy.latency import measure_latency  # noqa: E402
from earsr.device import describe_device, free_gpu_cache, is_oom  # noqa: E402
from earsr.eval.complexity import count_flops, count_params  # noqa: E402
from earsr.models.registry import CHAINS, SPECS, Bicubic, build_chain, build_model, list_models  # noqa: E402
from earsr.models.variants import all_variants, build_span_variant  # noqa: E402

INPUT_HW = {4: (68, 48), 2: (136, 96)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/latency_local.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--half", action="store_true", help="FP16 (meaningful on GPU only)")
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None,
                    help="measure only these models: registry names or restore-then-upscale chain names (fbcnn_bicubic, "
                         "fbcnn_span_ch48). With this argument the SPAN variants are not measured")
    ap.add_argument("--oom-retries", type=int, default=3, help="number of retries for a model when the GPU is out of memory")
    ap.add_argument("--oom-wait", type=float, default=30.0, help="seconds to wait before each retry")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    print(describe_device(a.device, on_oom="if it runs out of memory, wait and measure again; never measure on the CPU instead"), flush=True)
    host = f"{platform.processor() or platform.machine()} | torch {torch.__version__} | threads {torch.get_num_threads()}"
    if a.device.startswith("cuda"):
        # latency uses PyTorch defaults (TF32 if the GPU has it), unlike quality scoring (full FP32)
        host += f" | {torch.cuda.get_device_name(0)} | cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}"
    rows = []

    def add(name, kind, model, scale, extra=None):
        # Latency is never measured on the CPU in place of the GPU (the numbers are not comparable). If the GPU is out of memory, wait and
        # retry; if it still fails, record an error row and continue without killing the whole run.
        r = None
        for attempt in range(1, a.oom_retries + 2):
            oom = False
            try:
                r = measure_latency(model, INPUT_HW[scale], a.device, a.warmup, a.runs, a.half)
            except Exception as e:
                if not is_oom(e):
                    raise
                oom = True
            if not oom:
                break
            model.cpu()
            free_gpu_cache()
            if attempt <= a.oom_retries:
                print(f"[device] {name}: {a.device} is out of memory, waiting {a.oom_wait:.0f} seconds before retrying "
                      f"(attempt {attempt}/{a.oom_retries})", flush=True)
                time.sleep(a.oom_wait)
        if r is None:
            r = {"error": f"{a.device} still out of memory after {a.oom_retries + 1} attempts; not measured", "device": a.device}
        r.update(name=name, kind=kind, scale=scale, host=host, **(extra or {}))
        rows.append(r)
        if "error" in r:
            print(f"{name:24s} NOT MEASURED: {r['error']}", flush=True)
        else:
            print(f"{name:24s} median {r['median_ms']:8.2f} ms   p95 {r['p95_ms']:8.2f} ms", flush=True)

    add("bicubic", "baseline", Bicubic(4), 4)
    for n in (a.models if a.models is not None else list_models(available_only=True)):
        if n in CHAINS:
            m = build_chain(n)
            add(n, "chain", m, 4, {"group": "chain", "params": count_params(m)})
            continue
        s = SPECS[n]
        if a.groups and s.group not in a.groups:
            continue
        m = build_model(n)
        add(n, "zoo", m, s.scale, {"group": s.group, "params": count_params(m), "flops_g_256": count_flops(m)["flops_g"]})
    for v in ([] if a.models is not None else all_variants()):
        m = build_span_variant(v).eval().switch_to_deploy()
        add(f"spanvar_{v}", "variant", m, 4, {"params": count_params(m), "flops_g_256": count_flops(m)["flops_g"]})
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("written", a.out)


if __name__ == "__main__":
    main()
