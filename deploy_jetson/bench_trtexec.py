#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure the TensorRT FP16 latency on a Jetson for every ONNX file in ./onnx (T3).

NOT YET RUN ON A REAL DEVICE. This file follows the documentation of trtexec
(TensorRT 8.x). If the "Latency" line of trtexec on your machine has another
form, the raw output is still saved in ./logs for reading by hand.

Requirements: JetPack with trtexec (/usr/src/tensorrt/bin/trtexec). PyTorch is
not needed. Runs with Python 3.6 (JetPack 4.6, Jetson Nano 2019).

Protocol:
  - highest power mode and locked clocks BEFORE running:
        sudo nvpmodel -m 0
        sudo jetson_clocks
  - FP16, batch 1, the fixed input size of the ONNX file
  - 50 warm-up runs (approximated by time), 500 timed runs
  - report the median and the 95th percentile; only the model run counts (GPU compute)

Usage:
    python3 bench_trtexec.py --note "Jetson Nano 4GB, JetPack 4.6.1, MAXN, jetson_clocks"

Output: latency_trt.csv and the logs/ folder. Keep both.
A model for which the engine cannot be built (for example an unsupported padding type) gets
status = build_failed; this is information to record, not a fault of the script.
"""
from __future__ import print_function

import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import time

LAT_RE = re.compile(
    r"Latency:\s*min\s*=\s*([\d.]+)\s*ms,\s*max\s*=\s*([\d.]+)\s*ms,\s*mean\s*=\s*([\d.]+)\s*ms,"
    r"\s*median\s*=\s*([\d.]+)\s*ms,\s*percentile\((\d+)%\)\s*=\s*([\d.]+)\s*ms")
GPU_RE = re.compile(
    r"GPU Compute Time:\s*min\s*=\s*([\d.]+)\s*ms,\s*max\s*=\s*([\d.]+)\s*ms,\s*mean\s*=\s*([\d.]+)\s*ms,"
    r"\s*median\s*=\s*([\d.]+)\s*ms,\s*percentile\((\d+)%\)\s*=\s*([\d.]+)\s*ms")


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return ""


def device_info():
    info = {}
    info["tegra_release"] = read_text("/etc/nv_tegra_release").split("\n")[0]
    info["model"] = read_text("/proc/device-tree/model").replace("\x00", "")
    try:
        info["nvpmodel"] = subprocess.check_output(["nvpmodel", "-q"], stderr=subprocess.STDOUT).decode().strip().replace("\n", " | ")
    except Exception as e:
        info["nvpmodel"] = "could not be read: %s" % e
    temps = []
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*/temp")):
        t = read_text(z)
        if t.isdigit():
            temps.append(int(t) / 1000.0)
    info["temp_max_c"] = max(temps) if temps else ""
    return info


def run_one(trtexec, onnx_path, log_dir, iterations, warmup_ms, workspace_mb, fp16):
    name = os.path.splitext(os.path.basename(onnx_path))[0]
    log_path = os.path.join(log_dir, name + ".log")
    cmd = [trtexec, "--onnx=" + onnx_path, "--workspace=%d" % workspace_mb,
           "--iterations=%d" % iterations, "--avgRuns=1", "--duration=0",
           "--warmUp=%d" % warmup_ms, "--percentile=95"]
    if fp16:
        cmd.append("--fp16")
    t0 = time.time()
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8", "replace")
        ok = True
    except subprocess.CalledProcessError as e:
        out = e.output.decode("utf-8", "replace")
        ok = False
    with open(log_path, "w") as f:
        f.write(" ".join(cmd) + "\n\n" + out)
    row = {"name": name, "status": "ok" if ok else "build_failed", "wall_s": round(time.time() - t0, 1), "log": log_path}
    m = GPU_RE.search(out) or LAT_RE.search(out)
    if m:
        row.update(min_ms=m.group(1), max_ms=m.group(2), mean_ms=m.group(3), median_ms=m.group(4),
                   pctl=m.group(5), p_ms=m.group(6),
                   source="gpu_compute" if GPU_RE.search(out) else "latency")
    elif ok:
        row["status"] = "ok_but_unparsed"
    if not ok:
        errs = [l for l in out.split("\n") if "[E]" in l]
        row["error"] = (errs[0] if errs else out[-300:]).strip()[:300]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default="onnx")
    ap.add_argument("--trtexec", default="/usr/src/tensorrt/bin/trtexec")
    ap.add_argument("--out", default="latency_trt.csv")
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--warmup-ms", type=int, default=2000, help="warm-up time; 2 seconds is more than 50 runs for a model under 40 ms")
    ap.add_argument("--workspace-mb", type=int, default=1024)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--note", default="", help="REQUIRED: device model, JetPack, power mode, whether jetson_clocks was run")
    a = ap.parse_args()
    if not os.path.isfile(a.trtexec):
        sys.exit("trtexec not found at %s (use --trtexec to give the path)" % a.trtexec)
    if not a.note:
        print("WARNING: --note is empty. Record the device model, JetPack and power mode.")
    files = sorted(glob.glob(os.path.join(a.onnx_dir, "*.onnx")))
    if not files:
        sys.exit("no .onnx file in %s" % a.onnx_dir)
    log_dir = "logs"
    if not os.path.isdir(log_dir):
        os.makedirs(log_dir)
    info = device_info()
    print("device:", info)
    rows = []
    for p in files:
        print("== %s" % os.path.basename(p))
        r = run_one(a.trtexec, p, log_dir, a.iterations, a.warmup_ms, a.workspace_mb, not a.no_fp16)
        r.update(precision="fp32" if a.no_fp16 else "fp16", iterations=a.iterations, note=a.note)
        r.update(info)
        r["temp_after_c"] = device_info()["temp_max_c"]
        print("   %s  median=%s ms  p%s=%s ms" % (r["status"], r.get("median_ms", "?"), r.get("pctl", "95"), r.get("p_ms", "?")))
        rows.append(r)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(a.out, "w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("written %s (%d models). Keep this file and the logs/ folder." % (a.out, len(rows)))


if __name__ == "__main__":
    main()
