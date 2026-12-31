#!/usr/bin/env bash
# Stage 1 (no training): P1, P2, T2, T6 (i) and (v), latency on this machine, ONNX export for the device.
# Usage: bash scripts/run_stage1.sh /path/AMI [/path/natural_HR_images]
# Environment variables: PYTHON=the python command to use (default python, else python3);
#                        PERCEPTUAL=0 to run without LPIPS and DISTS (default: stop if missing).
set -euo pipefail
AMI="${1:?path to the original AMI is required}"; GEN="${2:-}"
B=data/bench/ami

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
  command -v "$PY" >/dev/null 2>&1 || { echo "ERROR: PYTHON='$PY' cannot be run" >&2; exit 1; }
else
  PY=python
  command -v "$PY" >/dev/null 2>&1 || PY=python3
  command -v "$PY" >/dev/null 2>&1 || { echo "ERROR: neither python nor python3 found (set PYTHON=/path/to/python)" >&2; exit 1; }
fi
echo "using: $PY ($("$PY" --version 2>&1))"

# The scoring scripts skip result files that already exist (so that an interrupted run can continue). Results of another
# run (for example preliminary CPU results shipped with the project, without LPIPS and DISTS, where 'span_ch48' is
# the weights of team 44) must therefore be moved away first, or they get mixed into the tables. The marker file .stage1_run marks folders
# created by this script.
STALE=""
for d in results/t2 results/t6_context; do
  if [ ! -f "$d/.stage1_run" ] && ls "$d"/*.csv >/dev/null 2>&1; then STALE="$STALE $d"; fi
done
if [ -n "$STALE" ]; then
  {
    echo "STOP: old results not created by this script in:$STALE"
    echo "Move them away and run again:"
    echo "  mkdir -p results_prelim_cpu"
    echo "  for d in t2 t2_summary t6_context t6_summary; do [ -e results/\$d ] && mv results/\$d results_prelim_cpu/; done"
  } >&2
  exit 1
fi
mkdir -p results/t2 results/t6_context
touch results/t2/.stage1_run results/t6_context/.stage1_run

PERC="--require-perceptual"
if [ "${PERCEPTUAL:-1}" = "0" ]; then PERC="--no-perceptual"; echo "NOTE: PERCEPTUAL=0, the results will have no LPIPS or DISTS"; fi

"$PY" scripts/build_benchmark.py --ami-raw "$AMI" --out $B
"$PY" scripts/run_t2.py --bench $B --out results/t2 --tiers 96 144 192 --scale 4 --kinds bic bicjpeg75 $PERC
"$PY" scripts/run_t2.py --bench $B --out results/t2 --tiers 144 --scale 2 --kinds bic bicjpeg75 $PERC
"$PY" scripts/summarize_t2.py --in results/t2 --out results/t2_summary
"$PY" scripts/run_t6_context.py --ami-raw "$AMI" --out results/t6_context --configs wide near small
if [ -n "$GEN" ]; then
  "$PY" scripts/run_t6_context.py --generic "$GEN" --generic-name generic --out results/t6_context --configs wide small
fi
"$PY" scripts/summarize_context.py --in results/t6_context --out results/t6_summary
"$PY" scripts/bench_local.py --out results/latency_local.csv
"$PY" scripts/export_for_device.py --out deploy_jetson/onnx
echo "Stage 1 finished. Copy deploy_jetson to the device to run T3."
