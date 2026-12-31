#!/usr/bin/env bash
# AWEx recompressed at JPEG 75. Scoring only, no training.
# Hypothesis of the paper: AWEx shows no gain because its probes carry no JPEG compression error. Test: decode the real
# AWEx probes and compress them again at JPEG 75 (libjpeg 4:2:0, as in the benchmark), then score with the main protocol, in which each upscaling method
# uses the recogniser trained on images upscaled by that same method (runs/RECOG_resnet18_up-<method>, from run_recog_upscaled.sh).
# The same seven upscaling methods as the identification table. Report what comes out: a gain would support the hypothesis, its absence is reported as such.
# Usage (from the repository root):  nohup bash scripts/run_awex_recompress.sh > awex_q75.log 2>&1 &
# Environment variables: PYTHON; RES (default results/recog_up); RUNS (default runs); Q (default 75);
#                        METHODS (default seven methods); LIMIT (N probes per subject, quick try).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog_up}"; RUNS="${RUNS:-runs}"; Q="${Q:-75}"
read -r -a MS <<< "${METHODS:-bicubic span_ch48 est rrdb_est bsrnet realesrnet fbcnn_span_ch48}"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
shopt -s nullglob
EST=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f?)
RRDB=("$RUNS"/REV_rrdb-zero+xearvn_pub_rand_x4_hrall_est_f?)
for m in "${MS[@]}"; do
  [ -f "$RUNS/RECOG_resnet18_up-$m/ckpt.pt" ] || { echo "ERROR: $RUNS/RECOG_resnet18_up-$m/ckpt.pt is missing" >&2; exit 1; }
  case "$m" in
    est) [ "${#EST[@]}" -eq 5 ] || { echo "ERROR: 5 SPAN est runs needed, found ${#EST[@]}" >&2; exit 1; };;
    rrdb_est) [ "${#RRDB[@]}" -eq 5 ] || { echo "ERROR: 5 RRDB est runs needed, found ${#RRDB[@]}" >&2; exit 1; };;
  esac
done
mkdir -p "$RES"
for m in "${MS[@]}"; do
  case "$m" in
    est) EV=(--models --runs "${EST[@]}");;
    rrdb_est) EV=(--models --runs "${RRDB[@]}");;
    *) EV=(--models "$m");;
  esac
  echo "== $m, AWEx probes recompressed at JPEG $Q"
  "$PY" scripts/recog_eval.py --root data/raw/awex --recognizer "$RUNS/RECOG_resnet18_up-$m/ckpt.pt" "${EV[@]}" \
        --probe-jpeg "$Q" --out "$RES/awex_q${Q}_$m" ${LIM[@]+"${LIM[@]}"}
done
echo "$RES: $(ls -d "$RES"/awex_q${Q}_* | wc -l | tr -d ' ') folders awex_q${Q}_*"
echo "Done."
